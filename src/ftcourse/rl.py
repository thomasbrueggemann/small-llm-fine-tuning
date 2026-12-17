"""Reinforcement learning with a verifiable reward: a simplified GRPO, in one file.

Supervised training shows the model the right answer. RL never does. Instead:

  1. TRY     the model writes several different answers to the same email
  2. SCORE   a program checks each answer and gives it a reward between 0 and 1
  3. COMPARE each answer's reward minus the group's average = its "advantage"
  4. NUDGE   make better-than-average answers more likely, worse ones less likely

Repeat. That's the core idea of GRPO (Group Relative Policy Optimization, from
DeepSeek, used to train reasoning models such as DeepSeek-R1), simplified: no
clipping and no KL penalty, one update per batch. Whenever a program can check
the answer, the model can teach itself by trial and error.

The catch: the model optimises *exactly* the reward you wrote, not what you
meant. `--reward format` shows what that looks like.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import common as c
from .loop import sparkline
from .score import _norm, fmt, parse_json

# --------------------------------------------------------------------------- rewards
# A reward function gets the model's answer and the answer from the data,
# and returns a number between 0 (bad) and 1 (good).


def _clean(text: str) -> str:
    return text.strip().strip(".").strip().lower()


def label_correct(output: str, label: str, labels: list[str]) -> float:
    """Triage: 1 if the model picked the right intent, else 0."""
    return float(_clean(output) == label.lower())


def label_format(output: str, label: str, labels: list[str]) -> float:
    """A tempting but flawed reward: 'answer with one of the valid labels'.

    It sounds like 'follow the format'. It never checks whether the label fits the email.
    """
    return float(_clean(output) in labels)


def json_correct(output: str, label: str, labels: list[str]) -> float:
    """Bookings: share of fields that match the label. Invalid JSON scores 0."""
    got, want = parse_json(output), json.loads(label)
    if not isinstance(got, dict):
        return 0.0
    return sum(_norm(got.get(k)) == _norm(v) for k, v in want.items()) / len(want)


def json_format(output: str, label: str, labels: list[str]) -> float:
    """A tempting but flawed reward: 'fill in as many fields as possible' (never checks they're true)."""
    got, want = parse_json(output), json.loads(label)
    if not isinstance(got, dict):
        return 0.0
    return sum(got.get(k) not in (None, "", [], {}) for k in want) / len(want)


REWARDS = {  # scorer of the dataset -> {reward name: function}
    "exact": {"correct": label_correct, "format": label_format},
    "json_fields": {"correct": json_correct, "format": json_format},
}


# --------------------------------------------------------------------------- the loop


def _sequence_logprob(model, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Sum of log-probabilities of each answer (prompt excluded), plus its token count.

    Runs the transformer body, then the output layer only on answer positions:
    full logits over a ~50-150k vocabulary for every position would waste a lot of memory.
    """
    base = model.get_base_model()                  # LoRA layers stay active inside it
    hidden = base.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).last_hidden_state
    labels = batch["labels"][:, 1:]                # token t predicts token t+1
    mask = labels != -100
    logits = base.lm_head(hidden[:, :-1][mask])
    token_lp = -F.cross_entropy(logits.float(), labels[mask], reduction="none")
    seq_index = mask.nonzero()[:, 0]
    totals = torch.zeros(labels.shape[0], device=token_lp.device).index_add(0, seq_index, token_lp)
    return totals, mask.sum(-1).clamp(min=1)


@torch.no_grad()
def _try(model, tok, conversations: list[list[dict]], group: int, max_new_tokens: int):
    """Step 1: sample `group` different answers per conversation (temperature 1 = varied tries)."""
    model.eval()
    prompts = [c.chat_text(tok, conv, add_generation_prompt=True) for conv in conversations]
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    tok.padding_side = "right"
    device = next(model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items()}
    out = model.generate(
        **enc, do_sample=True, temperature=1.0, top_p=1.0, max_new_tokens=max_new_tokens,
        num_return_sequences=group, pad_token_id=tok.pad_token_id,
    )
    width = enc["input_ids"].shape[1]
    prompt_ids = [ids[m.bool()].tolist() for ids, m in zip(enc["input_ids"], enc["attention_mask"])]
    tries = []  # (prompt index, completion token ids, completion text)
    for i, seq in enumerate(out[:, width:].tolist()):
        if tok.eos_token_id in seq:  # keep the end-of-answer token: stopping is part of the answer
            seq = seq[: seq.index(tok.eos_token_id) + 1]
        seq = [t for t in seq if t != tok.pad_token_id or t == tok.eos_token_id]
        tries.append((i // group, seq, tok.decode(seq, skip_special_tokens=True).strip()))
    return prompt_ids, tries


def train_rl(args) -> None:
    from rich.panel import Panel

    from .methods import _lora

    c.console.print(Panel(
        "No right answers shown this time. For each email the model writes "
        f"{args.group} different attempts,\na program scores each one (reward: [bold]{args.reward}[/]), "
        "and attempts that beat their group's\naverage are made more likely. Trial and error, "
        "with a checker instead of a teacher.",
        title="[bold]RL with a verifiable reward (GRPO-style)[/]", border_style="cyan", expand=False))

    from .score import load_task

    # Start from the untrained model ("base"), a Hugging Face id, or one of your runs.
    if args.init == "base":
        start, start_label, dtype = c.LORA_MODEL, c.LORA_MODEL, None
    elif (c.OUT_DIR / args.init / "run.json").exists():
        init_meta = json.loads((c.OUT_DIR / args.init / "run.json").read_text())
        if init_meta["method"] != "full":
            raise SystemExit(f"--init must be 'base', a full fine-tune or a merged run (`{args.init}` is '{init_meta['method']}').")
        start, start_label, dtype = str(c.OUT_DIR / args.init), init_meta["base_model"], init_meta.get("dtype")
    else:
        start, start_label, dtype = args.init, args.init, None

    c.seed_everything(args.seed)
    device = c.pick_device(args.device)
    tok = c.load_tokenizer(start)
    model = _lora(c.load_model(start, device, dtype=dtype), args.rank)
    c.describe_params(model)
    task = load_task(args.data)
    rewards_for_task = REWARDS.get(task.get("scorer"))
    if not rewards_for_task:
        raise SystemExit(f"No RL rewards defined for scorer '{task.get('scorer')}'.")
    reward_fn, correct_fn = rewards_for_task[args.reward], rewards_for_task["correct"]
    labels_list = [x.lower() for x in task.get("labels", [])]
    max_new = args.max_new_tokens or (16 if task.get("scorer") == "exact" else 128)

    rows = c.load_split(args.data, "train")
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr or 2e-4)
    rng = random.Random(args.seed)
    history: list[dict] = []
    started = time.time()
    c.console.print(
        f"Starting from [bold]{args.init}[/] ({start_label}). {args.steps} steps x "
        f"{args.prompts} emails x {args.group} tries.\n"
        "[dim]reward = what we optimise. correct = how often it's actually right (for you to watch).[/]"
    )
    try:
        for step in range(1, args.steps + 1):
            batch_rows = rng.sample(rows, args.prompts)
            convs = [r["messages"][:-1] for r in batch_rows]
            labels = [r["messages"][-1]["content"] for r in batch_rows]

            # 1. TRY
            prompt_ids, tries = _try(model, tok, convs, args.group, max_new)
            # 2. SCORE
            rewards = torch.tensor([reward_fn(text, labels[i], labels_list) for i, _, text in tries])
            correct = sum(correct_fn(text, labels[i], labels_list) for i, _, text in tries) / len(tries)
            # 3. COMPARE: advantage = how much better than the other tries at the same email
            grouped = rewards.view(args.prompts, args.group)
            advantage = ((grouped - grouped.mean(1, keepdim=True)) / (grouped.std(1, keepdim=True) + 1e-4)).flatten()

            # 4. NUDGE: raise the log-probability of good tries, lower it for bad ones
            examples = [{"input_ids": prompt_ids[i] + seq, "labels": [-100] * len(prompt_ids[i]) + seq}
                        for i, seq, _ in tries]
            batch = c.collate(examples, tok.pad_token_id, device)
            model.train()
            logprob, n_tokens = _sequence_logprob(model, batch)
            adv = advantage.to(logprob.device)
            loss = -(adv * logprob / n_tokens).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()
            optimizer.zero_grad()

            row = {"step": step, "reward": rewards.mean().item(), "correct": correct}
            history.append(row)
            if step % 5 == 0 or step == 1 or step == args.steps:
                row["elapsed_s"] = round(time.time() - started, 1)
                c.console.print(
                    f"step {step:>4}  reward [bold]{row['reward']:.2f}[/]  correct {correct:.2f}  "
                    f"[dim]{row['elapsed_s']}s[/]"
                )
    except KeyboardInterrupt:
        c.console.print("[yellow]Stopped early (Ctrl+C). Saving and scoring the model as it is now.[/]")
        if history:
            history[-1]["elapsed_s"] = round(time.time() - started, 1)

    if not history:
        raise SystemExit("Stopped before the first step: nothing to save.")
    c.console.print(f"Done in [bold]{time.time() - started:.0f}s[/].\n")
    c.console.print(f"Reward  {sparkline([r['reward'] for r in history])}  "
                    f"{history[0]['reward']:.2f} -> {history[-1]['reward']:.2f}")
    c.console.print(f"Correct {sparkline([r['correct'] for r in history])}  "
                    f"{history[0]['correct']:.2f} -> {history[-1]['correct']:.2f}")

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out)
    (args.out / "history.json").write_text(json.dumps(history, indent=1))
    _, _, outputs, scores = c.run_test_set(model, tok, args.data)
    trainable, total = c.count_params(model)
    data_abs = Path(args.data).resolve()
    meta = {
        "method": "rl", "reward": args.reward, "init": args.init,
        "base_model": Path(start).resolve().relative_to(c.ROOT).as_posix() if Path(start).exists() else start,
        "display_model": start_label,
        "data": data_abs.relative_to(c.ROOT).as_posix() if data_abs.is_relative_to(c.ROOT) else str(args.data),
        "test_scores": scores, "trainable_pct": 100 * trainable / total,
        "train_seconds": next((r["elapsed_s"] for r in reversed(history) if "elapsed_s" in r), None),
        "dtype": str(next(model.parameters()).dtype).replace("torch.", ""),
    }
    (args.out / "run.json").write_text(json.dumps(meta, indent=1))
    from collections import Counter

    common = Counter(outputs).most_common(3)
    c.console.print("\n[bold]Its most frequent test answers:[/] " + ", ".join(f"{o!r} x{n}" for o, n in common))
    c.console.print("[bold]Test-set score:[/] " + "  ".join(
        f"{k} [bold]{fmt(v, k)}[/]" for k, v in scores.items() if not k.startswith("  ")))
    c.console.print(f"\nNext: [bold]uv run ft leaderboard --data {Path(args.data).as_posix()}[/]")
