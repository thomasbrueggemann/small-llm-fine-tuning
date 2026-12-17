"""One function per fine-tuning method. Each one: load -> prepare -> train -> save -> try it."""

from __future__ import annotations

import json
import math
import platform
import shutil
import subprocess
import sys
from pathlib import Path

from rich.panel import Panel

from . import common as c
from .loop import sparkline, train


def _intro(title: str, body: str) -> None:
    c.console.print(Panel(body.strip(), title=f"[bold]{title}[/]", border_style="cyan", expand=False))


def _finish(model, tok, out_dir: Path, meta: dict, history: list[dict], data_dir: Path) -> None:
    from .score import fmt

    out_dir.mkdir(parents=True, exist_ok=True)
    data_abs = Path(data_dir).resolve()
    meta["data"] = data_abs.relative_to(c.ROOT).as_posix() if data_abs.is_relative_to(c.ROOT) else str(data_dir)
    train_losses = [r["loss"] for r in history if "loss" in r]
    val_rows = [r for r in history if "val_loss" in r]
    c.console.print(f"\nTrain loss {sparkline(train_losses)}  {train_losses[0]:.2f} -> {train_losses[-1]:.3f}")
    c.console.print(
        f"Val loss   {sparkline([r['val_loss'] for r in val_rows])}  "
        f"{val_rows[0]['val_loss']:.2f} -> {val_rows[-1]['val_loss']:.3f}"
    )
    size = sum(f.stat().st_size for f in out_dir.rglob("*") if f.is_file())
    c.console.print(f"Saved to [bold]{out_dir}[/] ({size / 1e6:.1f} MB)\n")

    prompts, expected, outputs, scores = c.run_test_set(model, tok, data_dir)
    meta["test_scores"] = scores
    trainable, total = c.count_params(model)
    meta["trainable_pct"] = 100 * trainable / total
    meta["train_seconds"] = next((r["elapsed_s"] for r in reversed(history) if "elapsed_s" in r), None)
    meta["dtype"] = str(next(model.parameters()).dtype).replace("torch.", "")
    (out_dir / "run.json").write_text(json.dumps(meta, indent=1))
    c.console.print("[bold]Two test examples it never saw in training:[/]")
    for p, e, o in list(zip(prompts, expected, outputs))[:2]:
        c.console.print(f"[cyan]Input:[/] {p[-1]['content']}\n[dim]Expected:[/] {e}\n[green]Model:[/]    {o}\n")
    c.console.print("[bold]Test-set score:[/] " + "  ".join(
        f"{k} [bold]{fmt(v, k)}[/]" for k, v in scores.items() if not k.startswith("  ")))
    c.console.print(
        f"\nNext: [bold]uv run ft leaderboard[/]   "
        f"[bold]uv run ft chat {out_dir.name}[/]   [bold]uv run ft compare[/]"
    )


def _sft_rows(tok, args):
    train_rows = c.encode_rows(tok, c.load_split(args.data, "train"), args.max_len)
    valid_rows = c.encode_rows(tok, c.load_split(args.data, "valid"), args.max_len)
    return train_rows, valid_rows


# =========================================================================== full


def train_full(args) -> None:
    _intro(
        "Full fine-tuning",
        """
Every single weight in the model is trainable. Highest capacity, highest cost:
AdamW keeps two extra numbers per weight, so memory is ~4x the model in float32
(plus activations). That's why this run uses a 135M-parameter model.
""",
    )
    c.seed_everything(args.seed)
    model_name = args.model or c.DEFAULT_MODEL
    device = c.pick_device(args.device)
    tok = c.load_tokenizer(model_name)
    model = c.load_model(model_name, device, dtype=args.dtype)
    c.describe_params(model)

    train_rows, valid_rows = _sft_rows(tok, args)
    history = train(
        model, train_rows, valid_rows,
        make_batch=lambda rows: c.collate(rows, tok.pad_token_id, device),
        epochs=args.epochs or 3, lr=args.lr or 5e-5, batch_size=args.batch_size,
        out_dir=args.out, seed=args.seed,
    )
    model.save_pretrained(args.out)  # a complete copy of the model, every weight
    tok.save_pretrained(args.out)
    _finish(model, tok, args.out, {"method": "full", "base_model": model_name}, history, args.data)


# =========================================================================== lora


def _lora(model, rank: int):
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(
        r=rank,                       # size of the low-rank update (bigger = more capacity)
        lora_alpha=2 * rank,          # scaling: update is multiplied by alpha / r
        lora_dropout=0.05,
        target_modules="all-linear",  # attach adapters to every linear layer in the transformer blocks
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, config)


def train_lora(args) -> None:
    _intro(
        "LoRA (Low-Rank Adaptation)",
        """
The base model is frozen. Next to each big weight matrix W we train two thin
matrices A and B, and the layer computes  Wx + BAx.  Only A and B learn.
Result: about 1% of the parameters train (at rank 8), memory drops, and the output is a small
adapter file that sits on top of the unchanged base model.
""",
    )
    c.seed_everything(args.seed)
    model_name = args.model or c.LORA_MODEL
    device = c.pick_device(args.device)
    tok = c.load_tokenizer(model_name)
    model = _lora(c.load_model(model_name, device, dtype=args.dtype), args.rank)
    c.describe_params(model)

    train_rows, valid_rows = _sft_rows(tok, args)
    history = train(
        model, train_rows, valid_rows,
        make_batch=lambda rows: c.collate(rows, tok.pad_token_id, device),
        epochs=args.epochs or 2, lr=args.lr or 2e-4, batch_size=args.batch_size,
        out_dir=args.out, seed=args.seed,
    )
    model.save_pretrained(args.out)  # saves only the adapter weights
    _finish(model, tok, args.out, {"method": "lora", "base_model": model_name, "rank": args.rank}, history, args.data)


# =========================================================================== qlora


def train_qlora(args) -> None:
    _intro(
        "QLoRA (LoRA on a 4-bit quantised model)",
        """
Same as LoRA, but the frozen base model is stored in 4 bits per weight instead
of 16 or 32. That cuts its memory ~4-8x, which is how 7-8B models fit on a
laptop. The adapters themselves still train in higher precision.
""",
    )
    if not (sys.platform == "darwin" and platform.machine() == "arm64"):
        raise SystemExit(
            "QLoRA in this course runs on Apple Silicon Macs (via Apple's MLX).\n"
            "On this machine, pick another setting from the leaderboard mission instead.\n"
            "QLoRA is simply LoRA on top of a 4-bit compressed base model."
        )
    _qlora_mlx(args)


MLX_DEFAULT_MODEL = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"


def _qlora_mlx(args) -> None:
    """Hand over to Apple's MLX, which trains on 4-bit models natively, then score like any other run."""
    import time

    import yaml
    from mlx_lm import generate, load

    from .score import fmt, load_task, score

    base_config = c.ROOT / "mlx" / "qlora_config.yaml"
    config = yaml.safe_load(base_config.read_text())
    n_train = len(c.load_split(args.data, "train"))
    epochs = args.epochs or 2
    config.update({
        "model": args.model or config.get("model", MLX_DEFAULT_MODEL),
        "data": str(args.data),
        "adapter_path": str(args.out),
        "iters": max(1, round(epochs * math.ceil(n_train / args.batch_size))),
        "batch_size": args.batch_size,
        "learning_rate": args.lr or config.get("learning_rate", 2e-4),
        "max_seq_length": args.max_len,
        "seed": args.seed,
    })
    config["lora_parameters"] = {**config.get("lora_parameters", {}), "rank": args.rank, "scale": 2.0}
    args.out.mkdir(parents=True, exist_ok=True)
    run_config = args.out / "mlx_config.yaml"
    run_config.write_text(yaml.safe_dump(config, sort_keys=False))
    c.console.print(
        f"Apple Silicon: training with [bold]MLX[/] on [bold]{config['model']}[/] (4-bit).\n"
        f"Config for this run: [bold]{run_config}[/] (based on {base_config.relative_to(c.ROOT)}, every line commented there).\n"
    )
    exe = shutil.which("mlx_lm.lora")
    if not exe:
        raise SystemExit("mlx-lm is not installed. Run `uv sync` on your Mac.")
    started = time.time()
    subprocess.run([exe, "-c", str(run_config)], check=True)
    seconds = round(time.time() - started, 1)

    # Score on the test set with exactly the same scorer as every other run.
    model, tokenizer = load(config["model"], adapter_path=str(args.out))
    rows = c.load_split(args.data, "test")
    prompts = [r["messages"][:-1] for r in rows]
    expected = [r["messages"][-1]["content"] for r in rows]
    outputs = []
    with c.console.status(f"Answering {len(rows)} test examples..."):
        for conv in prompts:
            text = tokenizer.apply_chat_template(conv, add_generation_prompt=True)
            outputs.append(generate(model, tokenizer, prompt=text, max_tokens=200).strip())
    scores = score(load_task(args.data), outputs, expected, prompts)
    data_rel = Path(args.data).resolve()
    meta = {
        "method": "qlora", "engine": "mlx", "base_model": config["model"], "rank": args.rank,
        "data": data_rel.relative_to(c.ROOT).as_posix() if data_rel.is_relative_to(c.ROOT) else str(args.data),
        "test_scores": scores, "train_seconds": seconds,
    }
    (args.out / "run.json").write_text(json.dumps(meta, indent=1))
    c.console.print("\n[bold]Test-set score:[/] " + "  ".join(
        f"{k} [bold]{fmt(v, k)}[/]" for k, v in scores.items() if not k.startswith("  ")))
    c.console.print(
        f"\nNext: [bold]uv run ft leaderboard[/]   Chat: [bold]uv run mlx_lm.chat --model {config['model']} "
        f"--adapter-path {args.out.as_posix()}[/]"
    )


def train_rl(args) -> None:
    from .rl import train_rl as _train_rl

    _train_rl(args)


METHODS = {
    "full": train_full,
    "lora": train_lora,
    "qlora": train_qlora,
    "rl": train_rl,
}
