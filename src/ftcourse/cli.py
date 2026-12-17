"""`uv run ft <command>`: the single entry point for the course."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
from pathlib import Path

from . import common as c

COURSE_DIR = c.ROOT / "course"


# --------------------------------------------------------------------------- check


def cmd_check(args) -> None:
    import psutil
    import torch
    from rich.table import Table

    table = Table(title="Your machine", show_header=False)
    ok, warn, bad = "[green]OK[/]", "[yellow]so-so[/]", "[red]problem[/]"

    py = sys.version.split()[0]
    table.add_row("Python", py, ok)
    machine = platform.machine().lower()
    os_note, os_status = f"{platform.system()} {platform.release()} ({platform.machine()})", ok
    if sys.platform == "darwin" and machine != "arm64":
        os_note, os_status = os_note + ": Intel Macs are not supported, pair up with someone", bad
    elif sys.platform == "win32" and machine in ("arm64", "aarch64"):
        os_note, os_status = os_note + ": Windows on ARM is not supported, pair up with someone", bad
    table.add_row("OS", os_note, os_status)
    table.add_row("PyTorch", torch.__version__, ok)

    device = c.pick_device()
    if device == "mps":
        table.add_row("Accelerator", "Apple Silicon GPU: training runs take 1-3 minutes", ok)
    else:
        cores = psutil.cpu_count(logical=False) or 0
        table.add_row("Accelerator", f"CPU only ({cores} cores): training runs take roughly 5-15 minutes each", warn)

    ram = psutil.virtual_memory().total / 1e9
    table.add_row("Memory (RAM)", f"{ram:.0f} GB", ok if ram >= 15 else warn if ram >= 8 else bad)
    free = shutil.disk_usage(c.ROOT).free / 1e9
    table.add_row("Free disk", f"{free:.0f} GB (course needs ~6 GB, more if you train many full models)",
                  ok if free >= 10 else warn if free >= 6 else bad)
    if "onedrive" in str(c.ROOT).lower():
        table.add_row("Folder", "inside OneDrive: it will try to sync GBs of model files. Move to e.g. C:\\ft", bad)

    try:
        import mlx.core  # noqa: F401

        table.add_row("MLX (4-bit training on Mac)", "installed", ok)
    except ImportError:
        pass

    try:
        from huggingface_hub import model_info

        model_info(c.DEFAULT_MODEL, timeout=10)
        table.add_row("Hugging Face Hub", "reachable", ok)
    except Exception as e:  # corporate proxies are the usual suspect
        table.add_row("Hugging Face Hub", f"not reachable ({type(e).__name__}); see course/00-setup.md", bad)

    c.console.print(table)
    c.console.print(
        "\nNext: [bold]uv run ft lesson 1[/]  (or open course/README.md)"
    )


# --------------------------------------------------------------------------- lesson


def cmd_lesson(args) -> None:
    from rich.markdown import Markdown

    lessons = sorted(COURSE_DIR.glob("[0-9][0-9]-*.md"))
    if args.number is None:
        c.console.print("[bold]Missions[/]  (read one with: uv run ft lesson <number>)\n")
        for path in lessons:
            title = path.read_text(encoding="utf-8").splitlines()[0].lstrip("# ")
            c.console.print(f"  {path.name[:2]}  {title}")
        return
    match = [p for p in lessons if p.name.startswith(f"{args.number:02d}-")]
    if not match:
        raise SystemExit(f"No lesson {args.number}. Try `uv run ft lesson`.")
    c.console.print(Markdown(match[0].read_text(encoding="utf-8"), code_theme="ansi_dark"))


# --------------------------------------------------------------------------- data


def cmd_data(args) -> None:
    from .data import make_all

    make_all()


# --------------------------------------------------------------------------- inspect


def cmd_inspect(args) -> None:
    """Show what the model really sees: tokens, the chat template, and the loss mask."""
    from rich.text import Text

    tok = c.load_tokenizer(args.model or c.DEFAULT_MODEL)
    if args.text:
        ids = tok(args.text, add_special_tokens=False)["input_ids"]
        c.console.print(f"[bold]{len(args.text)} characters -> {len(ids)} tokens[/]\n")
        line = Text()
        for i, t in enumerate(ids):
            line.append(tok.decode([t]).replace("\n", "\\n"), style=["on blue", "on magenta"][i % 2])
        c.console.print(line)
        c.console.print(f"\n[dim]token ids:[/] {ids}")
        return

    rows = c.load_split(args.data, "train")
    messages = rows[args.example]["messages"]
    c.console.print(f"[bold]1. The conversation, as stored in {_rel(Path(args.data) / 'train.jsonl')}:[/]")
    c.console.print(messages)
    c.console.print("\n[bold]2. The same conversation after the model's chat template:[/]")
    c.console.print(Text(c.chat_text(tok, messages)))
    enc = c.encode_example(tok, messages)
    if enc is None:
        raise SystemExit("This example is too long to show (the answer doesn't fit in 1024 tokens).")
    c.console.print(
        "\n[bold]3. As tokens.[/] [on green] green [/] = counted in the loss (the answer), "
        "[dim]grey[/] = masked with label -100 (the prompt):"
    )
    line = Text()
    for t, label in zip(enc["input_ids"], enc["labels"]):
        piece = tok.decode([t]).replace("\n", "\\n")
        line.append(piece + " ", style="black on green" if label != -100 else "dim")
    c.console.print(line)
    learned = sum(1 for x in enc["labels"] if x != -100)
    c.console.print(f"\n{len(enc['input_ids'])} tokens, of which {learned} are learned from.")


# --------------------------------------------------------------------------- chat


def _load_any(name: str | None, device: str):
    """`None`/'base' -> the untrained model; a run name -> outputs/<name>; 'org/model' -> a Hugging Face model."""
    if name in (None, "base"):
        tok = c.load_tokenizer(c.DEFAULT_MODEL)
        return c.load_model(c.DEFAULT_MODEL, device), tok, {"method": "base", "base_model": c.DEFAULT_MODEL}
    run_dir = Path(name) if (Path(name) / "run.json").exists() else c.OUT_DIR / name
    if (run_dir / "run.json").exists():
        return c.load_run(run_dir, device)
    if "/" in name and not Path(name).exists():  # looks like a Hugging Face id, e.g. Qwen/Qwen2.5-1.5B-Instruct
        tok = c.load_tokenizer(name)
        return c.load_model(name, device), tok, {"method": "base", "base_model": name}
    runs = c.list_runs()
    raise SystemExit(f"No run called '{name}'. Your runs: {', '.join(runs) if runs else '(none yet)'}")


def cmd_chat(args) -> None:
    from .score import load_task

    device = c.pick_device(args.device)
    model, tok, meta = _load_any(args.run, device)
    # Use the same system prompt the run was trained with (or the one of --data for the base model).
    system = args.system
    data_dir = args.data or (c.ROOT / meta["data"] if meta.get("data") else None)
    if system is None and data_dir:
        system = load_task(data_dir).get("system")
    c.console.print(
        f"Chatting with [bold]{args.run or 'base'}[/] ({meta['method']} on {meta['base_model']}).\n"
        f"System prompt: [dim]{system or '(model default)'}[/]\n"
        "Type or paste your message (blank lines inside are fine), then press [bold]Enter twice[/] to send.\n"
        "Every message is answered on its own: there is no memory of earlier turns. Type [bold]exit[/] to quit.\n"
    )
    while True:
        lines: list[str] = []
        try:
            prompt = "you> "
            while True:
                line = input(prompt)
                if not lines and line.strip().lower() in ("exit", "quit"):
                    return
                if not line.strip() and (not lines or not lines[-1].strip()):
                    break  # an empty line right after another empty line (or at the start) sends
                lines.append(line)
                prompt = "...  "
        except (EOFError, KeyboardInterrupt):
            break
        text = "\n".join(lines).strip()
        if not text:
            if lines == []:
                continue
            break
        answer = c.generate(model, tok, [text], max_new_tokens=args.max_tokens, system=system)[0]
        c.console.print(f"[green]bot>[/] {answer}\n")


# --------------------------------------------------------------------------- compare


def _runs_for(data_dir: Path) -> list[str]:
    """base + every run in outputs/ that was trained on this dataset."""
    runs = []
    for p in sorted(c.OUT_DIR.glob("*")):
        meta_path = p / "run.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        # MLX (QLoRA) runs can't be loaded by PyTorch; their score is on the leaderboard instead.
        if Path(meta.get("data", "")).name == Path(data_dir).name and meta.get("engine") != "mlx":
            runs.append(p.name)
    return ["base"] + runs


def _answers(runs, conversations, device, max_tokens):
    import gc

    answers: dict[str, list[str]] = {}
    for run in runs:
        model, tok, meta = _load_any(run, device)
        c.console.print(f"Asking [bold]{run}[/] ({meta['method']}, {meta['base_model']})...")
        answers[run] = []
        for i in range(0, len(conversations), 8):
            answers[run] += c.generate(model, tok, conversations[i : i + 8], max_new_tokens=max_tokens)
        del model
        gc.collect()
    return answers


def cmd_compare(args) -> None:
    from rich.table import Table

    device = c.pick_device(args.device)
    runs = args.runs or _runs_for(args.data)
    expected: list[str] | None = None
    if args.question:
        system = __import__("ftcourse.score", fromlist=["load_task"]).load_task(args.data).get("system")
        conversations = [([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": q}]
                         for q in args.question]
    else:  # held-out test examples, shown next to the answer the data says is ideal
        rows = c.load_split(args.data, "test")[: args.n]
        conversations = [r["messages"][:-1] for r in rows]
        expected = [r["messages"][-1]["content"] for r in rows]
    answers = _answers(runs, conversations, device, args.max_tokens)

    for i, conv in enumerate(conversations):
        table = Table(title=f"Input:\n{conv[-1]['content']}", show_lines=True, title_justify="left")
        table.add_column("run", style="bold", no_wrap=True)
        table.add_column("answer")
        if expected:
            table.add_row("[dim]expected[/]", f"[dim]{expected[i]}[/]")
        for run in runs:
            table.add_row(run, answers[run][i])
        c.console.print(table)


def _rel(path) -> str:
    try:
        return Path(path).resolve().relative_to(Path.cwd()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def cmd_eval(args) -> None:
    """Score runs on the full test set: the number that tells you whether a change helped."""
    from rich.table import Table

    from .score import fmt, load_task, score

    device = c.pick_device(args.device)
    runs = args.runs or _runs_for(args.data)
    rows = c.load_split(args.data, "test")
    conversations = [r["messages"][:-1] for r in rows]
    expected = [r["messages"][-1]["content"] for r in rows]
    answers = _answers(runs, conversations, device, args.max_tokens)
    task = load_task(args.data)
    results = {run: score(task, answers[run], expected, conversations) for run in runs}
    # Remember untrained baselines so `ft leaderboard` can show them without re-running.
    for run in runs:
        if run == "base" or "/" in run:
            model_id = c.DEFAULT_MODEL if run == "base" else run
            c.OUT_DIR.mkdir(exist_ok=True)
            slug = model_id.replace("/", "--")
            (c.OUT_DIR / f".base-{Path(args.data).name}-{slug}.json").write_text(
                json.dumps({"model": model_id, "scores": results[run]}))

    table = Table(title=f"Test set: {_rel(args.data)} ({len(rows)} examples)", title_justify="left")
    table.add_column("metric")
    for run in runs:
        table.add_column(run, justify="right")
    for key in results[runs[0]]:
        table.add_row(key, *[fmt(results[run][key], key) for run in runs])
    c.console.print(table)


# --------------------------------------------------------------------------- leaderboard

HEADLINE = {  # scorer -> (main metric, tie-breaker)
    "json_fields": ("all fields correct", "fields correct"),
    "exact": ("accuracy", "accuracy"),
}


def cmd_leaderboard(args) -> None:
    """Every run trained on a dataset, ranked by its test score. Instant: reads saved scores."""
    from rich.table import Table

    from .score import load_task

    task = load_task(args.data)
    main, second = HEADLINE.get(task.get("scorer"), ("accuracy", "accuracy"))
    rows = []
    for p in sorted(c.OUT_DIR.glob("*/run.json")):
        meta = json.loads(p.read_text())
        if Path(meta.get("data", "")).name == Path(args.data).name and "test_scores" in meta:
            rows.append((p.parent.name, meta))
    if not rows:
        raise SystemExit(f"No trained runs for {_rel(args.data)} yet. Train one with `uv run ft train lora`.")
    rows.sort(key=lambda r: (r[1]["test_scores"].get(main, 0), r[1]["test_scores"].get(second, 0)), reverse=True)

    short = {"all fields correct": "every field right", "fields correct": "fields right"}
    table = Table(title=f"Leaderboard: {_rel(args.data)}", title_justify="left",
                  caption=f"SCORE = {short.get(main, main)} on the held-out test set"
                  + (f", fields = {short.get(second, second)}" if main != second else ""), caption_justify="left")
    for col, just in [("#", "right"), ("run", "left"), ("method", "left"), ("model", "left"),
                      ("trained", "right"), ("time", "right"), ("SCORE", "right"), ("fields", "right")][: 8 if main != second else 7]:
        table.add_column(col, justify=just, no_wrap=col in ("run", "model"))
    for i, (name, meta) in enumerate(rows, 1):
        sc = meta["test_scores"]
        model = meta.get("display_model", meta["base_model"]).split("/")[-1].replace("-Instruct", "")
        cells = [str(i), f"[bold]{name}[/]" if i == 1 else name, meta["method"], model,
                 _pct(meta["trainable_pct"]) if "trainable_pct" in meta else "-",
                 f"{meta['train_seconds']:.0f}s" if meta.get("train_seconds") else "-",
                 f"[bold]{100 * sc.get(main, 0):.0f}%[/]"]
        if main != second:
            cells.append(f"{100 * sc.get(second, 0):.0f}%")
        table.add_row(*cells)
    for base in sorted(c.OUT_DIR.glob(f".base-{Path(args.data).name}-*.json")):
        cached = json.loads(base.read_text())
        sc = cached["scores"]
        model = cached["model"].split("/")[-1].replace("-Instruct", "")
        table.add_row("", "[dim]untrained[/]", "", f"[dim]{model}[/]", "", "",
                      f"[dim]{100 * sc.get(main, 0):.0f}%[/]", *([f"[dim]{100 * sc.get(second, 0):.0f}%[/]"] if main != second else []))
    c.console.print(table)
    best_name, best = rows[0]
    c.console.print(
        f"\nShare your best in the session chat:  [bold]{best_name}: {100 * best['test_scores'].get(main, 0):.0f}% "
        f"({best['method']}, {best['base_model'].split('/')[-1]})[/]"
    )


def _pct(x: float) -> str:
    return f"{x:.0f}%" if x >= 10 else f"{x:.2g}%"


# --------------------------------------------------------------------------- merge


def cmd_merge(args) -> None:
    """Bake a LoRA adapter into the base weights: one normal model folder, no PEFT needed."""
    run_dir = c.OUT_DIR / args.run
    if not (run_dir / "run.json").exists():
        runs = c.list_runs()
        raise SystemExit(f"No run called '{args.run}'. Your runs: {', '.join(runs) if runs else '(none yet)'}")
    model, tok, meta = c.load_run(run_dir, "cpu")
    if meta["method"] not in ("lora", "rl"):
        raise SystemExit(f"Only LoRA-style runs can be merged ({args.run} is '{meta['method']}').")
    out = c.OUT_DIR / f"{args.run}-merged"
    merged = model.merge_and_unload()  # W <- W + B @ A * (alpha / r), for every adapted layer
    merged.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "run.json").write_text(
        json.dumps({"method": "full", "base_model": meta.get("display_model", meta["base_model"]), "merged_from": args.run,
                    "data": meta.get("data"), "dtype": meta.get("dtype")})  # keep the dataset link, so chat/eval use the same system prompt
    )
    c.console.print(
        f"Merged model saved to [bold]{out}[/]. It loads like any Hugging Face model, e.g.\n"
        f"  uv run ft chat {out.name}\n"
        "To run it in Ollama / LM Studio, convert it to GGUF with llama.cpp (see course/06-going-further.md)."
    )


# --------------------------------------------------------------------------- main


def main(argv: list[str] | None = None) -> None:
    from .methods import METHODS

    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to a legacy code page
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass

    parser = argparse.ArgumentParser(prog="ft", description="Fine-tuning mini course. Start with: uv run ft check")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="check your machine is ready").set_defaults(fn=cmd_check)

    p = sub.add_parser("lesson", help="read a mission in the terminal")
    p.add_argument("number", type=int, nargs="?")
    p.set_defaults(fn=cmd_lesson)

    sub.add_parser("data", help="write the shipping datasets to data/").set_defaults(fn=cmd_data)

    p = sub.add_parser("inspect", help="see tokens, the chat template and the loss mask")
    p.add_argument("--text", help="just tokenize this text")
    p.add_argument("--example", type=int, default=0, help="which training example to show")
    p.add_argument("--model")
    p.add_argument("--data", type=Path, default=c.BOOKING_DIR)
    p.set_defaults(fn=cmd_inspect)

    p = sub.add_parser("chat", help="chat with the base model or a trained run")
    p.add_argument("run", nargs="?", help="run name in outputs/ (e.g. lora), 'base', or a HF model id")
    p.add_argument("--system", help="system prompt (default: the one the run was trained with)")
    p.add_argument("--data", type=Path, help="use this dataset's system prompt, e.g. data/booking")
    p.add_argument("--max-tokens", type=int, default=200)
    p.add_argument("--device")
    p.set_defaults(fn=cmd_chat)

    p = sub.add_parser("train", help="fine-tune with one method")
    p.add_argument("method", choices=list(METHODS))
    p.add_argument("--model", help="Hugging Face model id (default depends on the method)")
    p.add_argument("--data", type=Path, help="folder with train/valid/test.jsonl (default: data/booking; rl: data/triage)")
    p.add_argument("--out", type=Path, help="output folder (default: outputs/<method>)")
    p.add_argument("--epochs", type=float, help="passes over the training data")
    p.add_argument("--lr", type=float, help="learning rate")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--rank", type=int, default=8, help="LoRA rank (lora, qlora, rl)")
    rl = p.add_argument_group("rl only")
    rl.add_argument("--reward", choices=["correct", "format"], default="correct",
                    help="correct = checked against the answer; format = only checks it looks like an answer")
    rl.add_argument("--init", default="base", help="start from: base (untrained), one of your full runs, or a HF id")
    rl.add_argument("--steps", type=int, default=30, help="practice rounds")
    rl.add_argument("--prompts", type=int, default=8, help="emails per round")
    rl.add_argument("--group", type=int, default=4, help="attempts per email")
    rl.add_argument("--max-new-tokens", type=int, help="max answer length per attempt (default: 16 for labels, 128 for JSON)")
    p.add_argument("--dtype", choices=["float32", "bfloat16"], help="bfloat16 halves memory: use it for 1.5B+ models")
    p.add_argument("--max-len", type=int, default=1024, help="max tokens per example (longer ones are cut, with a warning)")
    p.add_argument("--device", help="mps or cpu (default: best available)")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=lambda a: METHODS[a.method](a))

    p = sub.add_parser("merge", help="merge a LoRA run into a standalone model")
    p.add_argument("run", help="run name in outputs/, e.g. lora")
    p.set_defaults(fn=cmd_merge)

    p = sub.add_parser("compare", help="show every run's answers to the same test inputs, side by side")
    p.add_argument("runs", nargs="*", help="runs to compare (default: base + every run trained on --data)")
    p.add_argument("--data", type=Path, default=c.BOOKING_DIR, help="dataset whose test.jsonl to use")
    p.add_argument("-n", type=int, default=3, help="how many test examples to show")
    p.add_argument("-q", "--question", action="append", help="your own input instead (repeatable)")
    p.add_argument("--max-tokens", type=int, default=160)
    p.add_argument("--device")
    p.set_defaults(fn=cmd_compare)

    p = sub.add_parser("leaderboard", help="rank every trained run by its test score (instant)")
    p.add_argument("--data", type=Path, default=c.BOOKING_DIR)
    p.set_defaults(fn=cmd_leaderboard)

    p = sub.add_parser("eval", help="score runs on the whole test set")
    p.add_argument("runs", nargs="*", help="runs to score (default: base + every run trained on --data)")
    p.add_argument("--data", type=Path, default=c.BOOKING_DIR)
    p.add_argument("--max-tokens", type=int, default=160)
    p.add_argument("--device")
    p.set_defaults(fn=cmd_eval)

    args = parser.parse_args(argv)
    if getattr(args, "method", None):
        args.out = args.out or c.OUT_DIR / args.method
        args.data = args.data or (c.TRIAGE_DIR if args.method == "rl" else c.BOOKING_DIR)
    args.fn(args)


if __name__ == "__main__":
    main()
