"""The whole (supervised) training loop, in one short file.

Libraries like Hugging Face TRL, Axolotl or Unsloth wrap exactly this loop in
many more features (mixed precision, multi-GPU, checkpoints, logging). Reading
the plain version once makes every one of those tools easier to understand.
"""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Callable

import torch

from .common import console


def sft_loss(model, batch: dict) -> tuple[torch.Tensor, dict]:
    """Next-token cross-entropy on the unmasked (answer) tokens.

    Hugging Face models compute this for us when we pass `labels`: they shift
    the labels one position left, so token t is used to predict token t+1.
    """
    out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"])
    return out.loss, {}


def train(
    model,
    train_rows: list,
    valid_rows: list,
    make_batch: Callable[[list], dict],
    loss_fn: Callable = sft_loss,
    epochs: float = 3,
    batch_size: int = 4,
    lr: float = 2e-4,
    warmup_steps: int = 5,
    eval_every: int = 10,
    out_dir: Path | None = None,
    seed: int = 0,
) -> list[dict]:
    params = [p for p in model.parameters() if p.requires_grad]  # frozen weights are skipped
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)

    steps_per_epoch = math.ceil(len(train_rows) / batch_size)
    total_steps = max(1, round(epochs * steps_per_epoch))

    def lr_at(step: int) -> float:  # linear warmup, then linear decay to 0
        if step < warmup_steps:
            return lr * (step + 1) / warmup_steps
        return lr * max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    @torch.no_grad()
    def evaluate() -> dict:
        model.eval()
        losses, extras = [], {}
        for i in range(0, len(valid_rows), batch_size):
            loss, metrics = loss_fn(model, make_batch(valid_rows[i : i + batch_size]))
            losses.append(loss.item())
            for k, v in metrics.items():
                extras.setdefault(k, []).append(v)
        model.train()
        return {"val_loss": sum(losses) / len(losses), **{f"val_{k}": sum(v) / len(v) for k, v in extras.items()}}

    console.print(
        f"Training: {len(train_rows)} examples, batch size {batch_size}, "
        f"{epochs} epochs = [bold]{total_steps} steps[/], learning rate {lr}"
    )
    history: list[dict] = []
    first = {"step": 0, **evaluate()}
    history.append(first)
    console.print(_fmt(first))

    rng = random.Random(seed)
    model.train()
    started = time.time()
    try:
        _steps(model, train_rows, make_batch, loss_fn, optimizer, params, lr_at, total_steps,
               batch_size, eval_every, evaluate, history, rng, started)
    except KeyboardInterrupt:  # Ctrl+C: keep what we have instead of throwing the run away
        console.print("[yellow]Stopped early (Ctrl+C). Saving and scoring the model as it is now.[/]")
        if "val_loss" not in history[-1]:
            history[-1].update(evaluate())
        history[-1]["elapsed_s"] = round(time.time() - started, 1)

    console.print(f"Done in [bold]{time.time() - started:.0f}s[/].")
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "history.json").write_text(json.dumps(history, indent=1))
    return history


def _steps(model, train_rows, make_batch, loss_fn, optimizer, params, lr_at, total_steps,
           batch_size, eval_every, evaluate, history, rng, started) -> None:
    order: list = []
    for step in range(1, total_steps + 1):
        if len(order) < batch_size:  # reshuffle each epoch
            order += rng.sample(train_rows, len(train_rows))
        batch_rows, order = order[:batch_size], order[batch_size:]

        for group in optimizer.param_groups:
            group["lr"] = lr_at(step - 1)
        loss, metrics = loss_fn(model, make_batch(batch_rows))  # 1. forward: how wrong are we?
        loss.backward()                                          # 2. backward: which way to nudge each weight?
        torch.nn.utils.clip_grad_norm_(params, 1.0)              #    (guard against rare huge updates)
        optimizer.step()                                         # 3. nudge the weights a little
        optimizer.zero_grad()

        row = {"step": step, "loss": loss.item(), **metrics}
        if step % eval_every == 0 or step == total_steps:
            row.update(evaluate())
            row["elapsed_s"] = round(time.time() - started, 1)
            console.print(_fmt(row))
        history.append(row)


def _fmt(row: dict) -> str:
    parts = [f"step {row['step']:>4}"]
    for key, label in [("loss", "train loss"), ("val_loss", "val loss")]:
        if key in row:
            parts.append(f"{label} [bold]{row[key]:.3f}[/]")
    for key, value in row.items():
        if key.startswith("val_") and key != "val_loss":
            parts.append(f"{key[4:]} {value:.3f}")
    if "elapsed_s" in row:
        parts.append(f"[dim]{row['elapsed_s']}s[/]")
    return "  ".join(parts)


def sparkline(values: list[float]) -> str:
    bars = "▁▂▃▄▅▆▇█"
    if len(values) > 40:  # squeeze long runs into 40 buckets (mean of each)
        n = len(values)
        values = [sum(values[i * n // 40:(i + 1) * n // 40]) / max(1, len(values[i * n // 40:(i + 1) * n // 40])) for i in range(40)]
    lo, hi = min(values), max(values)
    span = (hi - lo) or 1.0
    return "".join(bars[int((v - lo) / span * (len(bars) - 1))] for v in values)
