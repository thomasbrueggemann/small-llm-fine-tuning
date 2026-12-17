"""Shared helpers: device choice, model loading, data -> tensors, generation.

Everything the missions need, in one place, with nothing hidden behind a framework.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")  # noisy on Windows
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

import logging  # noqa: E402

# Harmless macOS-only warning from torch.distributed; hide it so learners aren't alarmed.
logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)

import torch  # noqa: E402
from rich.console import Console  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.disable_progress_bar()
import warnings  # noqa: E402

from huggingface_hub.utils import logging as hub_logging  # noqa: E402

hub_logging.set_verbosity_error()  # "unauthenticated requests" nag: a token is optional here
warnings.filterwarnings("ignore", message=".*[Pp]osition ids are not supported.*")
warnings.filterwarnings("ignore", message=".*pin_memory.*")

console = Console()

# The main model: a 135M-parameter model, small enough to fully train on any laptop CPU in minutes.
DEFAULT_MODEL = os.environ.get("FT_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct")
# The bigger brain for LoRA and QLoRA (4x the size; LoRA keeps it affordable).
LORA_MODEL = os.environ.get("FT_LORA_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

def _find_root() -> Path:
    """The repo folder, so `ft` works no matter which directory you run it from."""
    here = Path(__file__).resolve().parents[2]  # src/ftcourse/common.py -> repo root
    return here if (here / "course").is_dir() else Path.cwd()


ROOT = _find_root()
DATA_DIR = ROOT / "data"
BOOKING_DIR = DATA_DIR / "booking"   # the main dataset
TRIAGE_DIR = DATA_DIR / "triage"     # mission 5 (RL)
OUT_DIR = ROOT / "outputs"


# --------------------------------------------------------------------------- device


def pick_device(force: str | None = None) -> str:
    """Apple Silicon GPU (MPS) if there is one, otherwise CPU. Override with --device or FT_DEVICE."""
    force = force or os.environ.get("FT_DEVICE")
    if force:
        return force
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- models


def load_tokenizer(name: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(name: str, device: str, dtype: str | None = None):
    """Load a causal LM. float32 by default: simple and numerically safe for small models.

    bfloat16 halves the memory (2 bytes per weight), which is what lets 1.5B+
    models train on a 16 GB laptop. Set it with --dtype bfloat16 or FT_DTYPE.
    """
    dtype = dtype or os.environ.get("FT_DTYPE", "float32")
    from transformers import AutoModelForCausalLM

    with console.status(f"Loading [bold]{name}[/] (first time downloads it)..."):
        model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype)).to(device)
    return model


def list_runs() -> list[str]:
    return sorted(p.parent.name for p in OUT_DIR.glob("*/run.json"))


def load_run(run_dir: Path, device: str):
    """Load a trained run from outputs/<name>: full model or LoRA adapter."""
    meta = json.loads((run_dir / "run.json").read_text())
    if meta.get("engine") == "mlx":
        raise SystemExit(
            f"{run_dir.name} was trained with Apple MLX. Chat with it using:\n"
            f"  uv run mlx_lm.chat --model {meta['base_model']} --adapter-path {run_dir.as_posix()}"
        )
    dtype = meta.get("dtype")  # reload in the precision it was trained in
    base_name = meta["base_model"]
    if (ROOT / base_name).is_dir():  # an earlier run (e.g. RL on top of `full`) rather than a Hugging Face id
        base_name = str(ROOT / base_name)
    if meta["method"] == "full":
        tok = load_tokenizer(str(run_dir))
        model = load_model(str(run_dir), device, dtype=dtype)
    else:
        from peft import PeftModel

        tok = load_tokenizer(base_name)
        base = load_model(base_name, device, dtype=dtype)
        model = PeftModel.from_pretrained(base, str(run_dir)).to(device)
    model.eval()
    return model, tok, meta


def count_params(model) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def describe_params(model) -> None:
    trainable, total = count_params(model)
    console.print(
        f"Trainable parameters: [bold cyan]{trainable:,}[/] of {total:,} "
        f"([bold]{100 * trainable / total:.3f}%[/])"
    )


# --------------------------------------------------------------------------- data


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_split(data_dir: Path, split: str) -> list[dict]:
    path = Path(data_dir) / f"{split}.jsonl"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run `uv run ft data` first (or check --data).")
    return read_jsonl(path)


def chat_text(tok, messages: list[dict], add_generation_prompt: bool = False) -> str:
    return tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt
    )


def encode_example(tok, messages: list[dict], max_len: int = 1024) -> dict | None:
    """Turn one conversation into input_ids + labels.

    The key idea of supervised fine-tuning: the loss is only computed on the
    final assistant reply. Every prompt token gets label -100, which PyTorch's
    cross-entropy ignores. So the model learns to *answer*, not to *ask*.

    Returns None if the example is so long that no answer token survives the
    max_len cut: training on it would teach nothing (and produce NaN losses).
    """
    prompt = chat_text(tok, messages[:-1], add_generation_prompt=True)
    full = chat_text(tok, messages)
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    all_ids = tok(full, add_special_tokens=False)["input_ids"]
    full_ids = all_ids[:max_len]
    labels = ([-100] * len(prompt_ids) + full_ids[len(prompt_ids):])[: len(full_ids)]
    if all(x == -100 for x in labels):
        return None
    return {"input_ids": full_ids, "labels": labels, "truncated": len(all_ids) > max_len}


def encode_rows(tok, rows: list[dict], max_len: int = 1024) -> list[dict]:
    """encode_example for a whole split, with a warning instead of silent truncation."""
    encoded = [encode_example(tok, r["messages"], max_len) for r in rows]
    dropped = sum(e is None for e in encoded)
    cut = sum(1 for e in encoded if e is not None and e["truncated"])
    if dropped or cut:
        console.print(
            f"[yellow]Warning: {cut} example(s) longer than {max_len} tokens were cut short, and "
            f"{dropped} were skipped because the answer didn't fit at all. Raise --max-len "
            "(costs memory) or shorten the inputs.[/]"
        )
    kept = [e for e in encoded if e is not None]
    if not kept:
        raise SystemExit("No usable training examples left. Raise --max-len.")
    return kept


def collate(batch: list[dict], pad_id: int, device: str) -> dict:
    """Pad a list of examples to the same length (right padding)."""
    width = max(len(x["input_ids"]) for x in batch)
    ids, labels, mask = [], [], []
    for x in batch:
        pad = width - len(x["input_ids"])
        ids.append(x["input_ids"] + [pad_id] * pad)
        labels.append(x["labels"] + [-100] * pad)
        mask.append([1] * len(x["input_ids"]) + [0] * pad)
    return {
        "input_ids": torch.tensor(ids, device=device),
        "labels": torch.tensor(labels, device=device),
        "attention_mask": torch.tensor(mask, device=device),
    }


# --------------------------------------------------------------------------- generation


@torch.no_grad()
def generate(model, tok, questions: list, max_new_tokens: int = 160, system: str | None = None) -> list[str]:
    """Greedy answers for a batch (left padding, so they all end together).

    Each item is either a question string or a full list of chat messages.
    """
    model.eval()
    prompts = []
    for q in questions:
        if isinstance(q, str):
            q = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": q}]
        prompts.append(chat_text(tok, q, add_generation_prompt=True))
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    tok.padding_side = "right"
    device = next(model.parameters()).device
    enc = {k: v.to(device) for k, v in enc.items()}
    out = model.generate(
        **enc,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tok.pad_token_id,
    )
    new = out[:, enc["input_ids"].shape[1]:]
    return [t.strip() for t in tok.batch_decode(new, skip_special_tokens=True)]




def run_test_set(model, tok, data_dir: Path, limit: int | None = None, max_new_tokens: int = 160):
    """Answer every held-out test example and score it with the dataset's scorer."""
    from .score import load_task, score

    rows = load_split(data_dir, "test")[:limit]
    prompts = [r["messages"][:-1] for r in rows]
    expected = [r["messages"][-1]["content"] for r in rows]
    outputs: list[str] = []
    with console.status(f"Answering {len(rows)} test examples..."):
        for i in range(0, len(prompts), 8):
            outputs += generate(model, tok, prompts[i : i + 8], max_new_tokens=max_new_tokens)
    return prompts, expected, outputs, score(load_task(data_dir), outputs, expected, prompts)
