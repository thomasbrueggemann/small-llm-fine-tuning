"""Score an MLX model (+ optional adapter) on a test set, with the same scorer as `ft eval`.

    uv run python mlx/eval_mlx.py --model mlx-community/Qwen2.5-0.5B-Instruct-4bit --adapter outputs/mlx-qlora
    uv run python mlx/eval_mlx.py --model mlx-community/Qwen2.5-0.5B-Instruct-4bit          # base, for comparison
"""

import argparse
from pathlib import Path

from mlx_lm import generate, load

from ftcourse.common import read_jsonl
from ftcourse.score import fmt, load_task, score

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True)
parser.add_argument("--adapter")
parser.add_argument("--data", type=Path, default=Path("data/booking"))
args = parser.parse_args()

model, tokenizer = load(args.model, adapter_path=args.adapter)
rows = read_jsonl(args.data / "test.jsonl")
prompts = [r["messages"][:-1] for r in rows]
expected = [r["messages"][-1]["content"] for r in rows]
outputs = []
for i, conv in enumerate(prompts):
    text = tokenizer.apply_chat_template(conv, add_generation_prompt=True)
    outputs.append(generate(model, tokenizer, prompt=text, max_tokens=200).strip())
    print(f"[{i + 1}/{len(rows)}] {outputs[-1][:100]}")

for key, value in score(load_task(args.data), outputs, expected, prompts).items():
    print(f"{key:<22} {fmt(value, key)}")
