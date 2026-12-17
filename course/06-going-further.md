# + · Going further

This page is for after the session, at your own pace. The [primer](../PRIMER.md) has the theory behind everything below.

## Triage, the supervised way

Mission 5 taught triage by trial and error. Here is the same task with plain supervised training, which shows the model the right answers. The task: sort customer emails into 8 intents (booking, amendment, cancellation, tracking, documents, rate quote, detention & demurrage, rollover complaint):

```bash
uv run ft eval Qwen/Qwen2.5-0.5B-Instruct --data data/triage
uv run ft train lora --data data/triage --out outputs/triage
uv run ft leaderboard --data data/triage
```

The trained model scores close to 100%. That mostly shows the test is too easy: generated emails are tidier than a real inbox. Write five messy emails yourself and try them in `uv run ft chat triage`.

## Your own task

1. Put `train.jsonl`, `valid.jsonl` and `test.jsonl` in a folder. The model learns from `train`. `valid` is a small set for checking progress during training. `test` is only for the final score. Use the same format as `data/booking/`: one conversation per line, where the last message is the answer you want. 100+ training examples is a good start.
2. Add a `task.json`, so `ft eval` and `ft leaderboard` can score your task. For answers that are labels, use `{"system": "<the instruction>", "scorer": "exact"}`. For JSON answers, use `"json_fields"` as the scorer (any set of fields works).
3. Train: `uv run ft train lora --data my-data --out outputs/my-run`

Long inputs are cut at 1024 tokens (word pieces), with a warning. You can raise that limit with `--max-len` if your laptop has enough memory.

Good candidates: routing tickets, normalising cargo descriptions, extracting fields from shipping instructions or arrival notices, drafting replies in your team's writing style.

**About real data:** this course runs everything on your laptop. But trained models remember their training data. Treat a trained model like a copy of the data it learned from. Only use real company or customer data where your data-handling rules allow it.

## Bigger models (up to ~8B, Mac)

Most chat models on Hugging Face (the site that hosts the models) work with `--model`. For anything 1B+ (a billion parameters or more), add `--dtype bfloat16`, which halves the memory needed. The models below are all Apache-2.0 or MIT licensed (permissive open-source licences) and need no sign-up:

| Size | Example | Where it trains |
|---|---|---|
| 0.1–0.5B | `HuggingFaceTB/SmolLM2-135M-Instruct`, `Qwen/Qwen2.5-0.5B-Instruct` (the course defaults) | Any laptop |
| 1.5–2B | `Qwen/Qwen2.5-1.5B-Instruct`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`, with `--dtype bfloat16` | Any Mac; CPU-only laptops are slow (30+ min) |
| 3–4B | `microsoft/Phi-4-mini-instruct` with `--dtype bfloat16`, or `mlx-community/Phi-4-mini-instruct-4bit` via `ft train qlora` | Mac with 16 GB+ |
| 7–8B | `mlx-community/Qwen2.5-7B-Instruct-4bit` via `uv run ft train qlora --model ...` | Mac with 16 GB+ (24 GB comfortable) |

The `4bit` models are compressed copies for QLoRA, which runs on a Mac only.

Check each model's licence before using it for anything beyond experiments.

## Take your model with you

LoRA training produces an adapter: a small add-on file that only works together with the original model. Merging combines the two into one normal model that runs on its own.

```bash
uv run ft merge lora        # bake the adapter into a standalone model: outputs/lora-merged
```

Ollama and LM Studio are apps that run models on your laptop. They need the model in a file format called GGUF. To get there, convert the merged model with [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `convert_hf_to_gguf.py`, then `ollama create my-model -f Modelfile` with `FROM ./my-model.gguf`.

## Read the code

The code is kept short:

| File | What |
|---|---|
| [`loop.py`](../src/ftcourse/loop.py) | The whole training loop |
| [`methods.py`](../src/ftcourse/methods.py) | Full fine-tuning, LoRA and QLoRA, one function each |
| [`rl.py`](../src/ftcourse/rl.py) | Reinforcement learning: try, score, compare, adjust |
| [`data.py`](../src/ftcourse/data.py) | How the shipping datasets are generated |
| [`score.py`](../src/ftcourse/score.py) | How the leaderboard scores work |

Real projects use [Hugging Face TRL](https://huggingface.co/docs/trl), [Unsloth](https://github.com/unslothai/unsloth), [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) or [mlx-lm](https://github.com/ml-explore/mlx-lm). These are the common training tools. They all run the same loop, with more features.
