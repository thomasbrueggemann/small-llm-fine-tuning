# 4 · Leaderboard

*60 minutes*

**Goal: the highest SCORE on `uv run ft leaderboard`.** SCORE is the share of the 60 test emails where *every* field is right. Mission 2 reached about 85%. The best we have seen is 92%.

When you have a good result, `ft leaderboard` prints a "Share your best" line. Post that line in the session chat.

## Rules

1. Give every run its own name: `--out outputs/<your-name>-<idea>`
2. Never train on `data/booking/test.jsonl`. These are the test emails. A model that has seen them in training gets a score that means nothing.
3. Change one setting at a time. Then you know what made the difference.

## Settings to try

Each row is one experiment. Add `uv run` in front and your own `--out` name at the end, as in the example below the table.

| Setting | Try | What it does | Time on a Mac / CPU laptop |
|---|---|---|---|
| **Epochs** | `ft train full --epochs 2` (or 4, 5) | How many times the model reads all 160 training emails. One time is one epoch. | +20 s / +1–3 min per epoch |
| **Learning rate** | `ft train full --lr 2e-4` (default `5e-5`) | How much the weights change in each step. `2e-4` means 0.0002. Too big and each step goes too far. Too small and the model barely learns. | same |
| **LoRA on a 4× bigger model** | `ft train lora` | Leaves the weights of Qwen2.5-0.5B unchanged and trains a small add-on, called an adapter. Only 0.9% as many weights are trained. | ~1 min / ~5–15 min |
| **LoRA rank** | `ft train lora --rank 32` | The size of the adapter. A higher rank can learn more, but is more likely to memorise the training emails instead of the general pattern. | about the same |
| **QLoRA** (Mac only) | `ft train qlora` | LoRA on a compressed model. Each weight is stored in 4 bits (this is called quantisation), so the model takes about a quarter of the space. | ~1–2 min |
| **A bigger model** (Mac) | `ft train lora --model Qwen/Qwen2.5-1.5B-Instruct --dtype bfloat16` | 11× the size of our small model. ~3 GB download. `--dtype bfloat16` stores each weight in 16 bits instead of 32, which halves the memory needed. | ~3–4 min / too slow |

A full example:

```bash
uv run ft train lora --rank 16 --out outputs/anna-lora-r16
uv run ft leaderboard
```

## What to look for

- **Loss isn't the score.** Loss measures how wrong the model is token by token. `ft train full --epochs 1` cuts the loss by almost 90%, yet only about 10% of emails come out fully right. Only the test score tells you how useful the model is.
- **Look at the mistakes.** `uv run ft eval <run>` shows the score for each field. Replace `<run>` with a name from the leaderboard. Which field is wrong most often?
- **Bigger doesn't clearly help.** All our trained runs scored between 87% and 92%. With only 60 test emails, one email is worth 1.7 points, so these scores are too close to tell apart. Even a model 11× bigger wasn't clearly better. On a narrow task, data and settings matter more than size.

## Why

This is the normal way of working in machine learning: change one thing, train, score on data the model has never seen, keep what works.

One caveat. If you pick the winner by its test score, you slowly fit your choices to these 60 emails. This is a mild form of overfitting to the test set: the score looks better than the model would do on new emails. In a real project you would compare settings on a third set of emails, the validation set (`valid.jsonl`), and look at the test set once, at the end. For this exercise we accept that.

→ [Mission 5: Reinforcement learning](05-reinforcement-learning.md)
