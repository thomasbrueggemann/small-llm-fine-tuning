# 5 · Reinforcement learning

*25 minutes*

So far, training showed the model the right answers. This time it does not. The model only gets a **checker**: a small program that scores its answers.

The task is **email triage**: sort each customer email into one of 8 intents (what the customer wants): `booking_request`, `booking_amendment`, `cancellation`, `tracking`, `documentation`, `rate_quote`, `detention_demurrage`, `rollover_complaint`. The model is Qwen2.5-0.5B, the bigger model from mission 4. It has not been trained on this task. Before training it gets about **31%** right.

## How it works

For each email, the model writes **4 different answers**. The checker scores each one: 1 if it is the right label, 0 if not. This score is the **reward**. Training then adjusts the weights (the numbers inside the model). Answers that scored above the average of their group of 4 become more likely. The others become less likely. This repeats for 30 rounds.

This is **reinforcement learning (RL) with a verifiable reward**. "Verifiable" means a program can check it. Our version is a simplified version of GRPO, a method used to train reasoning models such as DeepSeek-R1. Wherever a program can check an answer, the model can learn from that check alone. The code is all in one file: [`src/ftcourse/rl.py`](../src/ftcourse/rl.py).

## Run

You already scored the starting point in setup. If you skipped it: `uv run ft eval Qwen/Qwen2.5-0.5B-Instruct --data data/triage`.

Then train:

```bash
uv run ft train rl
```

This takes about 2 minutes on a Mac, and roughly 8–15 minutes on a CPU-only laptop. The `reward` column in the log is the average reward of each round. It rises, but it jumps up and down a lot, because each round is only 8 emails.

At the end, the model is scored on 48 test emails that it never practised on. With the default settings it went from **31% to 60%** for us, without being shown a single right answer.

RL results vary a lot from run to run. Training makes random choices, and the **seed** is the number that fixes them. Changing only the seed, our runs landed anywhere from 60% to 90% (median about 80%). Try `--seed 1 --out outputs/rl-seed1` and compare on the leaderboard.

## A reward that can be gamed

To game a reward means to collect it without doing the real task. Here is a reward that sounds reasonable: *"answer with one of the valid labels"*. It checks the format. It does not check whether the label fits the email.

```bash
uv run ft train rl --reward format --out outputs/rl-format
```

The reward reaches 1.00, the maximum, within about 10 rounds. Now look at the `correct` column. It shows how often the label was actually right, and is not used for training. Also look at the line that lists the model's most frequent answers.

Ours answered **`rate_quote` to all 48 test emails.** (Other runs picked `tracking` or `booking_request`; the label varies, the behaviour doesn't.) Every answer is a valid label, so the reward is fully satisfied. But the model is useless: **4–21% accuracy** across our runs, worse than before training.

Compare all triage runs:

```bash
uv run ft leaderboard --data data/triage
```

## Why

The model optimises what you reward, not what you meant. Giving the same label every time is the easiest way to always be "valid". This is called **reward hacking**: the model satisfies the metric (the number you measure) without doing the task. It is a known problem in RL at every model size, and the reason to always read the outputs, not just the metrics.

## Try this

Can you write a reward that is harder to game? Open [`rl.py`](../src/ftcourse/rl.py) and look at `label_format`, the function behind the `format` reward. What would a model do with a reward like "valid label, and not the same label as last time"? (It would likely find a different shortcut.)

---

**That's the end of the course.** You trained a small model from 0 to about 85% on booking emails. You saw where it guesses. And you saw RL both learn a task and exploit a weak reward.

Next steps: → [Going further](06-going-further.md)
