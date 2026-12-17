# 5 · Reinforcement learning

*25 minutes*

**Can you learn the right answer if all you're told is whether your guess was right?** Imagine a customer writes, "Where is my container? The tracking link stopped working." You try `documentation` and get 0. You try `tracking` and get 1. You now have evidence to prefer one answer, even though nobody dictated what to type.

We'll switch to **email triage**: give each customer email one of [eight labels](../data/triage/task.json) for what the customer wants. Why switch? A model that sometimes finds the right label gives us useful successes and failures to compare. If we demanded all eight booking fields be correct and every attempt scored zero, there would be nothing to distinguish the attempts.

## Who sees the answer key?

We start with a fresh copy of Qwen2.5-0.5B, not the booking adapter. We still train a LoRA adapter. What changes is **where the feedback comes from**:

- In supervised training, we supply `tracking` as the target and measure the loss on its tokens, even if the model would never have tried that word.
- In **reinforcement learning (RL)**, the model writes its own attempts. A program called the **checker** compares each finished attempt with the stored label. The training signal is the **reward** it returns: 1 for a match, 0 otherwise. The checker still needs the answer key here.

## Work through one email

In evaluation the model always takes the most likely next token. During RL it **samples**: it draws from the next-token probabilities, so less likely answers get a chance too. Four attempts at the same email might look like this:

| Attempt | Reward for correctness | Relative to the group average |
|---|---|---|
| `documentation` | 0 | Below |
| `tracking` | 1 | Above |
| `rate_quote` | 0 | Below |
| `tracking` | 1 | Above |

The average is 0.5. Training nudges the adapter to make the tokens in the above-average attempts more likely for this input and those in the below-average attempts less likely. The relative score is called the **advantage**. We compare attempts at the *same* email so that an easy question doesn't set the bar for a hard one.

What if all four attempts are wrong? Each reward equals the average of zero. That email gives no update signal. Four correct attempts also tie. The useful groups are the ones where the checker can tell better attempts from worse ones.

This is a simplified form of **Group Relative Policy Optimization (GRPO)**. The "policy" is just how the model assigns probabilities to its next choices. You can follow the four steps in [`rl.py`](../src/ftcourse/rl.py): try, score, compare, nudge.

## Run

You already scored the starting point in setup. If you skipped it: `uv run ft eval Qwen/Qwen2.5-0.5B-Instruct --data data/triage`.

Then train:

```bash
uv run ft train rl
```

This takes about 2 minutes on a Mac, and roughly 8–15 minutes on a CPU-only laptop. Each of 30 rounds uses 8 training emails with 4 attempts each. The printed `reward` is the average over that round's 32 attempts. With the default checker, `reward` and `correct` should match. A harder batch or different guesses can make both jump around.

At the end we switch back to one answer per email on 48 separate test emails. That's why test accuracy needn't equal the last round's reward. Our test accuracy went from **31% to 60%**.

RL results vary a lot from run to run. Training makes random choices, and the **seed** is the number that fixes them. Changing only the seed, our runs landed anywhere from 60% to 90% (median about 80%). Try `--seed 1 --out outputs/rl-seed1` and compare on the leaderboard.

## A reward that can be gamed

Now change only the checker. Give 1 for *any* of the eight allowed labels and 0 for anything else. Go back to the table. All four answers now earn 1, so there's no signal favouring `tracking`. If a fifth attempt said `I think it is tracking`, it would lose to a bare `rate_quote`. What behaviour would that encourage?

```bash
uv run ft train rl --reward format --out outputs/rl-format
```

In our runs the reward reached 1.00 within about 10 rounds. Watch for the first point where `correct` and `reward` disagree. `correct` still measures whether the answer fits the email, but now it has no say in the update. Check the most frequent answers at the end.

Ours answered **`rate_quote` to all 48 test emails.** (Other runs picked `tracking` or `booking_request`; the label varies, the behaviour doesn't.) Every answer is a valid label, so the reward is fully satisfied. But the model is useless: **4–21% accuracy** across our runs, worse than before training.

Compare all triage runs:

```bash
uv run ft leaderboard --data data/triage
```

## Why

Remember Jeddah? Checking "is `AEJEA` a real code?" missed the mistake. Checking "is `rate_quote` a real label?" has exactly the same flaw. A model that always emits one valid label can get a perfect reward. Once every attempt earns 1, the checker gives no reason to change. This is **reward hacking**: the model satisfies the measure without doing the job.

## Try this

Would it help to reward "valid label, and different from the previous one"? Try alternating `tracking` and `rate_quote` without reading any email. That passes the new rule too. Before training, test a proposed checker on a deliberately bad strategy. For triage, the check that rules out both shortcuts is whether the label matches the particular email.

---

**Which would you use here?** We already have a correct label per email. Supervised training can learn from every one of them, even when all four guesses miss. RL is more attractive when checking a proposed solution is easier than writing one, for example when you have tests for a programming problem. Next, compare both approaches on the same triage emails.

Next steps: → [Going further](06-going-further.md)
