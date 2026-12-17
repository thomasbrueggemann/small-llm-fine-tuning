# 2 · Train it

*15 minutes (start the command first, read while it runs)*

## Run

```bash
uv run ft train full
```

This takes about 1 minute on a Mac, and roughly 3–8 minutes on a CPU-only laptop. Read on while it runs.

## What's happening

The model reads a training email and predicts the JSON one **token** (a word or word piece) at a time. Training then measures how far off the prediction was. That number is the **loss**, and you can see it fall in the log.

Next, training adjusts the model's **weights** (its parameters, the numbers inside it) slightly, so the model is less wrong next time.

This repeats 120 times: 160 emails, 4 at a time, 3 passes. One pass is called an **epoch**.

That is the core of all **supervised** training: training with examples that include the right answer. Here is the loop, simplified from [`src/ftcourse/loop.py`](../src/ftcourse/loop.py):

```python
loss, metrics = loss_fn(model, batch)   # how wrong are we?
loss.backward()                         # which way to adjust each weight?
optimizer.step()                        # adjust them
optimizer.zero_grad()
```

This is a **full fine-tune**: training updates all 135 million weights. That is only affordable because the model is small. For bigger models you would use **LoRA**. LoRA leaves the model's weights unchanged (frozen) and trains a small add-on instead. You'll try it in mission 4.

## What to look for

When training finishes, the model is scored on the same 60 test emails as in mission 1:

```
Test-set score: valid JSON 100%  fields correct 98%  all fields correct 87%
```

The three numbers mean:

- **valid JSON**: the share of answers a program can read
- **fields correct**: the share of single fields (origin, quantity, ...) that are right
- **all fields correct**: the share of emails where every field is right. The leaderboard ranks by this number.

The model went from none to about 85% of emails fully right, in about a minute on a Mac. Your numbers may differ by a point or two.

Compare its answers with the untrained model's, and look at your leaderboard:

```bash
uv run ft compare
uv run ft leaderboard
```

## Try this

Write your own email to the trained model:

```bash
uv run ft chat full
```

Then make it harder: a typo in the port name, "two forty-footers", a date like "end of next month". Which one does the model get wrong first?

→ [Mission 3: Ports it hasn't seen](03-unseen-ports.md)
