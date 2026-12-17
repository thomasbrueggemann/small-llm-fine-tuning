# 4 · Leaderboard

*60 minutes*

**Could you get the same bookings right with less training?** Mission 3 showed why a port directory matters. Keep that separate: this leaderboard scores the model alone on the original 60 emails, with no directory and no unseen ports.

## 1. Read the scoreboard before changing anything

```bash
uv run ft leaderboard
```

Find `warm-up` from setup and `full` from Mission 2. `SCORE` counts emails with every field right. `fields` gives partial credit. `trained` is the percentage of weights that could change, not how far through training you got. Both of these runs trained 100% of the weights, but one stopped after 10 updates and the other after 120.

The command just reads saved results. Give each experiment a new `--out` folder so you keep the old one. Never train on `test.jsonl`: we want to measure how well the model handles emails it didn't practise.

## 2. Is one pass enough?

Every training reply contains `"origin"` but only a few contain `CNSHA`. If repeated tokens get easier first, which number should improve faster: valid JSON or complete bookings? Change only the number of passes from Mission 2:

```bash
uv run ft train full --epochs 1 --out outputs/one-pass
uv run ft eval one-pass full
uv run ft compare one-pass full
```

`eval` breaks down errors by field. `compare` shows the first three test emails with the answer key. Find one value the extra passes fixed or broke. If the first three are identical, try `uv run ft compare one-pass full -n 10`.

Here's what happened in our runs:

| Passes | Valid JSON | Fields right | Every field right |
|---|---|---|---|
| 1 | 100% | 79% | 10% |
| 3 | 100% | 98% | 87% |

One pass cut validation loss from 1.28 to 0.16. The model earned that improvement across lots of tokens, including predictable punctuation and field names. But a single wrong digit in the date still costs a whole booking. That's how we got readable JSON for every email and only six complete successes.

## 3. Why train only part of a model?

In a full fine-tune, the optimiser keeps two extra numbers per weight to track past gradients. Add the weight itself and its gradient and you have four numbers to store for every adjustable weight, before counting the working space needed to read the email. That's expensive as the model grows.

The model already knows a lot about language. The same changes could help across many bookings: pay attention to the words after "from", put the origin first, write `null` for missing fields. If the job needs only a few shared changes, could we keep the original calculation and learn a small **correction** alongside it?

That's **LoRA**, short for *Low-Rank Adaptation*. A layer is one stage of the model's calculation. In many layers, LoRA adds a second path called an **adapter**:

```text
                 original calculation (frozen)
                /                             \
layer input ---                                + ---> layer output
                \                             /
                 narrow down, then widen again
                      (trainable correction)
```

Both paths see the input. The layer adds their results. Training still measures the same answer-token loss as in Mission 2, but only the correction can change. **Frozen** means the original weights still do work, just without getting updates.

Why two stages? Imagine a layer taking 100 numbers in and sending 100 out. A full table connecting every input to every output has 100 × 100 = 10,000 weights. Send the correction through just 8 intermediate numbers and it needs 100 × 8 plus 8 × 100 = 1,600 weights. That width, 8, is the **rank**. A narrow path is cheap, but limits the changes the adapter can express.

Try the default rank of 8. Allow about a minute on a Mac or 5–15 minutes on a CPU laptop:

```bash
uv run ft train lora
uv run ft leaderboard
```

Compare `trained`, `time`, `SCORE` and the `Saved to` size in the training log. Our adapter was about 18 MB versus 540 MB for `full`. The adapter needs the original model to work. Training fewer weights saves space, but the email still passes through the whole model, so it needn't finish faster.

**Do these rows tell us whether LoRA is better than full fine-tuning?** No. The defaults change several things at once:

| Run | Starting model | Passes | Peak learning rate | What changes |
|---|---|---|---|---|
| `full` | SmolLM2-135M | 3 | `5e-5` | All weights |
| `lora` | Qwen2.5-0.5B (about 500 million weights) | 2 | `2e-4` | Adapters only (about 0.9%) |

The **learning rate** sets the scale of each update. `5e-5` means 0.00005. The optimiser gradually raises the rate at the start and reduces it towards the end. Too small and we may barely change the model in the time available. Too large and an update can undo useful work.

## 4. Pick one question to investigate

Make a prediction first. Choose one pair below. On a slower laptop, split experiments with a neighbour.

**Would a wider adapter help?** Compare this with `lora`. Doubling rank doubles the number of weights in the two correction tables. That gives the model more freedom to fit the training data. Check whether validation loss and the test score benefit too.

```bash
uv run ft train lora --rank 16 --out outputs/lora-r16
uv run ft eval lora lora-r16
```

**Would larger steps help?** Compare this with `full`. The same model gets the same three passes, but with a fourfold increase in the peak learning rate. Watch for validation loss that starts to rise or jump around.

```bash
uv run ft train full --lr 2e-4 --out outputs/full-faster-steps
uv run ft eval full full-faster-steps
```

**What if we train adapters on the original small model?** Match `full` on starting model, epochs and learning rate. You're comparing the two methods under one set of settings, not finding the best settings for each.

```bash
uv run ft train lora --model HuggingFaceTB/SmolLM2-135M-Instruct --epochs 3 --lr 5e-5 --out outputs/small-lora
uv run ft eval full small-lora
```

## 5. Optional on Apple Silicon: what if the frozen model is too big?

LoRA saves optimiser memory, but the original weights still have to fit. **Quantisation** rounds those numbers to a smaller set of possible values. Four bits can select just 16 values. Compared with 16-bit weights, the raw weight data takes a quarter of the space, at the cost of some precision.

**QLoRA** keeps the frozen model compressed and trains the small correction in higher precision. This is why setup downloaded a second copy of Qwen on Macs:

```bash
uv run ft train qlora --out outputs/qwen-4bit
uv run ft leaderboard
```

Compare with `lora` as a practical alternative. The training software also changes to Apple's MLX, so don't attribute a small difference to rounding alone. Use the saved leaderboard score here: `ft eval` and `ft compare` can't load MLX adapters.

## Choose a run you can defend

Run `uv run ft leaderboard`. In [our runs](../PRIMER.md), `full` scored 87% and a much larger model scored 92%. That's 52 versus 55 correct emails, a gap of just three bookings. Which errors changed in your comparison? If two runs are close, would you prefer the one that trains faster or the one that takes less space to save?

Share the "Share your best" line in the session chat with one sentence: *I changed ___, expected ___, and saw ___.* Include one limitation. For example, choosing the highest score over many runs lets these 60 examples influence your decisions. For a real project, choose settings on validation data and save a fresh test set for one final check.

So far we've changed **which weights learn** and **how far they move**. The answer key still tells the model what every next token should be. What if we give it only a score after it finishes?

→ [Mission 5: Reinforcement learning](05-reinforcement-learning.md)
