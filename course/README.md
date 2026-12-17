# The Booking Desk Challenge

A hands-on afternoon: train a small language model on your laptop to turn booking emails into structured data.

Customers write booking requests in many different ways:

```
need space Pusan -> Mersin, 20x 20GP, green coffee beans. ready for pickup on sat 16 oct 2027.
```

Your booking system wants this:

```json
{"origin": "KRPUS", "destination": "TRMER", "container_type": "20DV", "quantity": 20, "commodity": "coffee beans", "cargo_ready_date": "2027-10-16", ...}
```

You start with a small language model that gets none of these fully right. You train it on your laptop until it gets most of them right. Then you try to improve the score.

## The missions

| | Mission | Training method | Time |
|---|---|---|---|
| 0 | [Setup](00-setup.md) (**before** the session, please) | none | 15–20 min |
| 1 | [The untrained model](01-the-untrained-model.md): how it does before training | none (baseline) | 10 min |
| 2 | [Train it](02-train-it.md): from 0 to ~85% | Full fine-tuning (supervised) | 15 min |
| 3 | [Ports it hasn't seen](03-unseen-ports.md): what training doesn't teach | none (testing the mission 2 model) | 10 min |
| 4 | [Leaderboard](04-leaderboard.md): try settings and methods, compare scores | Full fine-tuning, LoRA, QLoRA (Mac) | 60 min |
| 5 | [Reinforcement learning](05-reinforcement-learning.md): learning from a checker, and a reward that gets gamed | Reinforcement learning (simplified GRPO) | 25 min |
| + | [Going further](06-going-further.md): your own data, bigger models, export | LoRA on your own data, merging adapters | at home |

You need no maths and no machine-learning experience. You mostly run one-line commands and look at the results. If you prefer the theory, read the [primer](../PRIMER.md).

## Words you'll see

Each mission explains these when they come up.

| Word | Meaning |
|---|---|
| **Parameters**, **weights** | The numbers inside a model. Training adjusts them. "135M" means 135 million of them. |
| **Token** | A word or a piece of a word. Models read and write text in tokens. |
| **Fine-tuning** | Training an existing model further on your own examples. |
| **Epoch** | One pass over all training examples. |
| **Loss** | How wrong the model is on the training examples. Lower is better. |
| **Test set** | Emails kept away from training. They are used only for scoring. |
| **LoRA**, **QLoRA** | Cheaper ways to train: only a small add-on (the adapter) is trained. QLoRA does this on a compressed model. |
| **Reward** | In reinforcement learning, the score a program gives to one answer. |

## How long does a training run take?

| Your laptop | One training run |
|---|---|
| Apple Silicon Mac (M1 or newer) | 1–3 minutes |
| Windows/Linux laptop, CPU only | roughly 5–15 minutes, depending on the run and the laptop |

On slower machines, **start the training command first, then read the mission while it runs.** The warm-up run in setup shows how fast your laptop is.
