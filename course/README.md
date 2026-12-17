# The Booking Desk Challenge

A hands-on afternoon: train a small language model on your laptop to turn booking emails into structured data.

Customers write booking requests in many different ways:

```
need space Pusan -> Mersin, 20x 20GP, green coffee beans. ready for pickup on sat 16 oct 2027.
```

Your booking system wants this:

```json
{"origin": "KRPUS", "destination": "TRMER", "container_type": "20DV", "quantity": 20, "commodity": "coffee beans", "cargo_ready_date": "2027-10-16", "reefer_temp_c": null, "dangerous_goods": null}
```

Look at just two fields. To get `quantity`, you have to recognise that `20x` tells you how many containers to book, while `20GP` describes the equipment. To get `origin`, you have to know that Pusan maps to `KRPUS`. **Which part would you teach a model, and which would you look up?**

Keep one booking handy as you work. Before each experiment, predict what will change, then check the actual answer alongside the score. The scores in these pages are from our runs, not targets you have to hit.

## The missions

| | Mission | Question | Time |
|---|---|---|---|
| 0 | [Setup](00-setup.md) (before the session) | How do we keep the experiment fair? | 15–20 min |
| 1 | [The starting model](01-the-untrained-model.md) | What can instructions alone do? | 10 min |
| 2 | [Train it](02-train-it.md) | How does an example change the next answer? | 15 min |
| 3 | [Ports it hasn't seen](03-unseen-ports.md) | How do we catch a real code for the wrong port? | 10 min |
| 4 | [Leaderboard](04-leaderboard.md) | How much of the model needs to change? | 60 min |
| 5 | [Reinforcement learning](05-reinforcement-learning.md) | What can a model learn from a score alone? | 25 min |
| + | [Going further](06-going-further.md) | How would you design and test your own task? | at home |

You need no maths or machine-learning experience. Start with [setup](00-setup.md). For more detail on the mechanisms and measurements, see the [primer](../PRIMER.md).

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
