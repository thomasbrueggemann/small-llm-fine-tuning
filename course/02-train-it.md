# 2 · Train it

*15 minutes*

**What does it mean to learn from a correct answer?** In Mission 1 we asked for port codes. Now we'll show the model what a correct conversion looks like. Inspect training example 35 (counting from zero):

```bash
uv run ft inspect --example 35
```

Find `from Shanghai to Gdansk` in the email and `"origin": "CNSHA"` in the reply. The three views show the stored conversation, the text with markers for who is speaking (the **chat template**), and finally the tokens.

The grey tokens are the instruction and email. The model can read them, but we don't give it points for predicting the customer's greeting or signature. Only the green answer tokens count towards the training error. This is **masking the prompt**. We want the model to answer an email, not to write the next email in the customer's style.

## Train a fresh copy

```bash
uv run ft train full
```

This takes about 1 minute on a Mac, and roughly 3–8 minutes on a CPU-only laptop. Read on while it runs.

## Follow one prediction

Imagine pausing just after `{"origin": "`. The model gives each possible next token a probability. The answer key tells us which token actually begins the code. If the model gave that token a 1% chance, the penalty is large. At 90% the penalty is small. The average penalty over the answer tokens is the **loss**.

Here's a difference you can't see in chat. During training, even if the model would have started the code incorrectly, the **next** prediction gets the correct prefix from the answer key. That lets it practise the rest of the answer too. In chat it has to continue from its own choices. One early mistake can lead to several more.

How do we turn a penalty into a better answer? For each adjustable weight, training works out how a tiny change would affect the loss. This is the **gradient**. An **optimiser** uses those gradients and a history of recent ones to nudge the weights towards lower loss. The same weights help answer many emails, so a change that helps one example can help others, or hurt them.

That's **supervised learning**: the example supplies the desired answer. Here's one update, simplified from [`loop.py`](../src/ftcourse/loop.py):

```python
loss, metrics = loss_fn(model, batch)   # how wrong are we?
loss.backward()                         # which way to adjust each weight?
optimizer.step()                        # adjust them
optimizer.zero_grad()                   # clear gradients for the next batch
```

`full` means all 135 million weights are adjustable. We combine four emails (a **batch**) before each update. One pass through 160 emails is an **epoch**: 40 updates. Three passes give 120 updates, not 480 different emails.

## Read the two losses

At step 0, `val loss` measures the starting model on 16 validation emails. Every ten steps, compare two trends:

- **Train loss** is for the latest batch. A single difficult batch can make it jump.
- **Val loss** uses the same separate examples each time, without changing the weights. If both losses fall, the changes are helping beyond the practice emails. If training loss keeps falling while validation loss rises over several checks, the model may be **overfitting**: getting better at the practice set at the expense of new examples.

Both losses use the correct prefix. To find out whether the model can finish a booking unaided, we have to let it generate the whole answer.

## Can it finish a whole booking?

When training finishes, the model is scored on the same 60 test emails as in Mission 1. Here's one of our runs:

```
Test-set score: valid JSON 100%  fields correct 98%  all fields correct 87%
```

The three numbers mean:

- **valid JSON**: the share of answers a program can read
- **fields correct**: the share of single fields (origin, quantity, ...) that are right
- **all fields correct**: the share of emails where every field is right. The leaderboard ranks by this number.

How can 98% of fields be right but only 87% of emails? If eight different emails each have one error, that's just 8 errors in 480 fields, but 8 failed bookings out of 60.

Now repeat Mission 1's email with both models. `compare` gives them the same instruction and text:

```bash
uv run ft compare base full -q "Hi team, please book 2 x 40HC from Shanghai to Rotterdam, furniture, cargo ready 15 March 2027. BR Anna"
```

Did the mistake you saved disappear? Check the date and the two `null` values too. Now change just one thing:

```bash
uv run ft chat full
```

Remove the date from the Shanghai email. Only `cargo_ready_date` should change, to `null`. If the model still fills it in, look for missing dates in the training data: what kinds of examples might help?

We've seen Shanghai in example 35. A correct `CNSHA` could mean the model learned that particular pairing. How would we tell whether it can handle a port outside the training list?

→ [Mission 3: Ports it hasn't seen](03-unseen-ports.md)
