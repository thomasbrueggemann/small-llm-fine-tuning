# 1 · The starting model

*10 minutes*

**Could we get away with just asking?** Training costs time and needs examples. If a clear instruction already gets the right booking, we can stop there.

Our starting model, **SmolLM2-135M-Instruct**, has already learned from text and practised following instructions. `base` in this course means *before our booking training*. The model has 135 million **weights**, numbers that determine which text it predicts next. Giving it instructions changes what it reads, but leaves those numbers alone.

## Be the answer key

Read this email first:

```
Hi team, please book 2 x 40HC from Shanghai to Rotterdam, furniture, cargo ready 15 March 2027. BR Anna
```

Which values can you copy? Which do you need to convert? What should go in the temperature field?

Here's the answer we'll use. JSON is a way to write named fields and their values so a program can read them.

```json
{
  "origin": "CNSHA",
  "destination": "NLRTM",
  "container_type": "40HC",
  "quantity": 2,
  "commodity": "furniture",
  "cargo_ready_date": "2027-03-15",
  "reefer_temp_c": null,
  "dangerous_goods": null
}
```

`40HC` is already in the right form. The date needs rearranging. The port names require a reference code called a UN/LOCODE. And `null` means the email didn't specify a value. A temperature of `0` would be a very different instruction.

## Give the model the same job

```bash
uv run ft chat --data data/booking
```

Look at the **system prompt** printed above `you>`. `--data data/booking` supplies the [instruction](../data/booking/task.json) naming all eight fields, the port code standard and the rule for missing values. It doesn't give the model our examples or a port directory.

Paste the email above, then send blank lines until `bot>` appears. Compare the answer with yours. Save one mistake to revisit in Mission 2. Type `exit` to leave.

Ours wrote `"Shaangzhou"` and `"Rothdam"`. Why could it produce something so odd? Look at the pieces it has to work with:

```bash
uv run ft inspect --text "Shanghai -> CNSHA"
```

Each coloured block is a **token**, a piece of text the model can choose in one step. The numbers below identify those pieces. The model predicts the next token, adds it to the answer and repeats. It can build a plausible-looking name one piece at a time without ever checking a map.

## Would you accept seven out of eight?

Imagine the model returned the exact JSON above except that it wrote `"Shanghai"` instead of `"CNSHA"`. A program can still read the object. Seven of eight fields are right. But the booking fails because the system needs a port code. The [scorer](../src/ftcourse/score.py) reports those three perspectives separately.

One email might be unusually easy or hard. Measure the **baseline**, our starting score, on the 60 test emails:

```bash
uv run ft eval base
```

We got **33% valid JSON**, **9% fields correct** and **0% all fields correct**. An unreadable answer gets no field credit. Pick a field in the breakdown and predict whether examples will help it more than the instruction did.

## Try this

Open `data/booking/train.jsonl` in a text editor. It holds 160 emails, one per line, each with the JSON we want back. This is the training data for Mission 2. Find:

- an email that uses the ISO container code `45G1`
- one with no cargo-ready date. What is the expected answer for that field?
- one that starts with a German or Spanish greeting

Every example repeats the same field names. Only some mention Shanghai. Which do you expect the model to learn first?

→ [Mission 2: Train it](02-train-it.md)
