# 1 · The untrained model

*10 minutes*

The model for missions 1–4 is **SmolLM2-135M**, a language model with 135 million **parameters**. Parameters, also called weights, are the numbers inside the model that training adjusts. The file is about 270 MB, small enough to train on any laptop.

First, see how the model does before any training. This starting score is the **baseline**.

## Run

Give it a booking email:

```bash
uv run ft chat --data data/booking
```

Paste this, then press Enter twice. The model's answer appears after `bot>`. Type `exit` to leave the chat.

```
Hi team, please book 2 x 40HC from Shanghai to Rotterdam, furniture, cargo ready 15 March 2027. BR Anna
```

Then score the model on 60 test emails. The command compares every field of every answer with the correct one (`base` means the untrained model):

```bash
uv run ft eval base
```

## What to look for

- Only about a third of its answers are valid JSON. JSON is the structured format that booking systems read. "Valid" means a program can read it without errors.
- About 9% of the fields are right. None of the 60 emails is fully right.
- Ours turned Shanghai into `"Shaangzhou"`, Rotterdam into `"Rothdam"`, and left the date as `"15 March 2027"` instead of `"2027-03-15"`.

## Why

The model knows English and roughly what JSON looks like. It knows nothing about our conventions:

- UN/LOCODEs, the five-letter UN codes for ports (`CNSHA` for Shanghai, `NLRTM` for Rotterdam)
- our container codes
- ISO dates (year-month-day)

Conventions like these are what training teaches well.

## Try this

Open `data/booking/train.jsonl` in a text editor. It holds 160 emails, one per line, each with the JSON we want back. This is the training data for mission 2. Find:
- an email that uses the ISO container code `45G1`
- one with no cargo-ready date. What is the expected answer for that field?
- one that starts with a German or Spanish greeting

The emails vary a lot. The output format never does.

→ [Mission 2: Train it](02-train-it.md)
