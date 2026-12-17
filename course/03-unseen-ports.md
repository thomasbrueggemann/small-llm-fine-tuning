# 3 · Ports it hasn't seen

*10 minutes*

The training emails cover 32 ports. What happens with a port that is not one of them?

## Run

```bash
uv run ft chat full
```

Paste this email, then press Enter twice:

```
Please book 1x 40HC Jeddah to Antwerp, auto parts, ready 2027-05-02
```

## What to look for

Ours answered:

```json
{"origin": "AEJEA", "destination": "BEANR", "container_type": "40HC", "quantity": 1, "commodity": "auto parts", "cargo_ready_date": "2027-05-02", ...}
```

The JSON is valid. The container code and the date are correct. The origin port is wrong: `AEJEA` is Jebel Ali in Dubai, the closest port the model knows. Jeddah is `SAJED`.

Try a few more: Montreal (`CAMTR`), Valparaíso (`CLVAP`), Gothenburg (`SEGOT`). Ours answered Le Havre (`FRLEH`) for Montreal. For Valparaíso it invented `NLVAR`. For "Gothenburg to Shanghai" it invented the destination code `ZHPRD`.

## Why

**Training teaches the job well and facts poorly.** The model learned the *job*: read the email, fill in the JSON, use codes. It also learned the codes for the 32 ports it saw many times. For any other port it picks the nearest code it knows, or it produces something that looks like a code. The output gives no sign that the model is guessing.

This matters for any real use of fine-tuning. Do not rely on the model for facts. Check every code against master data, the official reference list of ports and codes.

## Try this

Find a wrong answer in a *different* field. Ideas:

- a container type the model never saw (`20' open top`, `flat rack`)
- a commodity that isn't in the training data
- a reefer (refrigerated container) temperature in Fahrenheit
- a date like "next Friday"

Note the most interesting one for the discussion at the end of the session.

→ [Mission 4: Leaderboard](04-leaderboard.md)
