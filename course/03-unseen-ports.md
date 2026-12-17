# 3 · Ports it hasn't seen

*10 minutes*

**A new email isn't necessarily a new port.** The 160 training emails and the 60 test emails use the same 32 port codes. The [generator](../src/ftcourse/data.py) draws both sets from one list. Our 87% tells us how often the model handles new combinations of familiar things. It tells us nothing directly about Jeddah.

## Change one word

Keep the destination, equipment, cargo and date fixed. Before you run this pair, predict which fields should change:

```bash
uv run ft compare full -q "Please book 1x 40HC Shanghai to Antwerp, auto parts, ready 2027-05-02" -q "Please book 1x 40HC Jeddah to Antwerp, auto parts, ready 2027-05-02"
```

Only `origin` should change, from `CNSHA` to `SAJED`. The destination should stay `BEANR`. Here's what our model gave us for the second route, showing just those two fields:

```json
{"origin": "AEJEA", "destination": "BEANR"}
```

`AEJEA` is a real code for Jebel Ali. **A check that asks only "does this code exist?" would approve the wrong shipment.** If your model got Jeddah right, try Montreal (`CAMTR`) or Gothenburg (`SEGOT`). The model may already know a pairing from earlier training. It has no directory to consult when it doesn't.

Why is this hard? The model saw hundreds of examples of port codes in these two slots. It learned a strong pattern for what belongs there. But no rule about the spelling of a city uniquely determines its assigned code. Another pass over the same 160 emails still won't show it `Jeddah → SAJED`. Adding examples could teach that pair. You'd face the same question again at the next new port.

## Fix the booking, then fix the process

Separate **extraction** (which words name the origin and destination?) from **lookup** (which codes belong to those names?). Try doing the two jobs yourself. Cover the model's answer and underline the route in the original email. In `Jeddah to Antwerp`, the name before `to` is the origin. Keep that text, even if the model predicted a different code.

Use this tiny stand-in for an official port directory:

| Name in the email | Country | Code |
|---|---|---|
| Jeddah | Saudi Arabia | `SAJED` |
| Jebel Ali | United Arab Emirates | `AEJEA` |
| Antwerp | Belgium | `BEANR` |
| Portland | United States (Oregon) | `USPDX` |
| Portland | United States (Maine) | `USPWM` |

Look up each **name**, not the suggested code. Jeddah has one match, `SAJED`. Antwerp has one match, `BEANR`. Replace the conflicting origin and keep the destination:

```json
{"origin": "SAJED", "destination": "BEANR"}
```

Now try `Portland to Antwerp` and `Montreal to Antwerp` against just this table. Would you release either booking?

Neither. Portland has two matches: ask for the state. Montreal has none in this table: check a fuller source or send it for review. Don't fall back to the model's guess. A port that was supplied but couldn't be resolved is different from a port the customer omitted.

## How would we automate that?

Our current `full` model was trained to return codes. It doesn't perform that lookup. To build the two-stage version, change the example answers and instructions to ask for the original names, such as `{"origin_text": "Jeddah", "destination_text": "Antwerp"}`. Include any country or state given. Teach the model to copy those words even when it hasn't seen the name before.

Then have ordinary code check the extracted text against the email and resolve it using a maintained directory, including known aliases like Busan and Pusan. Accept a code only on a unique match. Updating the directory now fixes coverage without retraining. The model can still swap the two names, so test the final route as well as the lookup.

**Keep two tests.** Use the original 60 emails to measure progress on familiar ports. Keep a separate set with unseen names, ambiguous names and the expected decisions, including "ask for clarification". Even 60 out of 60 on the first test gives you no evidence about the second. [Going further](06-going-further.md) shows how to write the new training examples and try the lookup in Python.

For now, set the directory aside. How much training do we need to handle the familiar bookings well?

→ [Mission 4: Leaderboard](04-leaderboard.md)
