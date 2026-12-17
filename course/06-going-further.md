# + · Going further

This page is for after the session, at your own pace. Start with the question behind your next experiment: **what mistake do you want to stop, and how will you know you've stopped it?**

## Triage, the supervised way

Mission 5 used a correct label to grade four guesses. Now use that same label as the answer to imitate. Keep the starting Qwen model, the adapter method and the test emails fixed. Predict which approach will make better use of an email where the starting model never guesses the right label.

```bash
uv run ft eval Qwen/Qwen2.5-0.5B-Instruct --data data/triage
uv run ft train lora --data data/triage --out outputs/triage
uv run ft leaderboard --data data/triage
```

Compare `triage` with `rl` on **accuracy and time**. RL spends time generating attempts and can get a whole group of ties. Supervised training can go straight to scoring the correct tokens. The two commands use different numbers of updates, so this compares two practical recipes, not equal amounts of training.

Our supervised run scored close to 100%. Before concluding the job is done, try `uv run ft chat triage` with these two emails:

```text
Please cancel booking TST123456.
```

```text
Please don't cancel booking TST123456. Just move it to Friday.
```

The first asks for `cancellation`, the second for `booking_amendment`. Both contain "cancel". This pair helps distinguish following the request from spotting a keyword. Write five more pairs before looking at the predictions. Keeping the difficult cases gives you a repeatable test for the next model.

## Build the lookup from Mission 3

You can try the directory step before training anything. Start `uv run python` and paste this example. The strings stand in for the names extracted from the email:

```python
ports = {"Jeddah": ["SAJED"], "Jebel Ali": ["AEJEA"], "Antwerp": ["BEANR"],
         "Portland": ["USPDX", "USPWM"]}

def resolve(name):
    matches = ports.get(name, [])
    if not matches:
        return "Review: no match"
    if len(matches) > 1:
        return "Ask for the state"
    return matches[0]

print(resolve("Jeddah"), resolve("Antwerp"))
print(resolve("Portland"), resolve("Montreal"))
```

You should see `SAJED BEANR`, then two different reasons to stop. Add `ports["Montreal"] = ["CAMTR"]` and try `print(resolve("Montreal"))` again. The answer changes immediately. No model weights changed. Type `exit()` to leave Python.

This tiny directory assumes exact spellings and US states for the Portland example. A real lookup needs aliases, location context and a maintained source. Keep review decisions separate from code values in a booking system.

## Design the training data

Start with examples where two people might disagree. If a customer asks for a quote and a booking in one message, should the answer be one label, two labels or a request for review? Decide before labelling. Otherwise identical requests can teach opposite lessons.

For a follow-up to Mission 3, teach **only route extraction**. One line of training data could be:

```json
{"messages":[{"role":"system","content":"Copy the origin and destination names from the email as JSON. Use null for missing names."},{"role":"user","content":"Two boxes from Busan to Antwerp, please."},{"role":"assistant","content":"{\"origin_text\":\"Busan\",\"destination_text\":\"Antwerp\"}"}]}
```

Add examples that reverse the wording ("deliver to Antwerp, loading in Busan") and omit one end of the route. Reserve whole ports and their aliases for testing. If you test on Pusan after training on Busan, you've tested a spelling change rather than a new port. Keep near-duplicates and replies to the same email together when splitting the data.

1. Put `train.jsonl`, `valid.jsonl` and `test.jsonl` in a folder. The model learns from `train`. `valid` is a small set for checking progress during training. `test` is only for the final score. Use the same format as `data/booking/`: one conversation per line, where the last message is the answer you want. 100+ training examples is a good start.
2. Add a `task.json`, so `ft eval` and `ft leaderboard` can score your task. For answers that are labels, use `{"system": "<the instruction>", "scorer": "exact"}`. For JSON answers, use `"json_fields"` as the scorer (any set of fields works).
3. Train: `uv run ft train lora --data my-data --out outputs/my-run`

Use the same system instruction in `task.json` and the conversations so chat asks for the task you taught. For the route example, `json_fields` checks the two copied names. To test the full process, pass the predicted names to `resolve` and compare the final codes or review decisions with your answer key. A correct extraction can still expose a gap in your directory: try Busan with the table above.

Long inputs are cut at 1024 tokens (word pieces), with a warning. The answer comes last, so a long forwarded thread can crowd out the very tokens you're trying to teach. Inspect long examples before raising `--max-len`, which uses more memory.

Good candidates: routing tickets, normalising cargo descriptions, extracting fields from shipping instructions or arrival notices, drafting replies in your team's writing style.

**About real data:** this course runs everything on your laptop. But trained models remember their training data. Treat a trained model like a copy of the data it learned from. Only use real company or customer data where your data-handling rules allow it.

## Bigger models (up to ~8B, Mac)

Before downloading a bigger model, sort the mistakes. A missing directory entry calls for better reference data. Inconsistent answers call for clearer labels. If the model still misses negation or mixes up roles across long sentences despite varied, consistent examples, try a larger model on the same difficult pairs.

Most chat models on Hugging Face (the site that hosts the models) work with `--model`. For anything 1B+ (a billion parameters or more), add `--dtype bfloat16`, which halves the memory needed. The models below are all Apache-2.0 or MIT licensed (permissive open-source licences) and need no sign-up:

| Size | Example | Where it trains |
|---|---|---|
| 0.1–0.5B | `HuggingFaceTB/SmolLM2-135M-Instruct`, `Qwen/Qwen2.5-0.5B-Instruct` (the course defaults) | Any laptop |
| 1.5–2B | `Qwen/Qwen2.5-1.5B-Instruct`, `HuggingFaceTB/SmolLM2-1.7B-Instruct`, with `--dtype bfloat16` | Any Mac; CPU-only laptops are slow (30+ min) |
| 3–4B | `microsoft/Phi-4-mini-instruct` with `--dtype bfloat16`, or `mlx-community/Phi-4-mini-instruct-4bit` via `ft train qlora` | Mac with 16 GB+ |
| 7–8B | `mlx-community/Qwen2.5-7B-Instruct-4bit` via `uv run ft train qlora --model ...` | Mac with 16 GB+ (24 GB comfortable) |

The `4bit` models are compressed copies for QLoRA, which runs on a Mac only in this course. To compare with Mission 4's default `lora` run, try this larger model (~3 GB download):

```bash
uv run ft train lora --model Qwen/Qwen2.5-1.5B-Instruct --dtype bfloat16 --out outputs/qwen-large
uv run ft eval lora qwen-large
```

Check which errors went away and which appeared. `bfloat16` stores weights in 16 bits rather than 32, so both size and numerical precision changed. A small score difference alone isn't evidence that more parameters helped.

Check each model's licence before using it for anything beyond experiments.

## Take your model with you

If you have separate booking and triage adapters for the same Qwen model, keeping them separate lets you store the original weights once. If you want one self-contained model instead, **merging** adds the learned correction to each original weight table. It's the same calculation as the two paths in Mission 4, combined ahead of time. No new examples or training are involved.

Use the `triage` adapter from the first exercise. `ft merge` supports the course's LoRA and RL runs, not its MLX QLoRA runs.

```bash
uv run ft merge triage
uv run ft compare triage triage-merged --data data/triage
```

Expect similar answers. A small rounding difference can change a close prediction, but a systematic change is a reason to check the model and prompt before converting anything else.

For a GGUF file to use in Ollama or LM Studio, convert `outputs/triage-merged` with [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `convert_hf_to_gguf.py`. For Ollama, put `FROM ./my-model.gguf` in `Modelfile` next to the converted file of that name, then run `ollama create my-model -f Modelfile`. Supply the same triage instruction when comparing answers.

## Read the code

The code is kept short:

| File | What |
|---|---|
| [`loop.py`](../src/ftcourse/loop.py) | The whole training loop |
| [`methods.py`](../src/ftcourse/methods.py) | Full fine-tuning, LoRA and QLoRA, one function each |
| [`rl.py`](../src/ftcourse/rl.py) | Reinforcement learning: try, score, compare, adjust |
| [`data.py`](../src/ftcourse/data.py) | How the shipping datasets are generated |
| [`score.py`](../src/ftcourse/score.py) | How the leaderboard scores work |

Real projects use [Hugging Face TRL](https://huggingface.co/docs/trl), [Unsloth](https://github.com/unslothai/unsloth), [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) or [mlx-lm](https://github.com/ml-explore/mlx-lm). These are the common training tools. They all run the same loop, with more features.
