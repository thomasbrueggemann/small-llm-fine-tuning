# 0 · Setup (do this before the session)

About 15–20 minutes. Most of that is downloading (~2.5 GB in total).

We'll ask the same model to handle the same bookings before and after training. If we also change the instructions or give it easier emails, we won't know what made it better. Here's what we'll keep separate:

| Where | What it holds | Why it matters |
|---|---|---|
| `data/booking/train.jsonl` | 160 emails with answers | Training can change the model using these answers. |
| `data/booking/valid.jsonl` | 16 more examples | We check progress on unfamiliar emails without updating the model from them. |
| `data/booking/test.jsonl` | 60 more examples | The model gets the email and instructions. Only the scorer gets the answer key. |
| `outputs/` | Your saved runs | You can compare a trained copy with the original without undoing any training. |

The emails are synthetic. A program picks names, routes and wording from lists, using the same sequence of random choices each time. That makes results comparable across laptops. It also means a new email can still contain very familiar ports. We'll test the difference in Mission 3.

You type all commands into a terminal: the Terminal app on a Mac, PowerShell on Windows.

**Works on:** Apple Silicon Macs (M1 or newer, macOS 14+), Windows 10/11 on x64 (Intel/AMD), Linux x64.
**Doesn't work on:** Intel Macs, older macOS, Windows on ARM. If that is your machine, pair up with a neighbour.
**You need:** 8 GB+ RAM (16 GB is comfortable) and about 6 GB of free disk space.

## 1. Install uv (a Python installer)

uv installs Python and everything else the course needs.

**Mac:** `brew install uv` if you have Homebrew, otherwise in Terminal:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows:** `winget install astral-sh.uv`, or in PowerShell:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Then **close and reopen your terminal**.

## 2. Get the code and install

On Windows, use a folder with a short path that OneDrive does **not** sync (for example `C:\ft`). The course downloads several gigabytes of model files.

```bash
git clone https://github.com/thomasbrueggemann/small-llm-fine-tuning.git
cd small-llm-fine-tuning
uv sync
```

No git? On [the repository page](https://github.com/thomasbrueggemann/small-llm-fine-tuning), click **Code → Download ZIP**, unpack it, open a terminal in that folder and run `uv sync`.

`uv sync` installs the project and its libraries in a separate Python environment. `uv run ft` uses that environment to run the course commands. Stay in this folder for the rest of the course.

## 3. Check, then pre-download and test

```bash
uv run ft check
uv run ft data
uv run ft eval base
uv run ft train full --epochs 0.25 --out outputs/warm-up
uv run ft eval Qwen/Qwen2.5-0.5B-Instruct --data data/triage
```

On a Mac, run one more. It downloads a compressed copy of the larger model. In Mission 4 we'll see how storing each weight in just 4 bits saves memory:

```bash
uv run hf download mlx-community/Qwen2.5-0.5B-Instruct-4bit
```

What each line does, and what you should see:

- `check` tests your machine. It should show no red "problem". "CPU only" is fine: training runs on the processor instead of a graphics chip (GPU), which is slower but works.
- `data` writes the practice emails to the `data/` folder.
- `eval base` downloads the small main model (~270 MB) and scores it before our training. The score is low. Scoring never updates the weights, so repeating this in Mission 1 won't give the model extra practice.
- The `train` line runs a short training of 10 steps, to prove that training works on your machine (`--epochs 0.25` is a quarter of one pass over the training emails). Note the "Done in …s" line: it shows how fast your laptop is.
- The last `eval` line downloads the 4× bigger model used in missions 4 and 5 (~1 GB) and scores it once. This way nobody has to download it on the session Wi-Fi.

**You are ready when** the warm-up prints `Test-set score:` and the final evaluation shows an `accuracy` row for 48 triage emails. The warm-up lives in `outputs/warm-up`. Mission 2 starts fresh from the original model, not from this copy.

## If something breaks

| Problem | Fix |
|---|---|
| `uv: command not found` | Open a new terminal window |
| Downloads fail, SSL or certificate errors | You're behind a corporate proxy. Set the environment variable `HTTPS_PROXY`. For TLS inspection, also set `UV_NATIVE_TLS=1` (for uv), and point `SSL_CERT_FILE`/`REQUESTS_CA_BUNDLE` to your company's root certificate. Ask your host. |
| Downloads from Hugging Face (the site that hosts the models) hang | Set the environment variable `HF_HUB_DISABLE_XET=1` and try again |
| Windows: first run very slow | The antivirus is scanning the new files. This only happens once. |
| Out of memory | Close the browser. Or add `--batch-size 1` to training commands, so the model trains on one email at a time. |

→ [Mission 1: The starting model](01-the-untrained-model.md)
