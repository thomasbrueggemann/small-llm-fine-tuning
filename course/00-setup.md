# 0 · Setup (do this before the session)

About 15–20 minutes. Most of that is downloading (~2.5 GB in total).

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

No git? On [the repository page](https://github.com/thomasbrueggemann/small-llm-fine-tuning), click **Code → Download ZIP**, unpack it, and open a terminal in that folder.

## 3. Check, then pre-download and test

```bash
uv run ft check
uv run ft data
uv run ft eval base
uv run ft train full --epochs 0.25 --out outputs/warm-up
uv run ft eval Qwen/Qwen2.5-0.5B-Instruct --data data/triage
```

On a Mac, run one more. It downloads a compressed (4-bit) copy of a model, for the QLoRA method in mission 4:

```bash
uv run hf download mlx-community/Qwen2.5-0.5B-Instruct-4bit
```

What each line does, and what you should see:

- `check` tests your machine. It should show no red "problem". "CPU only" is fine: training runs on the processor instead of a graphics chip (GPU), which is slower but works.
- `data` writes the practice emails to the `data/` folder.
- `eval base` downloads the small main model (~270 MB) and scores it once, before any training. The score is low. That is expected.
- The `train` line runs a short training of 10 steps, to prove that training works on your machine (`--epochs 0.25` is a quarter of one pass over the training emails). Note the "Done in …s" line: it shows how fast your laptop is.
- The last `eval` line downloads the 4× bigger model used in missions 4 and 5 (~1 GB) and scores it once. This way nobody has to download it on the session Wi-Fi.

**You are ready when** both the `train` line and the last `eval` line print a `Test-set score:` line. See you at the session.

## If something breaks

| Problem | Fix |
|---|---|
| `uv: command not found` | Open a new terminal window |
| Downloads fail, SSL or certificate errors | You're behind a corporate proxy. Set the environment variable `HTTPS_PROXY`. For TLS inspection, also set `UV_NATIVE_TLS=1` (for uv), and point `SSL_CERT_FILE`/`REQUESTS_CA_BUNDLE` to your company's root certificate. Ask your host. |
| Downloads from Hugging Face (the site that hosts the models) hang | Set the environment variable `HF_HUB_DISABLE_XET=1` and try again |
| Windows: first run very slow | The antivirus is scanning the new files. This only happens once. |
| Out of memory | Close the browser. Or add `--batch-size 1` to training commands, so the model trains on one email at a time. |
