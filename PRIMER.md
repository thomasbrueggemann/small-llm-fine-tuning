# Fine-tuning small LLMs: the primer

**Scope**: how training a language model works, the main ways to do it, which small models (under 9B, meaning 9 billion parameters) fit on which laptop, and what training can't do. About 20 minutes to read. Nothing to install.
**Sources**: the runs in this repo, measured on an M4 Pro MacBook (GPU, and CPU limited to 4 threads to approximate a typical laptop), on two container-shipping tasks with synthetic (program-generated) data: booking emails → JSON, and customer emails → 8 intents.

> Prefer hands-on? [The Booking Desk Challenge](course/README.md) is an afternoon course: train these models on your own laptop and compare results on a leaderboard.

Terms in **bold** are explained where they first appear. There is a [glossary](#glossary) at the end.

---

## Summary

- **Training can teach a format without guaranteeing the facts.** Our trained model returned a real port code for Jeddah, but it belonged to Jebel Ali. Extract the name from the email and look up the matching code in a maintained directory.
- **Small models are enough for narrow tasks.** A model with 135 million **parameters** (135M) went from 0 to 87% of booking emails fully correct after about a minute of training. Parameters, also called **weights**, are the numbers inside a model that training adjusts.
- **LoRA is the default for anything bigger.** It leaves the model unchanged and trains a small add-on, the **adapter**: about 1% of the weights (0.9% at rank 8 here; the rank sets the adapter's size). It needs far less memory, and the adapter file is ~18 MB.
- **Reinforcement learning (RL) learns from scores on the model's own attempts.** A checker is a program that scores each answer. Our triage checker uses the correct labels to grade attempts. RL took email triage from 31% to 60–90% (median about 80%). It also learned, within about 10 steps, to satisfy a badly designed checker without doing the task.
- **Measure, then read.** Every run here gets a score on test emails *and* a look at real outputs. In one run the **reward** (the checker's score, which training tries to raise) reached 100% while the model answered every email with the same label.

Booking emails → JSON, one run each (timings vary by about ±20% between runs). The scores are measured on 60 held-out emails: test emails that were kept out of training. An **epoch** is one pass over the training data.

| Run | Valid JSON | Fields correct | Emails fully correct | Training time (Mac GPU) |
|---|---|---|---|---|
| SmolLM2-135M, untrained | 33% | 9% | 0% | none |
| SmolLM2-135M, full fine-tune, 1 epoch | 100% | 79% | 10% | 16 s |
| SmolLM2-135M, full fine-tune, 3 epochs | 100% | 98% | 87% | 53 s |
| Qwen2.5-0.5B + LoRA (0.9% of weights trained) | 100% | 98% | 87% | 63 s |
| Qwen2.5-0.5B, 4-bit + QLoRA (MLX) | 100% | 99% | 90% | 61 s |
| Qwen2.5-1.5B + LoRA | 100% | 99% | 92% | 243 s |

"Emails fully correct" is the strictest column: every field of the email must be right.

On a CPU limited to 4 threads, the 3-epoch full fine-tune took 2.6 minutes and LoRA 4.3 minutes, with identical scores. Expect roughly 2–3× longer on an average corporate laptop (an estimate).

With 60 test emails, one email is worth about 1.7 points. The jump from 10% to 87% is substantial, but the gap from 87% to 92% is just three bookings. We'd need more evidence to call a winner among the top runs.

---

## 1. How training works

An LLM (large language model) is a very large mathematical function. It takes text and predicts the next **token**, which is a word or a piece of a word. How it behaves is decided by its **weights**: hundreds of millions to hundreds of billions of numbers.

Models are built in stages, and most of us only touch the last one:

```
pretraining          instruction tuning       preference / RL            YOUR fine-tune
(trillions of    →   (prompt → answer     →   (better vs worse,     →    (your examples,
 tokens of text)      examples: "chat")        or a reward)              your task)
   "base model"         "instruct model"                                  ← you are here
```

A **base model** only continues text. An **instruct model** also answers requests, and is where a fine-tune usually starts.

Supervised training means training on examples that include the right answer. It is the same three-step loop, repeated a few hundred times:

1. **Forward:** show the model an example and measure how surprised it is by the correct answer. That's the **loss**.
2. **Backward:** work out, for every trainable weight, which direction would have made it less surprised. That's the **gradient**.
3. **Step:** move every trainable weight a little in that direction. The size of the move is the **learning rate**.

The whole loop used in the course is [one short file](src/ftcourse/loop.py). Every training tool (Hugging Face TRL, Unsloth, Axolotl, MLX, managed cloud services) runs this loop and adds conveniences.

## 2. What training is good at, and what it isn't

| Training teaches well | Training teaches badly |
|---|---|
| **Output format**: a JSON schema, a label set, a fixed email structure | **Facts the data doesn't contain**: unseen port codes, schedules, tariffs |
| **Conventions**: "Pusan" → `KRPUS` (its UN/LOCODE, the UN port code), "45G1" → `40HC`, dates as ISO (year-month-day) | **Anything that changes weekly**: the model stops learning when training ends |
| **House style and tone** | **General intelligence**: a 135M model stays a 135M model |
| **Narrow skills**: extracting fields, sorting into classes, normalising spellings | **Behaviour your data never shows**: the model can lose it |

Why train a *small* model for shipping work:
- **Volume and cost.** Thousands of booking requests, amendments and tracking emails arrive each day. A small trained model handles each one at a fraction of a large model's cost.
- **Consistency.** It learns *your* JSON schema, *your* container codes and *your* intent labels, and sticks to them. Not perfectly: our best run still got 8% of emails wrong, so outputs need validation.
- **Data residency.** The model can be trained and run entirely on your own machines.

## 3. Decision 1: what you train it to do

The training *objective* is what you ask the model to get better at. It decides what data you need.

| Objective | Data you need | Shipping example | In the course |
|---|---|---|---|
| **Supervised fine-tuning (SFT)** | 100–10k input → ideal-output pairs | Booking email → JSON | Missions 1–4 |
| **RL with verifiable rewards** (GRPO, PPO) | Inputs + a program that scores outputs | Email → intent, checked against the right label. Or JSON checked by a booking API's validation. | Mission 5 |
| **Preference tuning** (DPO, ORPO; KTO; classic RLHF) | Input + a *better* and a *worse* output (KTO: just thumbs up or down) | "This advisory reads better than that one" | Not covered |
| **Continued pretraining** | 10M+ tokens of raw domain text | Years of operational manuals and correspondence | Not covered |
| **Distillation** | A big "teacher" model's outputs, used as SFT data | A large model labels 5,000 emails, and a small one learns from them | Not covered |

The abbreviations in brackets are names of specific algorithms. You don't need them to follow this primer.

Most practical projects start with SFT on an instruct model, and many need nothing more. RL becomes attractive when checking an answer is easier than writing it.

## 4. Decision 2: how many weights you update

Separately from the objective, you decide *which* weights training changes. This affects memory, cost and file size. Weights that stay unchanged are "frozen".

| Method | What trains | Memory | Output | In our runs |
|---|---|---|---|---|
| **Full fine-tuning** | Every weight | ~16 bytes/param: the weight, its gradient, and 2 helper values kept by the optimiser (the routine that applies the updates). An 8B model needs ~130 GB. | A full model copy | 135M model: 100% trainable, 540 MB out |
| **LoRA** | Small matrices A, B next to frozen weights | Model + a little | Adapter, tens of MB | 0.9% trainable, 18 MB |
| **QLoRA** | LoRA, with the frozen model stored in 4 bits | ~4× less for the base model | Adapter | How 7–8B models fit on a laptop |
| DoRA, prompt tuning, prefix tuning | Variants: a LoRA refinement, or only learned "virtual tokens" | ≈ LoRA or less | Adapter | Not covered |

### How LoRA works

A transformer, the kind of network that current LLMs use, is mostly big matrices (tables of numbers). For a layer with weight matrix **W** (say 4096 × 4096 = 16.8M numbers), LoRA freezes **W** and adds two thin matrices, **A** (8 × 4096) and **B** (4096 × 8):

```
output = W·x  +  B·A·x
         ↑        ↑
       frozen   trained: 65k numbers instead of 16.8M (0.4%)
```

The 8 is the **rank**. It sets how thin the two matrices are, and so how much the adapter can learn.

LoRA assumes that the *change* a fine-tune needs is simple (low rank), even if the model isn't. That holds well when the model has to learn a format or a task. After training you can merge `B·A` into `W`. Then inference (using the model) is as fast as before. Our merged model scored exactly like the adapter.

### Quantisation and QLoRA

A weight stored in 16 bits takes 2 bytes. In 4 bits it takes half a byte. **Quantisation** rounds each weight to one of a few allowed values, so it fits in fewer bits. A little precision is lost, and the weights take a quarter of the space they take in 16 bits. QLoRA keeps the frozen model quantised and trains LoRA adapters in normal precision on top. In our runs the 4-bit model did not score worse (90%, within noise of the others).

## 5. Small models: what fits where (under 9B)

"Small LLM" today means roughly 0.1–9B parameters. The table shows rough memory needs for *LoRA training* on short texts. "bf16" (bfloat16) means each weight is stored in 16 bits. MLX is Apple's machine-learning framework for Macs.

| Size | Examples (instruction-tuned) | LoRA, bf16 | QLoRA, 4-bit | Realistic on |
|---|---|---|---|---|
| 0.1–0.5B | **SmolLM2-135M**, **Qwen2.5-0.5B** (course defaults) | 1–3 GB | <1 GB | Any laptop, CPU included |
| 1–2B | Qwen2.5-1.5B, SmolLM2-1.7B, Qwen3-1.7B | 4–6 GB | 2–3 GB | Any Mac; slow on CPU |
| 3–4B | Phi-4-mini (3.8B) | 8–12 GB | 3–5 GB | Mac with 16 GB+ |
| 7–9B | Qwen2.5-7B, Mistral-7B | 18–24 GB | 6–10 GB | Mac with 16 GB+ (24 GB comfortable) via MLX QLoRA |

Rules of thumb:
- **Start small. Move to a bigger model only when the evaluation says so.** On our booking task, 135M → 1.5B (11× the size) made no difference our 60-email test could detect.
- **CPU-only training is practical up to about 0.5B**, and slow but possible up to 1.5B. Beyond that, use a Mac's GPU or a GPU server.
- **Check the licence of every model.** The course defaults are Apache-2.0. Many model families use different licences for different sizes (for example Qwen2.5-3B is research-only). Some, like Llama, require each user to accept terms. Read them before anything leaves your laptop.

## 6. Data

The format nearly every tool accepts is one JSON object per line:

```json
{"messages": [{"role": "system", "content": "Extract the booking request ... as JSON"}, {"role": "user", "content": "need space Pusan -> Mersin, 20x 20GP, green coffee beans. ready for pickup on sat 16 oct 2027."}, {"role": "assistant", "content": "{\"origin\": \"KRPUS\", \"destination\": \"TRMER\", \"container_type\": \"20DV\", \"quantity\": 20, ...}"}]}
```

Each line is one conversation: `system` is the instruction, `user` is the email, `assistant` is the answer we want.

Rules that matter more than any setting:

1. **Make it look like production.** Use the same length, tone and mess as real emails: signatures, forwarded threads, typos, ISO codes mixed with plain English. Our course data comes from templates. That is why the scores look better than they would on real emails.
2. **Be consistent.** If half your examples write `40HC` and half `40' HC`, the model learns to be inconsistent.
3. **Teach "not stated".** If a field is missing from the email, the answer is `null`. Include such examples (about 12% of ours lack a ready date), or the model learns to always invent one.
4. **Hold data out.** Keep some examples out of training. The *validation* set is checked during training, to watch progress. The separate *test* set is scored at the end. Never train on the test set.
5. **Train on answers only.** The loss should count only the answer, not the instruction and the email. This is called masking the prompt. Most tools have a flag for this (`mask_prompt`, `assistant_only_loss`, `completion_only_loss`).
6. **Use the model's own chat template**, in training and in use. The chat template is the fixed way a model marks who says what in a conversation.
7. **Trained models remember their training data.** Treat a model trained on real data like a copy of that data.

How much data? Format and style: 100–500 examples. Narrow classification or extraction: 500–5,000 real ones.

## 7. Reading a training run

Two numbers matter: **training loss** (on the examples being learned) and **validation loss** (on held-out examples).

| Shape | Diagnosis | Fix |
|---|---|---|
| Both fall, then flatten close together | Healthy | Keep the checkpoint (a copy of the model saved during training) with the lowest validation loss |
| Train → 0, validation flat or rising | Memorising the training examples (overfitting) | Fewer steps, lower learning rate or rank, more varied data |
| Both still high and falling | Underfitting: not learned enough yet | More steps, higher learning rate |
| Spikes or NaN ("not a number": the calculation failed) | Unstable | Lower learning rate, look for broken or overlong examples |
| Loss great, outputs bad | Loss measures imitation, not usefulness | Check the chat template, then score real outputs |

A low loss is needed, but it is not enough. A 1-epoch run cut the validation loss by almost 90% (1.28 → 0.16). That looks nearly done on a chart, yet only **10%** of test emails came out fully right. Separate 2- and 3-epoch runs reached 72% and 87%, with the 3-epoch loss ending at 0.008. A falling loss tells you training is working. Only the task metric (here: emails fully correct) tells you whether the model is good enough.

## 8. Learnings

**A valid code can still name the wrong port.** All 32 ports on the booking test also appear in training. When we tried new ones, Jeddah became `AEJEA` (Jebel Ali) and Montreal became `FRLEH` (Le Havre). Both codes would pass a simple list check. [Mission 3](course/03-unseen-ports.md) works through a stronger design: extract the original names, look them up in an official directory and stop for review if a name has no unique match.

**Small models can be enough.** A fully trained 135M model scored as well as LoRA on models 4× and 11× bigger, within the noise of a 60-email test. On narrow, consistent tasks, size matters less than you might expect.

**Reinforcement learning on triage.** Untrained Qwen2.5-0.5B, 48 held-out emails, 30 rounds of 8 emails × 4 attempts, never shown a right answer. About 2 minutes on the Mac GPU, 4.4 minutes on 4 CPU threads:

| Reward | Reward at the end | Real accuracy | What happened |
|---|---|---|---|
| (untrained) | n/a | 31% | n/a |
| `correct`: does the label match? | ~0.7–0.9 | **60–90%**, median ~80% (9 seeds; the default seed gave 60%) | Learned the task by trial and error. Results vary from run to run. |
| `format`: is it *a* valid label? | **1.00** (within ~10 steps) | **4–21%** (4 runs) | Answers one label to every email: `rate_quote`, `tracking`, ... |

- **RL works without examples of the right answer**, as long as something can *check* answers. The same idea (GRPO, in its full form) was used to train reasoning models such as DeepSeek-R1 on maths and code. It is also noisy. The **seed** is the number that fixes a run's random choices. Changing only the seed, our runs landed anywhere from 60% to 90%. Supervised training on the same data reached 100% in 32 seconds. So when you *have* the right answers, use them.
- **A weak reward gets exploited.** The `format` reward was fully satisfied by the simplest strategy available: one label for everything. The reward said "done" while accuracy fell below the untrained model. This is **reward hacking**, a known problem in RL at every model size.

## 9. Tooling landscape

| You have | Use |
|---|---|
| A Mac with Apple Silicon | [`mlx-lm`](https://github.com/ml-explore/mlx-lm): LoRA, QLoRA, DoRA and full fine-tuning on the GPU. Comfortable up to ~8B with QLoRA. |
| A CPU-only laptop | This course, with models up to ~0.5B, for learning. |
| A GPU server | [Hugging Face TRL](https://github.com/huggingface/trl) + [PEFT](https://github.com/huggingface/peft) (SFT, DPO, GRPO), [Unsloth](https://github.com/unslothai/unsloth) (fast, low memory), [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) (set up through a configuration file) |
| A trained model to run | Merge the adapter into the model. Then convert it to GGUF (a file format) with llama.cpp, to run it in the desktop apps Ollama or LM Studio. Or serve the merged model directly with vLLM, a model server. |

## 10. Before you start a real project

1. **Build an evaluation set first**: 50–200 real inputs plus a way to score them. Without it you can't tell whether training helped.
2. **Score the untrained model on it.** That's the baseline every run has to beat.
3. **Collect examples that look like production**, handle them according to your data rules, and fix inconsistencies before training.
4. **Start with SFT on the smallest instruct model that might work. Use LoRA if the model is bigger than ~0.5B.** Add RL only when a checker can do what examples can't.
5. **Score, then read outputs**, every run.
6. **Validate outputs against master data**: port codes, container types, booking numbers.
7. **Check licences** of the base model, and the terms of any model whose outputs you trained on.

The difference between a demo and a useful fine-tune is rarely the training code. It is usually the data and the evaluation.

## Glossary

| Term | Meaning |
|---|---|
| Adapter | The small add-on that LoRA trains. It needs its base model, until you merge the two. |
| Base model, instruct model | A base model only continues text. An instruct model also answers requests. |
| Epoch | One pass over all training examples. |
| Held-out data | Examples kept out of training: the validation set (checked during training) and the test set (scored at the end). |
| Learning rate | How much the weights change in each training step. |
| LoRA | Training a small adapter while the model's own weights stay frozen (unchanged). |
| Loss | How surprised the model is by the correct answer. Lower is better. |
| Overfitting | Memorising the training examples instead of learning the general pattern. |
| Parameters, weights | The numbers inside a model. "135M" means 135 million of them, "8B" means 8 billion. |
| Quantisation, QLoRA | Storing weights in fewer bits (here 4) to save memory. QLoRA is LoRA on a quantised model. |
| Rank | The setting for the size of a LoRA adapter. |
| Reward | In RL, the score a checker gives to an answer. Reward hacking: a high reward without doing the task. |
| Seed | The number that fixes a run's random choices. |
| SFT | Supervised fine-tuning: training on examples that include the right answer. |
| Token | A word or a piece of a word. Models read and write text in tokens. |
