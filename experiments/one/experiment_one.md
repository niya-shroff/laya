# Laya Base Experiment 1: Step-by-Step Setup and Coding Guide

This guide walks through setting up **Laya** in this workspace (`laya_exp`), understanding how its two engines work, and running **Base Experiment 1** using the generated dataset [`data/training/one/training.jsonl`](../../data/training/one/training.jsonl).

All Python environment and package commands below use `uv`.

---

## 1. How Laya Works (Conceptual Breakdown)

Laya is a **non-autoregressive System 1 decision engine**. In plain terms:

- **Non-autoregressive (single forward pass)**: Normal LLMs generate text one token at a time (`{`, `"department"`, `:`, `"billing"`, ...), and your code has to parse that text into JSON. Laya does not generate text at all—it reads your `state` and `questions` **once** and scores all predefined options in parallel, which is much faster and cannot produce invalid JSON or unlisted categories.
- **System 1 decision engine**: Like "System 1" fast, automatic judgment in psychology (as opposed to slow, step-by-step "System 2" reasoning), Laya is built for fast, structured classification, scoring, and yes/no decisions rather than writing prose.
- **Calibrated probabilities**: Instead of returning only a text label, it outputs reliable probabilities (e.g., `billing: 0.81`) so you know how confident the model is and when to route edge cases to human review.

### A. The Three Decision Primitives
Every call to `agent.predict(state, questions)` answers one or more typed questions in a single pass:
1. **`choice`**: Closed-set classification over labeled options with criteria descriptions. Returns `choice`, `probabilities`, and `answer_confidence`.
2. **`score`**: Ordinal rating over an ordered list of levels (e.g., `["can wait", "this week", "today"]`). Returns `score` (expected level / argmax), `probabilities`, and `answer_confidence`.
3. **`noul`**: Binary yes/no probability. Returns `noul` (`P(true)`), `probabilities`, and `answer_confidence`.

### B. Two Engines Under One API
Laya ships with two backends behind `laya.Agent(...)`:

| Feature | Classic Encoders: `laya.Agent()` | Vega Engine: `laya.Agent(vegaml=True)` |
|---|---|---|
| Backbone | ModernBERT (`english`, `multilingual`, `typed-decisions`, ~150M-421M) | Frozen universal reader (0.8B default, or `"4b"`, `"gemma-1b"`) + small physics decision head |
| Context Window | 512 / 1,024 tokens (`laya-multilingual` supports `max_len=8192`) | Up to 73,728 tokens in one pass |
| Adaptation / Training | Gradient fine-tuning via `laya-train` / `laya.train.finetune` (RLCD or `soft-ce`) | `agent.fit(rows)` fits a convex logistic head per question over frozen features in seconds |
| Outputs | `choice`/`score`/`noul`, `probabilities`, `answer_confidence` | Adds `prediction_set` (conformal set), `abstain`, `unbound`, `route` (`"auto"` or `"review"`), `route_reason` |
| Best For | Ultra-low-latency short English/multilingual classification (~33 ms on T4) | Multimodal (text, image, audio, video), long docs, conformal routing, rapid label fitting |

`laya.Router` automatically dispatches between both: short English text without a fitted head goes to the fast encoder, while non-English text, long documents, media, or fitted heads route to Vega.

### C. Why Calibration and `route` Matter
- Raw neural classifiers are often overconfident. Laya fits **temperature scaling** on held-out calibration data so probabilities reflect true accuracy (lower Expected Calibration Error, ECE).
- With `vegaml=True`, gate production actions on **`route` (`"auto"` vs `"review"`)** rather than a manually guessed confidence threshold. `route` combines the conformal prediction set (at `alpha=0.10`), abstention, and a fitted precision band (`target_precision=0.95`).

---

## 2. Environment Setup with `uv`

Run these commands from the project root (`laya_exp`):

```bash
# 1. Initialize a uv project (skip if pyproject.toml already exists)
uv init --python 3.11

# 2. Install Laya (includes torch, transformers, safetensors, huggingface_hub, vegaml)
uv add laya

# Optional extras if needed later:
# uv add "laya[vision]"   # images and video (Pillow + torchvision)
# uv add "laya[audio]"    # audio files (soundfile)
# uv add "laya[serve]"    # FastAPI HTTP server (laya-serve)
```

Verify the installation and device detection (CUDA, Apple Silicon MPS, or CPU):

```bash
uv run python -c "import torch, laya; print('laya:', laya.__version__, 'mps:', torch.backends.mps.is_available(), 'cuda:', torch.cuda.is_available())"
```

Note on macOS / Apple Silicon:
- First MPS inference compiles Metal kernels (~10-15 s one-time warmup).
- Do not install TensorFlow alongside PyTorch in the same environment (`USE_TF=0` if TF is present elsewhere).

---

## 3. Inspect the Test Dataset (`data/training/one/training.jsonl`)

`data/training/one/training.jsonl` contains **40 labeled support-triage cases** (10 per `department`: `billing`, `technical`, `sales`, `account`), each asking all three primitives:
- `department` (`choice`: 4 options)
- `urgency` (`score`: 3 levels -> `0`, `1`, `2`)
- `churn_risk` (`noul`: `true` / `false`)

Each line follows Laya's unified `{state, questions, expected}` schema, which works identically for both `laya-train` and `VegaAgent.fit()`.

Before running any training, validate the JSONL with Laya's built-in dry run:

```bash
uv run --env-file .env laya-train --data data/training/one/training.jsonl --base convaiinnovations/laya-typed-decisions --dry-run 2>&1 | tee data/results/dry_run.txt
```

This checks tokenization against `typed-decisions` (`convaiinnovations/laya-typed-decisions`) without downloading weights or training, and prints:
- Number of rows read and training items produced (40 rows x 3 questions = 120 items)
- Any skipped questions (`empty_text`, `empty_label`, `options_collapsed`, `options_beyond_max_len`)
- The optimizer update budget

---

## 4. Base Experiment 1: Gradient Fine-Tuning (`typed-decisions` + `laya-train`)

For Base Experiment 1, we use the Classic Encoder checkpoint **`convaiinnovations/laya-typed-decisions`** and fine-tune it with `laya-train` so inference runs in ~30-150 ms without loading the 0.8B Vega reader.

*(VegaML head fitting with `vegaml=True` is covered in [experiment_two.md](../two/experiment_two.md).)*

### Important Note on Dataset Size, Calibration Split, and Optimizer Updates
With 40 rows (120 question items), `laya-train` automatically holds out `10%` (`12` items, via `calib_frac = 0.1`, `calib_max = 400`) for temperature scaling and abstention thresholds, leaving `108` items for training.

With default batch settings (`--micro-batch 8 --grad-accum 8`, effective batch `64`), `108` items only perform **2 optimizer updates per epoch** (`8` total updates over the default `4` epochs). For a small base experiment, lower `--micro-batch` and `--grad-accum` (e.g., `4 x 4 = 16`) and raise `--epochs` (e.g., `12`) so the model gets enough gradient steps (~`84` updates).

If you want to train on all `120` items without holding out a calibration slice (no CLI flag exists for this), use the Python API with `TrainConfig(calib_frac=0.0)`:

```python
from laya.train import TrainConfig, finetune

cfg = TrainConfig(
    calib_frac=0.0,
    loss="soft-ce",
    epochs=12,
    micro_batch=4,
    grad_accum=4,
)
finetune(
    data="data/training/one/training.jsonl",
    output_dir="artifacts/exp1_encoder_ckpt",
    model_dir="convaiinnovations/laya-typed-decisions",
    config=cfg,
)
```

*(With `calib_frac=0.0`, temperature stays at `1.0` and abstention thresholds are not fitted.)*

#### What Calibration, Temperature Scaling, and Abstention Mean
- **Calibration**: Aligning predicted probabilities with real-world accuracy (if `answer_confidence = 0.80`, the model should be right ~80% of the time). Fine-tuned models are often overconfident on seen data, so Laya reserves `calib_frac` (`10%`) as an unseen calibration slice.
- **Temperature scaling ($T$)**: Divides raw logits by a learned factor $T$ before `softmax` (`logits / T`). $T > 1$ softens overconfident probabilities without changing which answer wins (`argmax`); $T = 1.0$ means no adjustment.
- **Abstention thresholds**: A minimum `answer_confidence` cutoff fitted on the calibration slice (using `--target-error`, default `0.10`, and `--min-abstain-n`, default `10`) below which the model abstains for human review instead of guessing.

First, split `data/training/one/training.jsonl` into `exp1_train.jsonl` (32 rows) and `exp1_eval.jsonl` (8 rows) so you have a true held-out evaluation:

```bash
uv run python -c '
import json
rows = [json.loads(l) for l in open("data/training/one/training.jsonl")]
by_dept = {}
for r in rows:
    by_dept.setdefault(r["expected"]["department"], []).append(r)
eval_rows = [r for g in by_dept.values() for r in g[-2:]]
train_rows = [r for g in by_dept.values() for r in g[:-2]]
with open("exp1_train.jsonl", "w") as f:
    for r in train_rows: f.write(json.dumps(r) + "\n")
with open("exp1_eval.jsonl", "w") as f:
    for r in eval_rows: f.write(json.dumps(r) + "\n")
print("Wrote", len(train_rows), "train and", len(eval_rows), "eval rows")
'
```

Run `laya-train` (using `soft-ce` or `rlcd`):

```bash
uv run --env-file .env laya-train \
  --data exp1_train.jsonl \
  --eval-data exp1_eval.jsonl \
  --base convaiinnovations/laya-typed-decisions \
  --loss soft-ce \
  --epochs 12 \
  --micro-batch 4 \
  --grad-accum 4 \
  --out artifacts/exp1_encoder_ckpt
```

### Run Inference with the Fine-Tuned Checkpoint

Create `exp1_encoder_infer.py`:

```python
import json
import laya

agent = laya.load("artifacts/exp1_encoder_ckpt")

with open("exp1_eval.jsonl", "r", encoding="utf-8") as f:
    eval_rows = [json.loads(line) for line in f]

questions = eval_rows[0]["questions"]

for i, row in enumerate(eval_rows[:3]):
    res = agent.predict(row["state"], questions)
    ans = res["answers"]
    print(f"Case {i + 1}: {row['state'][:70]}...")
    print("  expected:", row["expected"])
    print("  predicted:", {
        "department": (ans["department"]["choice"], round(ans["department"]["answer_confidence"], 3)),
        "urgency": (ans["urgency"]["score"], round(ans["urgency"]["answer_confidence"], 3)),
        "churn_risk": round(ans["churn_risk"]["noul"], 3),
    })
```

Run it:

```bash
uv run python exp1_encoder_infer.py
```

---

## 5. Diagnostics and Scaling Up After Base Experiment 1

Once Base Experiment 1 runs end-to-end:
1. **Check calibration warnings**: With fewer than 10 calibration items per question type, `laya-train` leaves temperature at `1.0`. Scale up to 200-1,000+ rows before gating on `answer_confidence` or `route`.
2. **Diagnose flat loss**: If a fine-tune stays at chance accuracy, run a positive control by prepending `label=<department>; ` to each `state` to verify the optimizer budget and learning rates can fit a trivial signal.
3. **Evaluate systematically**: Use `laya-evals` on held-out JSONL files (`{state, questions, expected}`) to track accuracy, ECE, and Brier score across iterations.
4. **Add soft teacher distributions (`gold`)**: When scaling beyond hard labels in `expected`, replace or augment `expected` with teacher probability distributions under `"gold": {"department": {"probabilities": {...}}}` for RLCD training.
