# Training Data

```json
{
  "state": "We were billed twice for our March invoice #4821. Refund the duplicate charge today or we will cancel our subscription.",
  "questions": {
    "department": {
      "type": "choice",
      "instructions": "Which department should handle this message?",
      "criteria": {
        "billing": "invoices, payments, refunds, subscription charges",
        "technical": "bugs, outages, API errors, login or performance issues",
        "sales": "pricing, demos, quotes, enterprise plans, trials",
        "account": "profile changes, permissions, cancellations, account access"
      }
    },
    "urgency": {
      "type": "score",
      "instructions": "How soon does this message need a reply?",
      "criteria": [
        "can wait",
        "this week",
        "today"
      ]
    },
    "churn_risk": {
      "type": "noul",
      "instructions": "Does the user threaten to cancel, switch providers, or demand a refund?"
    }
  },
  "expected": {
    "department": "billing",
    "urgency": 2,
    "churn_risk": true
  }
}
```

## Schema & Question Types

The JSON above is a single training point containing a `state`, `questions`, and `expected` answers. This lets us define multiple questions per state, break down the decision, and specify the result type for each question. Every question is scored independently against the state.

- **`choice`**: Categorical values — when you want the model to pick one option from a list.
- **`score`**: Ranked values — when you want the model to rate or rank options along an ordered scale.
- **`noul` (boolean)**: True or false values — when you want the model to answer yes or no to a question.

### Example Outputs (`agent.predict(state, questions)["answers"]`)

For the example `state` and `questions` above, illustrative outputs for each primitive look like:

- **`choice` (`department`)**:
  ```json
  {
    "choice": "billing",
    "probabilities": {
      "billing": 0.94,
      "technical": 0.02,
      "sales": 0.01,
      "account": 0.03
    },
    "answer_confidence": 0.94
  }
  ```
- **`score` (`urgency`)**:
  ```json
  {
    "score": 2,
    "probabilities": [0.02, 0.09, 0.89],
    "answer_confidence": 0.89
  }
  ```
- **`noul` (`churn_risk`)**:
  ```json
  {
    "noul": 0.91,
    "probabilities": {
      "true": 0.91,
      "false": 0.09
    },
    "answer_confidence": 0.91
  }
  ```

With `laya.Agent(vegaml=True)`, each answer also includes `prediction_set`, `abstain`, `unbound`, `route` (`"auto"` or `"review"`), and `route_reason`.

## Engines Overview

Laya exposes two engines under `laya.Agent(...)`, plus `laya.Router` to dispatch between them:

- **Classic Encoders (`laya.Agent()`)**:
  - **Good for**: Ultra-low-latency short English or multilingual text classification (~33 ms on T4; ~30–150 ms without the 0.8B reader).
  - **Backbone & Adaptation**: ModernBERT checkpoints (`english`, `multilingual`, `typed-decisions`, ~150M–421M parameters), adapted via gradient fine-tuning (`laya-train` with `soft-ce` or `rlcd`).
  - **Recommended checkpoint for this project**: `typed-decisions` (`convaiinnovations/laya-typed-decisions`), fine-tuned with RLCD for structured business/support-routing decisions (`choice` + `score` + `noul`) with a `1,024`-token context (`head_max_len = 256`).
- **Vega Engine (`laya.Agent(vegaml=True)`)**:
  - **Good for**: Long documents (up to `73,728` tokens in one pass), multimodal inputs (text, image, audio, video), conformal routing (`route`: `"auto"` vs `"review"`), and rapid label fitting.
  - **Backbone & Adaptation**: Frozen universal reader (`0.8B` default, or `"4b"`, `"gemma-1b"`) with per-question decision heads fitted in seconds via `agent.fit(rows)` (no gradient updates to the reader). Adds `prediction_set`, `abstain`, `unbound`, `route`, and `route_reason`.
- **`laya.Router` (Automatic Dispatch)**:
  - Routes short English text without a fitted head to the fast Classic Encoder, and routes non-English text, long documents, media, or fitted heads to Vega.

## Limitations

Laya has **no hard-coded limit** on the number of questions per `state`. The practical limit depends on the engine's token budget and your training setup:

| Engine / Checkpoint | Total Context (`max_len`) | Question / Options Budget (`head_max_len`) | State Budget | Practical Questions per State |
|---|---|---|---|---|
| **Classic (`english`)** | `512` tokens | `192` tokens | ~`320` tokens | ~3–8 concise questions |
| **Classic (`multilingual` / `typed-decisions`)** | `1,024` tokens (up to `8,192`; most reliable up to ~`4,000`) | `256` tokens | ~`768` tokens | ~3–8+ concise questions |
| **Vega Engine (`vegaml=True`)** | Up to `73,728` tokens | Separate lightweight head per question | Shared `max_len` | Many (bounded by memory, latency, and `VegaAgent.min_rows(questions)`) |

### Notes & Validation

- **Option truncation**: On Classic Encoders, if questions or `criteria` descriptions exceed `head_max_len`, `laya-train --dry-run` flags and skips them under `options_beyond_max_len` or `options_collapsed`.
- **Training data multiplier**: In `laya-train`, each `(state, question)` pair becomes one training item (for example, 40 rows x 3 questions = 120 training items).
- **Calibration split & optimizer budget**:
  - **What calibration is**: Aligning predicted probabilities with true accuracy (e.g., `answer_confidence = 0.80` should be right ~80% of the time). Because models become overconfident on data they trained on, `laya-train` holds out `10%` of valid items (`calib_frac = 0.1`, up to `calib_max = 400`) as an unseen calibration slice, leaving `108` of `120` items for training.
  - **Temperature scaling ($T$)**: Divides raw logits by a learned factor $T$ before `softmax` (`logits / T`) on the calibration slice so probabilities aren't overconfident (without changing the winning answer). `T = 1.0` means unadjusted probabilities.
  - **Abstention thresholds**: A minimum `answer_confidence` cutoff fitted on the calibration slice (`--target-error 0.10`, `--min-abstain-n 10`) below which the model abstains for human review instead of auto-answering.
  - **Effective batch & updates**: Each optimizer update processes `micro_batch x grad_accum` items (default `8 x 8 = 64`), which on `108` items yields only `2` updates/epoch (`8` updates over `4` epochs). For small datasets, lower `--micro-batch` and `--grad-accum` (e.g., `4 x 4 = 16`) and raise `--epochs` (e.g., `12`).
  - **Training on all 120 items**: There is no CLI flag to disable the `10%` calibration split; to train on all `120` items, call `laya.train.finetune(...)` in Python with `TrainConfig(calib_frac=0.0)` (temperature stays at `1.0` and abstention thresholds won't be fitted).
- **Dry-run check**: Validate that your question schema fits without truncation before training:

```bash
uv run --env-file .env laya-train --data data/training/one/training.jsonl --base convaiinnovations/laya-typed-decisions --dry-run 2>&1 | tee data/results/dry_run.txt
```