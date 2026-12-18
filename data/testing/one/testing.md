# Testing & Evaluation

This guide covers testing and evaluating Laya checkpoints against [`data/testing/one/testing.jsonl`](./testing.jsonl) and [`data/training/one/training.jsonl`](../../training/one/training.jsonl).

## 1. Zero-Shot Baseline Test

Before fine-tuning, you can run `convaiinnovations/laya-typed-decisions` directly on test cases and save the outputs to `data/results/one/results.json`:

```python
import json
import laya

agent = laya.load("convaiinnovations/laya-typed-decisions")

with open("data/testing/one/testing.jsonl", "r", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f if line.strip()]

questions = rows[0]["questions"]
results = []

for row in rows:
    pred = agent.predict(row["state"], questions)
    results.append({
        "state": row["state"],
        "expected": row.get("expected"),
        "answers": pred["answers"],
    })

with open("data/results/one/results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2)
```

Run it from the project root:

```bash
uv run --env-file .env python your_test_script.py
```

## 2. Testing a Fine-Tuned Checkpoint

After running `laya-train` (see [experiment_one.md](../../../experiments/one/experiment_one.md)), load your saved checkpoint instead of the base model:

```python
agent = laya.load("artifacts/exp1_encoder_ckpt")
```

For each row, compare `answers` against `expected`:
- `choice`: `answers["department"]["choice"] == expected["department"]`
- `score`: `answers["urgency"]["score"] == expected["urgency"]`
- `noul`: `(answers["churn_risk"]["noul"] >= 0.5) == expected["churn_risk"]`

## 3. Systematic Evaluation (`laya-evals`)

To track accuracy, Expected Calibration Error (ECE), and Brier score across held-out `{state, questions, expected}` JSONL files, use `laya-evals` as noted in [experiment_one.md](../../../experiments/one/experiment_one.md).
