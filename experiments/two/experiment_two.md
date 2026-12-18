# Laya Experiment 2: Fast Head Fitting + Calibration (`vegaml=True`)

For Experiment 2, use `laya.Agent(vegaml=True)` when you want to fit per-question heads over the frozen `0.8B` reader in seconds and get conformal routing (`route`: `"auto"` vs `"review"`).

## Setup and Run (`exp2_vega_fit.py`)

Create `exp2_vega_fit.py` in the project root (`laya_exp`) and run against [`data/training/one/training.jsonl`](../../data/training/one/training.jsonl):

```python
import json
from collections import Counter
import laya

DATA_PATH = "data/training/one/training.jsonl"
CAL_DIR = "artifacts/exp2_vega_fit"

with open(DATA_PATH, "r", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]

# Hold out 8 rows (2 per department) for clean before/after evaluation
by_dept = {}
for r in rows:
    by_dept.setdefault(r["expected"]["department"], []).append(r)

eval_rows = [r for grp in by_dept.values() for r in grp[-2:]]
train_rows = [r for grp in by_dept.values() for r in grp[:-2]]

questions = rows[0]["questions"]
print(f"Total: {len(rows)} | Train/Fit: {len(train_rows)} | Eval: {len(eval_rows)}")
print("Minimum rows required by VegaAgent.fit():", laya.VegaAgent.min_rows(questions))

agent = laya.Agent(vegaml=True)

def evaluate(label, dataset):
    dept_ok, urg_ok, churn_ok = 0, 0, 0
    routes = Counter()
    for r in dataset:
        out = agent.predict(r["state"], questions)["answers"]
        dept_ok += int(out["department"]["choice"] == r["expected"]["department"])
        urg_ok += int(out["urgency"]["score"] == r["expected"]["urgency"])
        churn_pred = out["churn_risk"]["noul"] >= 0.5
        churn_ok += int(churn_pred == r["expected"]["churn_risk"])
        routes[out["department"]["route"]] += 1
    n = len(dataset)
    print(f"\n[{label}] n={n}")
    print(f"  department acc: {dept_ok / n:.3f}")
    print(f"  urgency acc:    {urg_ok / n:.3f}")
    print(f"  churn_risk acc: {churn_ok / n:.3f}")
    print(f"  department routes: {dict(routes)}")

# 1. Zero-shot baseline
evaluate("Before (zero-shot)", eval_rows)

# 2. Fit per-question heads + calibration (temperature, conformal q-hat, review band)
report = agent.fit(train_rows, questions=questions)
print("\nFit report:")
print("  n_fit:", report["n_fit"], "n_calibrate:", report["n_calibrate"])
print("  serving heads:", report["serving"])
print("  calibration band:", report["calibration"]["band"])

# 3. Evaluate after fitting
evaluate("After (fitted + calibrated)", eval_rows)

# 4. Save and reload verification
agent.save_calibration(CAL_DIR)
print(f"\nSaved calibration and heads to {CAL_DIR}")
```

Run Experiment 2:

```bash
uv run --env-file .env python exp2_vega_fit.py
```

## What to Observe

- `VegaAgent.min_rows(questions)` for a 4-option `choice` question is `30` (5 per option = 20 for heads, plus 25% held out for calibration with a floor of 10). With 32 `train_rows` (22 fit + 10 calibrate), `fit()` runs cleanly.
- `report["serving"]` tells you which questions earned a fitted head (a head is only served if it beats chance under cross-validation **and** beats the zero-shot engine on the same rows).
- Because the calibration slice here is small (10 rows), `report["calibration"]["band"]` may be `None`, falling back to the conformal prediction set for `route`. Once you scale to ~200+ rows, the Wilson-bounded precision band activates.
