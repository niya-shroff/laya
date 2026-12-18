# laya_exp

Experiments with **Laya** for structured, single-pass support-triage decisions (`choice`, `score`, and `noul`).

## Project Structure

- [data/training/one/training.md](data/training/one/training.md) — Schema, question types, token limits, and calibration/batching notes for [data/training/one/training.jsonl](data/training/one/training.jsonl).
- [experiments/one/experiment_one.md](experiments/one/experiment_one.md) — **Experiment 1**: Gradient fine-tuning with `convaiinnovations/laya-typed-decisions` (`laya-train`) and [experiments/one/one.py](experiments/one/one.py).
- [experiments/two/experiment_two.md](experiments/two/experiment_two.md) — **Experiment 2**: Fast head fitting and conformal routing with `laya.Agent(vegaml=True)`.
- [experiments/no_testing.py](experiments/no_testing.py) — Python API fine-tuning example with `TrainConfig(calib_frac=0.0)` (uses all items for training; temperature stays `1.0`, no abstention thresholds).
- [data/testing/one/testing.md](data/testing/one/testing.md) — Zero-shot and fine-tuned evaluation instructions (`data/testing/one/testing.jsonl`, `data/results/one/results.json`, `laya-evals`).
- [Makefile](Makefile) — Shortcut commands (`make dry-run`, `make one`).

## Quick Commands (`uv`)

```bash
# Install / sync dependencies into .venv
uv sync

# Run dataset & token-budget dry-run (loads HF_TOKEN from .env)
make dry-run

# Run Experiment 1 script (loads HF_TOKEN from .env)
make one
```

## Laya Quick Reference

```python
import laya

agent = laya.Agent(vegaml=True)   # the new engine with a 0.8B reader

# Switching the model underneath is one string. Every option keeps the same engine, questions and fields:
#   laya.Agent(vegaml="4b")                                # the Qwen3.5-4B reader from the same Hub repo
#   laya.Agent(vegaml="gemma-1b")                          # the gemma-3-1b-it reader, same repo
#   laya.Agent(vegaml="nandakishorm/vega-U")               # any Hub repo id holding a vega-U checkpoint
#   laya.Agent(vegaml="./my-reader/")                      # a local dir from VegaAgent.attach(...), your own LLM ported in
#   laya.Agent(vegaml=True, backbone="Qwen/Qwen3.5-0.8B")  # name the reader weights explicitly, e.g. a mirror
# Without vegaml=, one of laya's own encoders loads instead; laya.Agent() is the English one:
#   laya.Agent("convaiinnovations/laya")                   # English, 39.5 ms on a T4
#   laya.Agent("convaiinnovations/laya-multilingual")      # 100+ languages, up to 8,192 tokens with max_len=8192
#   laya.Agent("convaiinnovations/laya-typed-decisions")   # fine-tuned for the typed-decisions workflows

state = "Hi, we were billed twice for March. Please refund the duplicate today or we will cancel our plan."
questions = {
    "department": {"type": "choice", "instructions": "Which department should handle this?",
                   "criteria": {"billing": "invoices, payments, refunds",
                                "technical": "bugs, outages, system errors",
                                "other": "everything else"}},
    "urgency": {"type": "score", "instructions": "How urgent is this?",
                "criteria": ["not urgent", "soon", "blocking"]},
    "churn_risk": {"type": "noul", "instructions": "Does the user threaten to cancel or leave?"},
}

out = agent.predict(state, questions)
ans = out["answers"]["department"]
print(ans["choice"])             # billing
print(ans["probabilities"])      # {"billing": 0.91, "technical": 0.04, "other": 0.05}
print(ans["prediction_set"])     # ["billing"]: the options the answer could still be, at alpha 0.1
print(ans["abstain"])            # False: the engine is not refusing this one
print(ans["unbound"])            # False: the state looks like something it has seen (reported, never routes)
print(ans["route"])              # "auto"; "review" when the engine abstains or the set holds more than one
print(out["answers"]["churn_risk"]["noul"])   # probability the answer is yes
```

## Experiment 1 Verified Results & Downstream Integrations

- **Zero-Shot `convaiinnovations/laya-typed-decisions` ([data/results/one/results.json](data/results/one/results.json)):** Single-pass inference (`input_tokens: 218`, `output_tokens: 0`) on support triage returned `department = "billing"` (`0.8074`), `urgency = 1.8319` (`2: 0.8494`), and `churn_risk = 0.6661`.
- **Dry-Run & Small-Data Recipe ([data/results/dry_run.txt](data/results/dry_run.txt)):** `40` rows (`120` items) with `10%` calibration split leaves `108` training items. For `< 100` rows, override the default `8 x 8` batch to `--micro-batch 4 --grad-accum 4 --epochs 12` (or `TrainConfig(calib_frac=0.0)`), and defer gating on `answer_confidence` until 200+ labeled rows exist.
- **Downstream Projects:**
  - **[ONUS](https://github.com/niya-shroff/onus/tree/feature/demo) (`feature/demo`):** Pre-meetup safety/chat triage, post-meetup survey distillation, and `LayaCoordinatorAI` via `LAYA_SERVE_URL` sidecar ([docs/laya-integration.md](https://github.com/niya-shroff/onus/blob/feature/demo/docs/laya-integration.md)).
  - **[PRISM](https://github.com/niya-shroff/prism) (`main`):** Fast text-only creative brief triage (`LayaTextEngine`), `Arch E` `"gold"` soft-label distillation (`laya_distill.py`), and `label=<class>; ` positive-control checks (`positive_control.py`).

![laya_exp Experiment 1 Summary](docs/screenshots/exp1-results.png)
