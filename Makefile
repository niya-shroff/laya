.PHONY: dry-run one

dry-run:
	uv run --env-file .env laya-train --data data/training/one/training.jsonl --base convaiinnovations/laya-typed-decisions --dry-run 2>&1 | tee data/results/dry_run.txt

one:
	uv run --env-file .env python experiments/one/one.py
