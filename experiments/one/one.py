import json
import laya
from experiments.load_data import load_jsonl

TRAINING_DATA_PATH = "data/training/one/training.jsonl"
RESULTS_PATH = "data/results/one/results.json"

# Set the model we want to use
agent = laya.Agent("convaiinnovations/laya-typed-decisions")

# Load rows and run prediction with each row's state and questions
rows = load_jsonl(TRAINING_DATA_PATH)
row = rows[0]
result = agent.predict(row["state"], row["questions"])

# print the results and write them back to a json
print(result["answers"])
with open(RESULTS_PATH, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2)