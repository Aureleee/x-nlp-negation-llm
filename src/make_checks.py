"""Files for the model-independent checks: negation filter sample and the 50 ids for the stability rerun."""
import csv, json, random
from src.data import load_sst2

rows = load_sst2()
random.seed(0)
sample = random.sample(rows, 60)
with open("verification/negation_filter_check.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["id", "sentence", "filter_says_negated", "cues_found", "human: negated? (1/0)", "notes"])
    for r in sample:
        w.writerow([r["id"], r["sentence"], int(r["negated"]), " ".join(r["cues"]), "", ""])
random.seed(0)
pair_ids = json.load(open("verification/pair_ids.json"))  # written from match_pairs
json.dump(sorted(random.sample(pair_ids, 50)), open("verification/stability_ids.json", "w"))
print("negated:", sum(r["negated"] for r in rows), "/", len(rows))
