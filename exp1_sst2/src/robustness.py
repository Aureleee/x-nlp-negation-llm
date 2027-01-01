"""Two extra checks on top of src/analyze.py, for every model that has results.
1. Implicit negation: drop the pairs whose non-negated partner contains an implicit negation word
   (outside our cue list) and recompute the gap.
2. Error categories from the manual annotation files (verification/errors_*.csv)."""
import json, csv, glob, os
from collections import Counter
from src.data import load_sst2
from src.matching import match_pairs
from src.parse import parse_answer
from src.stats import paired_permutation_test, bootstrap_ci

IMPLICIT = {"rarely", "hardly", "barely", "seldom", "lack", "lacks", "lacking", "fail", "fails",
            "failed", "failing", "unlikely", "missing", "absent"}

rows = load_sst2()
pairs = match_pairs(rows)
implicit = [p for _, p in pairs if IMPLICIT & set(p["sentence"].lower().split())]
print(f"non-negated partners with an implicit negation word: {len(implicit)} / {len(pairs)}")
print("  ids:", [p["id"] for p in implicit])

out = {}
for path in sorted(glob.glob("results/raw/*.jsonl")):
    name = os.path.basename(path)[:-6]
    if name.startswith("rerun_"):
        continue
    raw = {json.loads(l)["id"]: parse_answer(json.loads(l)["raw_answer"]) for l in open(path)}
    keep = [(n, p) for n, p in pairs if p["id"] not in {q["id"] for q in implicit}]
    cn = [int(raw[n["id"]] == n["label"]) for n, _ in keep]
    cp = [int(raw[p["id"]] == p["label"]) for _, p in keep]
    d, pv = paired_permutation_test(cn, cp)
    lo, hi = bootstrap_ci(cn, cp)
    cats = {}
    for side in ["negated", "non_negated"]:
        f = f"verification/errors_{side}_{name}.csv"
        if os.path.exists(f):
            cats[side] = dict(Counter(r[4] for r in list(csv.reader(open(f)))[1:]))
    out[name] = {"pairs_without_implicit": len(keep), "acc_negated": sum(cn) / len(cn), "acc_non_negated": sum(cp) / len(cp),
                 "gap_points": 100 * d, "ci95_points": [100 * lo, 100 * hi], "p_value": pv, "error_categories": cats}
json.dump(out, open("results/robustness.json", "w"), indent=2)
print(json.dumps(out, indent=2))
