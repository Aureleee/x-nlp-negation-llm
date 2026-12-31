"""Results for one model: accuracies, paired test, CI, figure, and the files for manual checks.
Usage: python -m src.analyze --model Qwen/Qwen2.5-1.5B-Instruct"""
import argparse, json, csv, random, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.data import load_sst2
from src.matching import match_pairs
from src.parse import parse_answer
from src.stats import accuracy, paired_permutation_test, bootstrap_ci


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    name = args.model.replace("/", "__")

    rows = load_sst2()
    raw = {}
    for l in open(f"results/raw/{name}.jsonl"):
        x = json.loads(l)
        raw[x["id"]] = x  # last run wins if a sentence was run twice
    pred = {i: parse_answer(x["raw_answer"]) for i, x in raw.items()}
    correct = {r["id"]: int(pred.get(r["id"]) == r["label"]) for r in rows if r["id"] in pred}

    pairs = [(n, p) for n, p in match_pairs(rows) if n["id"] in correct and p["id"] in correct]
    c_neg = [correct[n["id"]] for n, _ in pairs]
    c_pos = [correct[p["id"]] for _, p in pairs]
    diff, pval = paired_permutation_test(c_neg, c_pos)
    lo, hi = bootstrap_ci(c_neg, c_pos)
    n_invalid = sum(v is None for v in pred.values())

    summary = {"model": args.model, "n_answers": len(pred), "n_invalid": n_invalid,
               "n_pairs": len(pairs), "acc_negated": accuracy(c_neg), "acc_matched_non_negated": accuracy(c_pos),
               "gap_points": 100 * diff, "ci95_points": [100 * lo, 100 * hi], "p_value": pval,
               }
    json.dump(summary, open(f"results/summary_{name}.json", "w"), indent=2)
    print(json.dumps(summary, indent=2))

    plt.figure(figsize=(4, 3.5))
    plt.bar(["with negation", "without (matched)"], [100 * summary["acc_negated"], 100 * summary["acc_matched_non_negated"]],
            color=["tab:red", "tab:blue"])
    plt.ylabel("accuracy (%)")
    plt.title(f"{args.model}\n{len(pairs)} pairs, gap {100*diff:.1f} pts, p={pval:.3f}", fontsize=8)
    plt.ylim(0, 100)
    plt.tight_layout()
    plt.savefig(f"figures/accuracy_{name}.png", dpi=150)

    # Files for the manual verification steps
    by_id = {r["id"]: r for r in rows}
    if not os.path.exists(f"verification/errors_negated_{name}.csv"):
     with open(f"verification/errors_negated_{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "sentence", "gold", "raw_answer", "category (model error / questionable gold / ambiguous)", "annotator", "notes"])
        for n, _ in pairs:
            if not correct[n["id"]]:
                w.writerow([n["id"], n["sentence"], n["label"], raw[n["id"]]["raw_answer"], "", "", ""])
    if not os.path.exists(f"verification/errors_non_negated_{name}.csv"):
     with open(f"verification/errors_non_negated_{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "sentence", "gold", "raw_answer", "category (model error / questionable gold / ambiguous)", "annotator", "notes"])
        for _, p in pairs:
            if not correct[p["id"]]:
                w.writerow([p["id"], p["sentence"], p["label"], raw[p["id"]]["raw_answer"], "", "", ""])
    random.seed(0)
    sample = random.sample(sorted(raw), min(30, len(raw)))
    if not os.path.exists(f"verification/parser_check_{name}.csv"):
     with open(f"verification/parser_check_{name}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "raw_answer", "parsed (1=pos, 0=neg, empty=invalid)", "human label of the answer", "agree?"])
        for i in sample:
            w.writerow([i, raw[i]["raw_answer"], "" if pred[i] is None else pred[i], "", ""])


if __name__ == "__main__":
    main()
