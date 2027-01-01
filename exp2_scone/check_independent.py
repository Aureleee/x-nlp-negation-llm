"""Independent check of Experiment 2, written separately from the notebook.

Re-parses every raw LLM answer with a new parser, compares it with the notebook's parsing,
recomputes accuracies from the raw predictions and counts in how many templates the A - C gap is positive.
Run from exp2_scone/:  python check_independent.py
"""
import re
import pandas as pd

p = pd.read_csv("resultats/predictions.csv")
llm = p[p.nom != "RoBERTa-MNLI"].copy()


def parse(text):
    """First sentence containing yes or no decides; both or neither is invalid (-1)."""
    for sentence in re.split(r"(?<=[.!?])\s+|\n", str(text)):
        words = set(re.findall(r"\b(yes|no)\b", sentence.lower()))
        if words:
            return {"yes": 1, "no": 0}[words.pop()] if len(words) == 1 else -1
    return -1


llm["mine"] = llm.brut.map(parse)
agree = (llm.mine == llm.prediction.fillna(-1).astype(int)).sum()
print(f"parser agreement: {agree} / {len(llm)}")

main = p[p.douteux == 0]
for (name, prompt), d in main.groupby(["nom", "prompt"]):
    acc = d.groupby("version").juste.mean() * 100
    per_template = d.groupby(["version", "modele_phrase"]).juste.mean().unstack(0)
    gap = per_template["A"] - per_template["C"]
    print(f"{name:13s} {prompt:11s} A {acc['A']:.1f}  B {acc['B']:.1f}  C {acc['C']:.1f}  "
          f"A-C {acc['A'] - acc['C']:.1f}  positive in {(gap > 0).sum()}/{len(gap)} templates")
