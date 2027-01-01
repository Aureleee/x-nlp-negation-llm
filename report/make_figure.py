"""Combined figure of the report: experiment 1 (SST-2) and experiment 2 (ScoNe). Run from the repo root."""
import csv, json, glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, TEXT, GRID = "#257de0", "#f47230", "#00b894", "#1f1f1f", "#d9d9d9"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "xtick.color": TEXT,
                     "ytick.color": TEXT, "axes.spines.top": False, "axes.spines.right": False})

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1, 1.5]})

# Experiment 1: matched pairs on SST-2
S = [json.load(open(f)) for f in sorted(glob.glob("exp1_sst2/results/summary_*.json"), reverse=True)]
w = 0.36
for i, s in enumerate(S):
    neg, non = 100 * s["acc_negated"], 100 * s["acc_matched_non_negated"]
    a1.bar(i - w / 2 - 0.01, non, w, color=BLUE, )
    a1.bar(i + w / 2 + 0.01, neg, w, color=ORANGE, )
    for x, v in [(i - w / 2, non), (i + w / 2, neg)]:
        a1.text(x, v + 1.2, f"{v:.1f}", ha="center", fontsize=7.5)
    a1.text(i, 106, f"gap {s['gap_points']:.1f}, p = {s['p_value']:.2f}", ha="center", fontsize=7)
a1.set_xticks(range(len(S)), [s["model"].split("/")[1].replace("-Instruct", "") for s in S], fontsize=7.5)
a1.set_ylim(0, 112); a1.set_yticks(range(0, 101, 20)); a1.set_ylabel("accuracy (%)")
a1.set_title("Exp. 1: sentiment, SST-2 (199 matched pairs)", fontsize=8.5, loc="left")

# Experiment 2: ScoNe, prompt P1 (and the RoBERTa-MNLI reference)
R = {(r["modele"], r["prompt"]): r for r in csv.DictReader(open("exp2_scone/resultats/resultats.csv"))}
rows = [("Qwen2.5-1.5B", "P1"), ("Qwen2.5-7B", "P1"), ("RoBERTa-MNLI", "sans_prompt")]
names = ["Qwen2.5-1.5B", "Qwen2.5-7B", "RoBERTa-MNLI\n(reference)"]
w = 0.26
for i, k in enumerate(rows):
    r = R[k]
    for j, (v, col, lab) in enumerate([("reussite_A", BLUE, "A: no negation"), ("reussite_B", AQUA, "B: negation, same answer"),
                                        ("reussite_C", ORANGE, "C: negation changes the answer")]):
        val = float(r[v])
        a2.bar(i + (j - 1) * (w + 0.02), val, w, color=col, )
        a2.text(i + (j - 1) * (w + 0.02), val + 1.2, f"{val:.0f}", ha="center", fontsize=7.5)
    a2.text(i, 106, f"A $-$ C = {float(r['ecart']):.1f}", ha="center", fontsize=7)
a2.axhline(50, color=TEXT, lw=0.7, ls=(0, (3, 3)), zorder=0)
a2.text(-0.5, 51.5, "chance", fontsize=7, ha="left")
a2.set_xticks(range(3), names, fontsize=7.5)
a2.set_ylim(0, 112); a2.set_yticks(range(0, 101, 20))
a2.set_title("Exp. 2: reasoning, ScoNe (482 items per version)", fontsize=8.5, loc="left")

for a in (a1, a2):
    a.yaxis.grid(True, color=GRID, lw=0.6); a.set_axisbelow(True)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=BLUE, label="no negation"), Patch(color=ORANGE, label="with negation (Exp. 1), negation that changes the answer (Exp. 2, C)"),
                    Patch(color=AQUA, label="negation that keeps the answer (Exp. 2, B)")],
           frameon=False, fontsize=7, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig("report/fig_results.png", dpi=300)
print("ok")
