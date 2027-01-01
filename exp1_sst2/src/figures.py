"""Report figures from results/summary_*.json and results/robustness.json."""
import json, glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, TEXT, GRID = "#257de0", "#f47230", "#00b894", "#1f1f1f", "#d9d9d9"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "xtick.color": TEXT,
                     "ytick.color": TEXT, "axes.spines.top": False, "axes.spines.right": False})
S = {json.load(open(f))["model"]: json.load(open(f)) for f in sorted(glob.glob("results/summary_*.json"))}
R = json.load(open("results/robustness.json"))
models = list(S)
short = {m: m.split("/")[1].replace("-Instruct", "") for m in models}

# Figure 1: accuracy on matched pairs
fig, ax = plt.subplots(figsize=(4.2, 2.6))
w = 0.36
for i, m in enumerate(models):
    a_neg, a_pos = 100 * S[m]["acc_negated"], 100 * S[m]["acc_matched_non_negated"]
    b1 = ax.bar(i - w / 2 - 0.01, a_neg, w, color=ORANGE, label="with negation" if i == 0 else None)
    b2 = ax.bar(i + w / 2 + 0.01, a_pos, w, color=BLUE, label="without (matched)" if i == 0 else None)
    for x, v in [(i - w / 2, a_neg), (i + w / 2, a_pos)]:
        ax.text(x, v + 1, f"{v:.1f}", ha="center", fontsize=8, color=TEXT)
    ax.text(i, 104, f"gap {S[m]['gap_points']:.1f} pts, p = {S[m]['p_value']:.2f}", ha="center", fontsize=7.5, color=TEXT)
ax.set_xticks(range(len(models)), [short[m] for m in models])
ax.set_ylim(50, 110); ax.set_yticks([50, 60, 70, 80, 90, 100]); ax.set_ylabel("accuracy (%)")
ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.32))
fig.tight_layout(); fig.savefig("figures/fig1_accuracy.png", dpi=300)

# Figure 2: manual error categories
cats = [("model error", BLUE), ("ambiguous", ORANGE), ("questionable gold", AQUA)]
fig, ax = plt.subplots(figsize=(4.2, 2.5))
labels, y = [], 0
for m in models:
    name = m.replace("/", "__")
    for side, lab in [("negated", "with negation"), ("non_negated", "without")]:
        c = R[name]["error_categories"][side]; left = 0
        for k, col in cats:
            v = c.get(k, 0)
            if v:
                ax.barh(y, v, left=left, color=col, height=0.62, edgecolor="white", linewidth=1.5, label=k if y == 0 else None)
                ax.text(left + v / 2, y, str(v), ha="center", va="center", fontsize=7.5, color="white")
            left += v
        labels.append(f"{short[m]}\n{lab}"); y += 1
ax.set_yticks(range(len(labels)), labels, fontsize=7.5); ax.invert_yaxis()
ax.set_xlabel("number of errors on the 199 pairs")
ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="lower center", bbox_to_anchor=(0.4, 1.0))
fig.tight_layout(); fig.savefig("figures/fig2_error_categories.png", dpi=300)
print("ok")
