"""Draw the configuration, temporal-split and feature-importance figures of the paper from results/*.json."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import draw_matrix, metrics
from common import STAGES

R = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
F = Path("figures")
F.mkdir(exist_ok=True)
INK, MUTED, GRID = "#1f2933", "#52606d", "#e4e7eb"
C1, C2 = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": "#9aa5b1",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True})


def rows(name):
    return json.loads((R / f"{name}.json").read_text())


def cm(name, setting, model="Random Forest"):
    return next(x["confusion_matrix"] for x in rows(name) if x["setting"] == setting and x["model"] == model)


def grouped(ax, labels, series, fmt, xlabel, xmax):
    """Horizontal bars, one group per label, two series."""
    pos, h = np.arange(len(labels)), 0.34
    for k, (name, values, color) in enumerate(series):
        y = pos + (k - 0.5) * (h + 0.04)
        ax.barh(y, values, h, color=color, label=name)
        for yy, v in zip(y, values):
            ax.text(v + xmax * 0.012, yy, fmt.format(v), va="center", fontsize=7.5)
    ax.set(yticks=pos, yticklabels=labels, xlabel=xlabel, xlim=(0, xmax))
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.tick_params(length=0)


# Effect of imbalance handling and ports
settings = [("SMOTE", "main", "main"), ("Class weights", "ablation", "class weights"),
            ("No resampling", "ablation", "no resampling"), ("SMOTE, no ports", "ablation", "no ports")]
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), constrained_layout=True, sharey=True)
for ax, key, label, xmax, scale in ((axes[0], "later_pct", "Errors that assign a later stage (%)", 100, 1),
                                    (axes[1], "p3", "Precision for lateral movement", 1, 1)):
    series = []
    for model, color in (("Random Forest", C1), ("Decision Tree", C2)):
        m = [metrics(cm(f, s, model)) for _, f, s in settings]
        series.append((model, [x["precision"][3] if key == "p3" else x[key] for x in m], color))
    grouped(ax, [s[0] for s in settings], series, "{:.2f}" if key == "p3" else "{:.1f}", label, xmax)
axes[0].set_title("(a)", loc="left", fontsize=9)
axes[1].set_title("(b)", loc="left", fontsize=9)
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False)
fig.savefig(F / "imbalance_handling.png", dpi=300)

# Random split against temporal split, Random Forest with SMOTE
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), constrained_layout=True, sharey=True)
a, b = metrics(cm("main", "main")), metrics(cm("temporal", "SMOTE"))
for ax, key, letter in ((axes[0], "precision", "(a)"), (axes[1], "recall", "(b)")):
    grouped(ax, STAGES, [("Random split", a[key], C1), ("Temporal split", b[key], C2)], "{:.2f}", key.capitalize(), 1.1)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.set_title(letter, loc="left", fontsize=9)
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, frameon=False)
fig.savefig(F / "temporal_split.png", dpi=300)

fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.0), constrained_layout=True)
for ax, model, letter in zip(axes, ("Random Forest", "Decision Tree"), "ab"):
    im = draw_matrix(ax, cm("temporal", "SMOTE", model), f"({letter}) {model}")
fig.colorbar(im, ax=axes, shrink=0.8, label="Share of actual class")
fig.savefig(F / "temporal_confusion.png", dpi=300)

# Permutation importance, ten strongest features in the random split
a, b = rows("importance")
top = np.argsort(a["mean"])[::-1][:10]
names = [a["features"][i] for i in top]
val = lambda r: [r["mean"][r["features"].index(n)] if n in r["features"] else 0 for n in names]
fig, ax = plt.subplots(figsize=(7.2, 4.3), constrained_layout=True)
xmax = 1.15 * max(max(val(a)), max(val(b)))
grouped(ax, names, [("Random split", val(a), C1), ("Temporal split", val(b), C2)], "{:.3f}",
        "Decrease in macro F1 when the feature is permuted", xmax)
ax.legend(frameon=False, loc="lower right")
fig.savefig(F / "feature_importance.png", dpi=300)
