"""Compute the tables and the confusion-matrix figure of the paper from results/*.json."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import STAGES



def metrics(m):
    """Rows are true classes, columns predictions, in attack life-cycle order."""
    m = np.asarray(m, float)
    n, d, act, pred = m.sum(), np.diag(m), m.sum(1), m.sum(0)
    p = np.divide(d, pred, out=np.zeros(5), where=pred > 0)
    r = d / act
    f = np.divide(2 * p * r, p + r, out=np.zeros(5), where=p + r > 0)
    err = n - d.sum()
    pe = (act * pred).sum() / n**2
    rate = m / act[:, None]
    return dict(accuracy=100 * d.sum() / n, macro_f1=f.mean(), balanced_accuracy=r.mean(),
                kappa=(d.sum() / n - pe) / (1 - pe), errors=int(err),
                later_pct=100 * np.triu(m, 1).sum() / err, earlier_pct=100 * np.tril(m, -1).sum() / err,
                false_alarm_pct=100 * m[0, 1:].sum() / act[0], miss_pct=100 * m[1:, 0].sum() / act[1:].sum(),
                precision=p, recall=r, f1=f,
                precision_equal=np.divide(np.diag(rate), rate.sum(0), out=np.zeros(5), where=rate.sum(0) > 0),
                recon_error_share=100 * (act[1] - d[1]) / err)


def frame(rows):
    out = []
    for x in rows:
        k = metrics(x["confusion_matrix"])
        row = dict(setting=x["setting"], model=x["model"], fit_s=x["fit_s"], predict_s=x["predict_s"])
        row.update({a: b for a, b in k.items() if not isinstance(b, np.ndarray)})
        for name in ("precision", "recall", "f1", "precision_equal"):
            row.update({f"{name}: {s}": v for s, v in zip(STAGES, k[name])})
        out.append(row)
    return pd.DataFrame(out)


def draw_matrix(ax, m, title):
    short = ["Benign", "Recon.", "Initial\nAccess", "Lateral\nMov.", "Exfil."]
    m = np.asarray(m)
    r = m / m.sum(1, keepdims=True)
    im = ax.imshow(r, cmap="Blues", vmin=0, vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{m[i, j]:,}\n{100 * r[i, j]:.1f}%", ha="center", va="center", fontsize=7.5,
                    color="white" if r[i, j] > 0.55 else "black")
    ax.set_xticks(range(5), short, fontsize=8)
    ax.set_yticks(range(5), short, fontsize=8)
    ax.set(title=title, xlabel="Predicted", ylabel="Actual")
    return im


def main():
    R = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
    Path("figures").mkdir(exist_ok=True)
    Path("tables").mkdir(exist_ok=True)
    pd.set_option("display.width", 250, "display.max_columns", 50)
    for name in ("main", "ablation", "temporal", "repeats"):
        file = R / f"{name}.json"
        if not file.exists():
            continue
        rows = json.loads(file.read_text())
        t = frame(rows)
        t.to_csv(f"tables/{name}.csv", index=False, float_format="%.5f")
        print(f"\n== {name}\n", t.iloc[:, :14].round(3).to_string())
        print(t[["setting", "model"] + [c for c in t if ":" in c and "equal" not in c]].round(3).to_string())
        if name == "repeats":
            print(t.groupby(["setting", "model"])[["accuracy", "macro_f1", "later_pct", "f1: Lateral movement"]].agg(["mean", "std"]).round(4))
        if name == "main":
            order = ["Random Forest", "Decision Tree", "MLP", "Logistic Regression", "Ridge Classifier"]
            fig, axes = plt.subplots(2, 3, figsize=(11, 7.4), constrained_layout=True)
            axes = axes.ravel()
            by = {x["model"]: np.array(x["confusion_matrix"]) for x in rows}
            for ax, model, letter in zip(axes, [o for o in order if o in by], "abcde"):
                im = draw_matrix(ax, by[model], f"({letter}) {model}")
            axes[5].axis("off")
            fig.colorbar(im, ax=axes[5], location="left", shrink=0.8, label="Share of actual class")
            fig.savefig("figures/confusion_matrices.png", dpi=300)


if __name__ == "__main__":
    main()
