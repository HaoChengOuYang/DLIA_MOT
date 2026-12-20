"""Figures for the counting evaluation from results/counting/*.csv."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path("results/counting")
METHODS = ["B0", "B1", "P1", "P2", "P3"]
COLORS = ["#7f8c8d", "#2e86c1", "#e67e22", "#27ae60", "#8e44ad"]


def main():
    s = pd.read_csv(ROOT / "summary.csv")
    c = pd.read_csv(ROOT / "counts.csv")
    sens = pd.read_csv(ROOT / "sensitivity.csv")
    causes = pd.read_csv(ROOT / "causes.csv")
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))

    a = ax[0, 0]
    x = np.arange(3)
    for i, m in enumerate(METHODS):
        v = [s[(s.subset == k) & (s.method == m)].MAE.item() for k in ("all", "static", "moving")]
        a.bar(x + (i - 2) * .16, v, .16, label=m, color=COLORS[i])
    a.set_xticks(x, ["All 14 lines", "Static (6)", "Moving (8)"])
    a.set_ylabel("MAE per line-direction (crossings)")
    a.set_title("Counting MAE, locked rule (1% height band, confirm 2)")
    a.legend(ncol=5, fontsize=9)

    a = ax[0, 1]
    for i, m in enumerate(METHODS):
        d = c[c.method == m]
        gt = np.r_[d.gt_in, d.gt_out]
        pr = np.r_[d.pred_in, d.pred_out]
        a.scatter(gt + (i - 2) * .12, pr, s=22, color=COLORS[i], label=m, alpha=.8)
    lim = max(c[["gt_in", "gt_out", "pred_in", "pred_out"]].max()) + 1
    a.plot([0, lim], [0, lim], "k--", lw=1)
    a.set_xlabel("GT count (per line and direction)")
    a.set_ylabel("Predicted count")
    a.set_title("Predicted vs GT counts (28 cells per method)")
    a.legend(fontsize=9)

    a = ax[1, 0]
    rows = sens[(sens.margin_rel == 0) & (~sens.once)]
    for i, m in enumerate(METHODS):
        for conf, ls in ((1, ":"), (2, "-"), (3, "--")):
            r = rows[rows.confirm == conf]
            a.plot(r.margin_frac * 100, r[f"relerr_{m}"], ls, color=COLORS[i], label=m if conf == 2 else None)
    a.set_xlabel("Hysteresis band (% of image height); dotted / solid / dashed = confirm 1 / 2 / 3")
    a.set_ylabel("Total |error| / GT crossings (%)")
    a.set_title("Anti-jitter sensitivity (descriptive, not used for selection)")
    a.legend(fontsize=9)

    a = ax[1, 1]
    tab = pd.crosstab(causes.kind + ": " + causes.cause, causes.source).reindex(columns=METHODS, fill_value=0)
    tab = tab.loc[tab.sum(axis=1).sort_values().index]
    left = np.zeros(len(tab))
    for i, m in enumerate(METHODS):
        a.barh(tab.index, tab[m], left=left, color=COLORS[i], label=m)
        left += tab[m].values
    a.set_xlabel("Unmatched crossing events (stacked over methods)")
    a.set_title("Likely causes of counting errors")
    a.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(ROOT / "counting.png", dpi=130)


if __name__ == "__main__":
    main()
