"""Compute secondary diagnostics without changing the locked selector."""
import csv
from pathlib import Path
from decimal import Decimal
import eval_recovery
from matplotlib.figure import Figure

ROOT = Path("results/association")
METHODS = ["B0", "B1", "P1", "P2", "P3"]


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def main():
    eval_recovery.main(METHODS, ROOT, ROOT)
    before = read(Path("results/p3/visibility_events.csv"))
    after = read(ROOT / "visibility_events.csv")
    for old, new in zip(before, after, strict=True):
        for key in ("sequence", "gt_id", "before_local", "after_local", "B0"):
            if old[key] != new[key]:
                raise ValueError(key)
    with (ROOT/"diagnostics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method","metric","before","after","delta"])
        for m in METHODS:
            paths = [Path(f"runs/{m.lower()}/test/all/evaluation/{m}"), ROOT/m/"trackeval"]
            summaries = []
            for path in paths:
                keys, values = (path/"pedestrian_summary.txt").read_text().splitlines()
                summaries.append(dict(zip(keys.split(), values.split(), strict=True)))
            for k in ("DetA","AssA","DetRe","DetPr","AssRe","AssPr","IDTP","IDFP","IDFN","IDs"):
                x,y = [Decimal(s[k]) for s in summaries]
                writer.writerow([m,k,x,y,y-x])
            x,y = [sum(r[m]=="same" for r in rows) for rows in (before, after)]
            writer.writerow([m,"same_id",x,y,y-x])
    for name in ("tune", "test"):
        for m in ("B0","B1"):
            path = Path(f"runs/{m.lower()}/{name}/all/metrics.csv")
            (ROOT / f"{name}_{m}_baseline.csv").write_bytes(path.read_bytes())
    changes = read(ROOT / "changes.csv")
    fig = Figure(figsize=(12, 5), layout="constrained")
    fig.suptitle("MOT17   /   Change from the original association policy", fontsize=17)
    for ax, key, label in zip(fig.subplots(1, 4), ["HOTA","IDF1","MOTA","IDSW"],
                              ["HOTA  (pp)", "IDF1  (pp)", "MOTA  (pp)", "ID switches  (count)"]):
        delta = {r["method"]:float(r["delta"]) for r in changes
                 if r["sequence"]=="COMBINED_SEQ" and r["metric"]==key}
        limit = max(abs(x) for x in delta.values()) or 1
        ax.axvline(0, color="#8391a1", lw=1)
        for i, method in enumerate(METHODS):
            x = delta[method]
            color = "#0a7767" if (x<0)==(key=="IDSW") else "#bd4b32"
            if not x:
                color = "#667380"
            ax.barh(i, x, height=.43, color=color)
            text = f"{x:+.0f}" if key=="IDSW" else f"{x:+.2f}"
            ax.text(x+(.05 if x>=0 else -.05)*limit, i, text if x else "0",
                    va="center", ha="right" if x<0 else "left", color=color)
        ax.set(xlim=(-1.8*limit,1.8*limit), yticks=range(5), yticklabels=METHODS, xticks=[])
        ax.set_title(label, pad=13)
        ax.invert_yaxis()
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    fig.supxlabel("Teal = better    /    Rust = worse    /    7 sequences, 2,659 frames", fontsize=11)
    fig.savefig(ROOT / "changes.png", dpi=140)


if __name__ == "__main__":
    main()
