"""Plot the locked detector comparison without selecting new settings."""
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

ROOT = Path("results/detector_strengthening")


def read(name):
    with (ROOT/name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    tune = [row for row in read("tune.csv") if row["sequence"]=="COMBINED"]
    external = read("mot20_stride20.csv")
    selected = json.loads((ROOT/"locked.json").read_text())["mode"]
    fig = Figure(figsize=(10.5,4.8),layout="constrained")
    a,b = fig.subplots(1,2)
    names = ["640","960","1280","640 + 960","640 + tiles"]
    values = [float(r["f1"]) for r in tune]
    a.barh(names,values,color=["#00776f" if r["mode"]==selected else "#50616f" for r in tune])
    a.bar_label(a.containers[0],fmt="%.2f",padding=4)
    a.invert_yaxis()
    a.set(xlabel="High-score candidate F1 (%)",xlim=(0,90),title="MOT17 Tune · five candidates")
    labels = ["01","02","03","05","Overall"]
    selected_name = names[next(i for i,r in enumerate(tune) if r["mode"]==selected)]
    for i,(mode,text,color) in enumerate((("global640","640","#50616f"),(selected,selected_name,"#00776f"))):
        by_sequence = {r["sequence"]:float(r["recall"]) for r in external if r["mode"]==mode}
        y = [by_sequence["MOT20-"+key] if key!="Overall" else by_sequence["COMBINED"] for key in labels]
        b.bar(np.arange(5)+(i-.5)*.35,y,width=.33,label=text,color=color)
    b.set(xticks=range(5),xticklabels=labels,ylabel="Matched GT boxes (%)",
          title="MOT20 · fixed every-20th-frame sample")
    b.legend()
    a.grid(axis="x",alpha=.2)
    b.grid(axis="y",alpha=.2)
    fig.savefig(ROOT/"detector_comparison.png",dpi=160)


if __name__=="__main__":
    main()
