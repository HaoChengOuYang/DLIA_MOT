"""MOT20 TrackEval, paired deltas and normalized errors. No selector or training."""
import csv
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
from cache20 import LENGTHS
from track20 import OUT, ROOT, METHODS
from eval_b0 import evaluate
from optimize import write


def summary(path):
    keys, values = path.read_text().splitlines()
    return dict(zip(keys.split(),values.split(),strict=True))


def main():
    if not (OUT/"cache_sha256.json").exists():
        raise RuntimeError("Run track20.py first")
    cfg = json.loads(Path("results/association/test_inputs.json").read_text())
    for k in ("detections_sha256","embeddings_sha256","split","sequence"):
        cfg.pop(k,None)
    lock = json.loads(Path("results/association/locked.json").read_text())
    cfg.update(policy=lock["policy"],weight=lock["weight"],lengths=LENGTHS,benchmark="MOT20")
    (OUT/"config.json").write_text(json.dumps(cfg,indent=2))
    for name,n in LENGTHS.items():
        source = Path("data/raw/MOT20/train")/name
        if len(list((source/"img1").glob("*.jpg")))!=n:
            raise ValueError(name)
        dest = ROOT/"gt"/name/"gt/gt.txt"
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source/"gt/gt.txt",dest)
    scores, detail = [], []
    for method in METHODS:
        folder = OUT/method
        folder.mkdir(exist_ok=True)
        for name,n in LENGTHS.items():
            path = ROOT/"trackers"/method/"data"/(name+".txt")
            rows = np.loadtxt(path,delimiter=",")
            if (rows.shape[1]!=10 or not np.isfinite(rows).all() or rows[:,0].min()<1 or
                    rows[:,0].max()>n or len(np.unique(rows[:,:2],axis=0))!=len(rows)):
                raise ValueError(path)
        results = evaluate(ROOT,LENGTHS,method,benchmark="MOT20")
        write(folder/"metrics.csv",results)
        shutil.copytree(ROOT/"evaluation"/method,folder/"trackeval",dirs_exist_ok=True)
        for row in results:
            detail.append(dict(method=method,**row))
        for dataset,src in [("MOT17",Path("results/association")/method),("MOT20",folder)]:
            with (src/"metrics.csv").open() as f:
                row = list(csv.DictReader(f))[-1]
            extra = summary(src/"trackeval/pedestrian_summary.txt")
            gt = int(extra["GT_Dets"])
            if gt != int(row["CLR_TP"])+int(row["CLR_FN"]):
                raise ValueError(method)
            scores.append(dict(dataset=dataset,method=method,**row,GT=gt,
                               switches_per_1000_GT=round(1000*int(row["IDSW"])/gt,4),
                               **{k:extra[k] for k in ("AssA","DetA","CLR_Re","CLR_Pr")}))
        write(OUT/"comparison.csv",scores)
        write(OUT/"sequences.csv",detail)
    with zipfile.ZipFile(OUT/"tracks.zip","w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for m in METHODS:
            for name in LENGTHS:
                p = ROOT/"trackers"/m/"data"/(name+".txt")
                z.write(p,f"{m}/data/{name}.txt")
    with zipfile.ZipFile(OUT/"tracks.zip") as z:
        assert len(z.namelist())==20 and z.testzip() is None


if __name__=="__main__":
    main()
