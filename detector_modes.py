"""Compare 640, 960 and fused detection with locked B0 and P3 on MOT17 and MOT20."""
import argparse
import json
import os
import shutil
import time
from contextlib import ExitStack
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from detector_strengthening import Detector, windows, DATA, ROOT, np, cv2, torch
from run_b1 import Boxes, Encoder, digest
from torchvision.ops import nms
from cache20 import CACHE
from track20 import tracker_for
from eval_b0 import evaluate
from optimize import write

WORK = ROOT/"runs/detector_modes"
OUT = ROOT/"results/detector_modes"
ASSOCIATION = ROOT/"results/association"
MODES = ("global640","global960","multiscale")
METHODS = ("B0","P3")
CHUNK = 100


def configs():
    cfg = json.loads((ASSOCIATION/"test_inputs.json").read_text())
    assoc = json.loads((ASSOCIATION/"locked.json").read_text())
    other = json.loads((ROOT/"results/mot20/config.json").read_text())
    for key in ("tracker","weights_sha256","osnet_sha256","conf","iou","classes","max_det","alpha"):
        if cfg[key]!=other[key]:
            raise ValueError(f"Locked MOT17 and MOT20 configuration disagree: {key}")
    if (assoc["policy"],assoc["weight"]) != (other["policy"],other["weight"]):
        raise ValueError("Locked ReID configuration differs")
    return cfg,assoc


def sequences(dataset):
    if dataset=="MOT17":
        return [(name,n,first,DATA/name/"img1") for name,n,first in windows("test")]
    from cache20 import LENGTHS
    return [(name,n,1,ROOT/"data/raw/MOT20/train"/name/"img1") for name,n in LENGTHS.items()]


def load_chunk(path,n):
    with np.load(path,allow_pickle=False) as data:
        boxes,features,offsets = data["boxes"],data["vectors"],data["offsets"]
    if (offsets.shape!=(n+1,) or offsets[0]!=0 or offsets[-1]!=len(boxes)
            or (np.diff(offsets)<0).any() or boxes.shape!=(len(boxes),6)
            or features.shape!=(len(boxes),512)
            or not np.isfinite(boxes).all() or not np.isfinite(features).all()):
        raise ValueError(f"Invalid shared input {path}")
    return boxes,features,offsets


def cache_dataset(dataset,cfg):
    out = WORK/dataset/"960"
    out.mkdir(parents=True,exist_ok=True)
    provenance = {"input_size":960,"detector":cfg,"chunk":CHUNK}
    stamp = out/"config.json"
    if stamp.exists() and json.loads(stamp.read_text())!=provenance:
        raise ValueError(f"Existing cache has different inputs: {out}")
    stamp.write_text(json.dumps(provenance,indent=2))
    detector,encoder = Detector(cfg),Encoder("cuda:0")
    cv2.setNumThreads(2)
    hashes = {}
    for name,n,first,images in sequences(dataset):
        for lo in range(0,n,CHUNK):
            length = min(CHUNK,n-lo)
            path = out/f"{name}_{lo+1:06}.npz"
            if not path.exists():
                boxes,features = [],[]
                for i in range(lo,lo+length):
                    source = images/f"{first+i:06d}.jpg"
                    image = cv2.imread(str(source))
                    if image is None:
                        raise FileNotFoundError(source)
                    result = detector.predict(image,960)[0]
                    boxes.append(result)
                    features.append(encoder(image,Boxes(result,image.shape[:2]),
                                            cfg["tracker"]["track_high_thresh"]))
                temp = path.with_suffix(".tmp.npz")
                np.savez(temp,boxes=np.concatenate(boxes),vectors=np.concatenate(features),
                         offsets=np.cumsum([0]+[len(row) for row in boxes]))
                load_chunk(temp,length)
                temp.replace(path)
            else:
                load_chunk(path,length)
            hashes[path.name] = digest(path)
            print(dataset,name,lo+length,n,flush=True)
    (out/"sha256.json").write_text(json.dumps(hashes,indent=2))


def original17(name,n,first,cfg):
    raw = ROOT/"runs/b0/test/all/detections"/f"{name}.jsonl"
    embs = ROOT/"runs/b1/test/all/embeddings"/f"{name}.npz"
    if digest(raw)!=cfg["detections_sha256"][name] or digest(embs)!=cfg["embeddings_sha256"][name]:
        raise ValueError(f"Reference cache changed: {name}")
    rows = [json.loads(line) for line in raw.read_text().splitlines()]
    dets = [np.asarray(row["xyxy_conf_cls"],np.float32).reshape(-1,6) for row in rows]
    with np.load(embs,allow_pickle=False) as data:
        vectors,offsets = data["vectors"],data["offsets"]
    if ([row["frame"] for row in rows]!=list(range(first,first+n))
            or not np.array_equal(np.diff(offsets),[len(d) for d in dets])
            or offsets[0]!=0 or offsets[-1]!=len(vectors)
            or vectors.shape!=(sum(map(len,dets)),512)):
        raise ValueError(f"Misaligned MOT17 reference: {name}")
    return dets,vectors,offsets


def fuse_inputs(boxes640,embs640,boxes960,embs960,limit=300):
    """Apply the published 0.55 NMS; preserve the embedding of each selected box."""
    boxes = np.concatenate((boxes640,boxes960))
    features = np.concatenate((embs640,embs960))
    if not len(boxes):
        return boxes,features
    keep = nms(torch.from_numpy(boxes[:,:4].copy()),
               torch.from_numpy(boxes[:,4].copy()),.55).numpy()[:limit]
    return boxes[keep],features[keep]


def rows_for(dataset,name,n,first,cfg,wait):
    expected20 = {}
    if dataset=="MOT17":
        old_boxes, old_vectors, old_offsets = original17(name,n,first,cfg)
    else:
        expected20 = json.loads((ROOT/"results/mot20/cache_sha256.json").read_text())
    for lo in range(0,n,CHUNK):
        count = min(CHUNK,n-lo)
        filename = f"{name}_{lo+1:06}.npz"
        challenger = WORK/dataset/"960"/filename
        while wait and not challenger.exists():
            time.sleep(2)
        after, appearance, offsets = load_chunk(challenger,count)
        if dataset=="MOT20":
            previous = CACHE/filename
            if digest(previous)!=expected20[filename]:
                raise ValueError(f"Reference cache changed: {previous}")
            ref,ref_appearance,ref_offsets = load_chunk(previous,count)
        for j in range(count):
            if dataset=="MOT17":
                k = lo+j
                base = old_boxes[k]
                basefeat = old_vectors[old_offsets[k]:old_offsets[k+1]]
            else:
                start,stop = ref_offsets[j:j+2]
                base,basefeat = ref[start:stop],ref_appearance[start:stop]
            start,stop = offsets[j:j+2]
            extra,extrafeat = after[start:stop],appearance[start:stop]
            fused = fuse_inputs(base,basefeat,extra,extrafeat,cfg["max_det"])
            yield lo+j+1,{"global640":(base,basefeat),"global960":(extra,extrafeat),"multiscale":fused}


def replay(dataset,cfg,wait):
    top = WORK/dataset
    for name,n,first,_ in sequences(dataset):
        trackers = {(mode,m):tracker_for(m) for mode in MODES for m in METHODS}
        files = {key:top/key[0]/"trackers"/key[1]/"data"/f"{name}.txt" for key in trackers}
        for dest in files.values():
            dest.parent.mkdir(parents=True,exist_ok=True)
        with ExitStack() as stack:
            streams = {key:stack.enter_context(dest.with_suffix(".part").open("w")) for key,dest in files.items()}
            for frame,variants in rows_for(dataset,name,n,first,cfg,wait):
                for mode,(det,features) in variants.items():
                    boxes = Boxes(det,(1,1))
                    for m in METHODS:
                        tracker = trackers[mode,m]
                        if m=="P3":
                            tracker.features = features
                        for x,y,r,b,tid,score,*_ in tracker.update(boxes,None):
                            streams[mode,m].write(f"{frame},{int(tid)},{x:.4f},{y:.4f},{r-x:.4f},{b-y:.4f},{score:.6f},-1,-1,-1\n")
                if frame%500==0:
                    print(dataset,"replay",name,frame,n,flush=True)
        for key,dest in files.items():
            if trackers[key].frame_id!=n:
                raise ValueError((dataset,name,key))
            dest.with_suffix(".part").replace(dest)
            if key[0]=="global640":
                method = key[1]
                source = (ASSOCIATION/method/"tracks"/dest.name if dataset=="MOT17"
                          else ROOT/"runs/mot20/trackers"/method/"data"/dest.name)
                if source.read_text()!=dest.read_text():
                    raise ValueError(f"640 replay differs from archived tracks: {dataset} {method} {name}")
        print(dataset,"replay",name,n,n,flush=True)


def scores(dataset):
    import csv
    import zipfile
    from decimal import Decimal

    top = WORK/dataset
    output = OUT/dataset
    output.mkdir(parents=True,exist_ok=True)
    lengths = {name:n for name,n,_,_ in sequences(dataset)}
    results = []
    reference = {}
    with zipfile.ZipFile(output/"tracks.zip","w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as archive:
        for mode in MODES:
            for name in lengths:
                gt = Path(f"gt/{name}/gt/gt.txt")
                (top/mode/gt).parent.mkdir(parents=True,exist_ok=True)
                base = ROOT/("runs/b0/test/all" if dataset=="MOT17" else "runs/mot20")
                shutil.copyfile(base/gt,top/mode/gt)
            for method in METHODS:
                results.extend(dict(dataset=dataset,mode=mode,method=method,**r)
                               for r in evaluate(top/mode,lengths,method,benchmark=dataset))
                for name in lengths:
                    src = top/mode/"trackers"/method/"data"/f"{name}.txt"
                    archive.write(src,f"{mode}/{method}/{name}.txt")
                target = output/mode/method
                shutil.copytree(top/mode/"evaluation"/method,target,dirs_exist_ok=True)
                if mode=="global640":
                    src = (ASSOCIATION/method/"metrics.csv" if dataset=="MOT17"
                           else ROOT/"results/mot20"/method/"metrics.csv")
                    with src.open(newline="") as stream:
                        reference[method] = {row["sequence"]:row for row in csv.DictReader(stream)}
    for row in results:
        if row["mode"]=="global640":
            expected = reference[row["method"]][row["sequence"]]
            for key in ("HOTA","IDF1","MOTA","IDSW","CLR_TP","CLR_FP","CLR_FN","Frag"):
                if Decimal(str(row[key]))!=Decimal(expected[key]):
                    raise ValueError(f"640 metric mismatch: {dataset} {row['method']} {key}")
    write(output/"sequence_metrics.csv",results)
    shutil.copyfile(top/"960/sha256.json",output/"global960_cache_sha256.json")
    with zipfile.ZipFile(output/"tracks.zip") as archive:
        if len(archive.namelist())!=len(MODES)*len(METHODS)*len(lengths) or archive.testzip():
            raise ValueError("Track archive verification failed")

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("cache","replay","evaluate"))
    cli.add_argument("--dataset",choices=("MOT17","MOT20","all"),default="all")
    cli.add_argument("--wait",action="store_true")
    args = cli.parse_args()
    cfg,_ = configs()
    for dataset in (("MOT17","MOT20") if args.dataset=="all" else (args.dataset,)):
        if args.action=="cache":
            cache_dataset(dataset,cfg)
        elif args.action=="replay":
            replay(dataset,cfg,args.wait)
        else:
            scores(dataset)


if __name__=="__main__":
    main()
