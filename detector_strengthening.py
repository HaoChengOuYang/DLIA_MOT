"""Select stronger detector inference on MOT17 Tune, then test locked B0/P3."""
import argparse
import configparser
import csv
import json
import shutil
from pathlib import Path
from time import perf_counter

from run_b0 import ROOT, YOLO, cv2, np, torch
from torchvision.ops import nms
from eval_b0 import evaluate
from eval_recovery import match
from optimize import write
from run_b1 import Boxes, Encoder, digest
from track20 import tracker_for
from cache20 import CACHE, LENGTHS

DATA = ROOT/"data/raw/MOT17/train"
RESULT = ROOT/"results/detector_strengthening"
WORK = ROOT/"runs/detector_strengthening"
MODES = ("global640","global960","global1280","multiscale","tiles")


def merge(detections, limit):
    array = np.concatenate(detections)
    if not len(array):
        return array
    boxes = torch.from_numpy(array[:,:4].copy())
    scores = torch.from_numpy(array[:,4].copy())
    return array[nms(boxes,scores,.55).numpy()[:limit]]


class Detector:
    def __init__(self,cfg):
        path = ROOT/"runs/detect/mot17_yolo11s/weights/best.pt"
        if digest(path)!=cfg["weights_sha256"]:
            raise ValueError("Wrong YOLO checkpoint")
        self.yolo = YOLO(str(path))
        self.options = {k:cfg[k] for k in ("conf","iou","classes","max_det")}

    def predict(self,images,size):
        return [r.boxes.cpu().numpy().data.copy() for r in self.yolo.predict(
            images,imgsz=size,device=0,verbose=False,**self.options)]

    def by_tiles(self,image,base):
        h,w = image.shape[:2]
        ch,cw = (max(1,round(.6*v)) for v in (h,w))
        windows = [(x,y) for y in (0,h-ch) for x in (0,w-cw)]
        tiles = self.predict([image[y:y+ch,x:x+cw] for x,y in windows],640)
        found = [base]
        for (x,y),det in zip(windows,tiles,strict=True):
            keep = np.ones(len(det),bool)
            if x:
                keep &= det[:,0]>4
            if y:
                keep &= det[:,1]>4
            if x+cw<w:
                keep &= det[:,2]<cw-4
            if y+ch<h:
                keep &= det[:,3]<ch-4
            det = det[keep]
            det[:,[0,2]] += x
            det[:,[1,3]] += y
            found.append(det)
        return merge(found,self.options["max_det"])

    def variants(self,image,modes):
        found = {}
        for key,size in (("global640",640),("global960",960),("global1280",1280)):
            needed = key in modes or (key=="global640" and ("multiscale" in modes or "tiles" in modes))
            needed |= key=="global960" and "multiscale" in modes
            if needed:
                start = perf_counter()
                found[key] = self.predict(image,size)[0],perf_counter()-start
        if "multiscale" in modes:
            start = perf_counter()
            a,b = found["global640"],found["global960"]
            det = merge([a[0],b[0]], self.options["max_det"])
            found["multiscale"] = det,a[1]+b[1]+perf_counter()-start
        if "tiles" in modes:
            start = perf_counter()
            a = found["global640"]
            det = self.by_tiles(image,a[0])
            found["tiles"] = det,a[1]+perf_counter()-start
        return {mode:found[mode] for mode in modes}


def windows(split):
    src = ROOT/"runs/b0"/split/"all"
    lengths = json.loads((src/"lengths.json").read_text())
    expected = 532 if split=="tune" else 2659
    if len(lengths)!=7 or sum(lengths.values())!=expected:
        raise ValueError("Expected complete MOT17 split")
    for name,n in lengths.items():
        info = configparser.ConfigParser()
        info.read(DATA/name/"seqinfo.ini")
        full = info["Sequence"].getint("seqLength")
        first = (int(.4*full) if split=="tune" else full//2)+1
        if n != (full//2-first+1 if split=="tune" else full-first+1):
            raise ValueError(f"Unexpected split alignment: {name}")
        yield name,n,first


def frames(name,n,first):
    for i in range(n):
        path = DATA/name/"img1"/f"{first+i:06d}.jpg"
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        yield i+1,image


def gt_for(split,name):
    path = ROOT/"runs/b0"/split/"all"/f"gt/{name}/gt/gt.txt"
    grouped = {}
    for row in np.loadtxt(path,delimiter=",",ndmin=2):
        if row[6]==row[7]==1:
            grouped.setdefault(int(row[0]),[]).append(row)
    return grouped


def add_boxes(out,boxes,local,threshold):
    for i,(x,y,r,b,score,_) in enumerate(boxes[boxes[:,4]>=threshold]):
        out.append([local,i,x,y,r-x,b-y,score])


def metrics(mode,name,frames,gt,candidates,matches,ms):
    return dict(mode=mode,sequence=name,frames=frames,gt=gt,candidates=candidates,matches=matches,
                precision=100*matches/max(1,candidates),recall=100*matches/gt,
                f1=200*matches/(candidates+gt),detector_ms=ms)


def tune(detector,cfg):
    detail = []
    for name,n,first in windows("tune"):
        dets = {mode:[] for mode in MODES}
        times = dict.fromkeys(MODES,0.)
        for local,image in frames(name,n,first):
            if local==1:
                detector.variants(image,MODES)
            for mode,(boxes,elapsed) in detector.variants(image,MODES).items():
                add_boxes(dets[mode],boxes,local,cfg["tracker"]["track_high_thresh"])
                times[mode] += elapsed
        gt = gt_for("tune",name)
        denom = sum(map(len,gt.values()))
        rows = [metrics(mode,name,n,denom,len(dets[mode]),len(match(gt,dets[mode])),1000*times[mode]/n)
                for mode in MODES]
        detail.extend(rows)
        print(name,[(r["mode"],round(r["f1"],2)) for r in rows],flush=True)
    summary = []
    for mode in MODES:
        selected = [r for r in detail if r["mode"]==mode]
        n,gt,d,m = [sum(r[k] for r in selected) for k in ("frames","gt","candidates","matches")]
        ms = sum(r["detector_ms"]*r["frames"] for r in selected)/n
        summary.append(metrics(mode,"COMBINED",n,gt,d,m,ms))
    write(RESULT/"tune.csv",detail+summary)
    best = max(summary,key=lambda r:(r["f1"],r["recall"],-r["detector_ms"]))
    (RESULT/"locked.json").write_text(json.dumps({
        "mode":best["mode"],"selector":"Tune high-score candidate F1 at IoU 0.50",
        "weights_sha256":cfg["weights_sha256"],"settings":detector.options,
        "high_threshold":cfg["tracker"]["track_high_thresh"],"fusion_nms":.55,
        "tile_fraction":.60,"tile_border_px":4,
    },indent=2))
    print("LOCK",best,flush=True)


def write_tracks(stream,frame,tracks):
    for x,y,r,b,tid,score,*_ in tracks:
        stream.write(f"{frame},{int(tid)},{x:.4f},{y:.4f},{r-x:.4f},{b-y:.4f},{score:.6f},-1,-1,-1\n")


def test(detector,cfg):
    lock = json.loads((RESULT/"locked.json").read_text())
    if lock["weights_sha256"]!=cfg["weights_sha256"] or lock["settings"]!=detector.options:
        raise ValueError("Detector settings differ from Tune")
    mode = lock["mode"]
    if mode=="global640":
        print("Tune selected the existing detector. No challenger was evaluated on Test.",flush=True)
        return
    encoder = Encoder("cuda:0")
    lengths,coverage,hashes = {},[],{}
    for name,n,first in windows("test"):
        lengths[name] = n
        b0,p3 = tracker_for("B0"),tracker_for("P3")
        paths = [WORK/"trackers"/m/"data"/f"{name}.txt" for m in ("B0","P3")]
        raw = WORK/"detections"/f"{name}.jsonl"
        for path in (*paths,raw):
            path.parent.mkdir(parents=True,exist_ok=True)
        candidates,elapsed = [],0.
        with paths[0].open("w") as a, paths[1].open("w") as b, raw.open("w") as cache:
            for local,image in frames(name,n,first):
                det,t = detector.variants(image,(mode,))[mode]
                elapsed += t
                boxes = Boxes(det,image.shape[:2])
                cache.write(json.dumps({"frame":first+local-1,"xyxy_conf_cls":det.tolist()})+"\n")
                add_boxes(candidates,det,local,cfg["tracker"]["track_high_thresh"])
                write_tracks(a,local,b0.update(boxes,image))
                p3.features = encoder(image,boxes,cfg["tracker"]["track_high_thresh"])
                write_tracks(b,local,p3.update(boxes,image))
                if local%100==0:
                    print(name,local,n,flush=True)
        rel = Path(f"gt/{name}/gt/gt.txt")
        (WORK/rel).parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/"runs/b0/test/all"/rel,WORK/rel)
        gt = gt_for("test",name)
        frozen = ROOT/"runs/b0/test/all/detections"/(name+".jsonl")
        if digest(frozen)!=cfg["detections_sha256"][name]:
            raise ValueError(f"Reference detections changed: {name}")
        stock_window = [json.loads(line) for line in frozen.read_text().splitlines()]
        if [r["frame"] for r in stock_window] != list(range(first,first+n)):
            raise ValueError(f"Reference window mismatch: {name}")
        stock = []
        for local,record in enumerate(stock_window,1):
            arr = np.asarray(record["xyxy_conf_cls"],np.float32).reshape(-1,6)
            add_boxes(stock,arr,local,cfg["tracker"]["track_high_thresh"])
        denom = sum(map(len,gt.values()))
        coverage.append(metrics("global640",name,n,denom,len(stock),len(match(gt,stock)),""))
        coverage.append(metrics(mode,name,n,sum(map(len,gt.values())),len(candidates),
                                len(match(gt,candidates)),1000*elapsed/n))
        hashes[name] = digest(raw)
        print(name,coverage[-1],flush=True)
    write(RESULT/"test_candidates.csv",coverage)
    (RESULT/"test_manifest.json").write_text(json.dumps({
        "detector":lock, "lengths":lengths, "replacement_detections_sha256":hashes,
        "locked_p3_config_sha256":digest(ROOT/"results/association/test_inputs.json"),
        "locked_association_sha256":digest(ROOT/"results/association/locked.json"),
    },indent=2))
    rows = []
    for method in ("B0","P3"):
        arm = RESULT/method
        arm.mkdir(exist_ok=True)
        new = evaluate(WORK,lengths,method)
        write(arm/"metrics.csv",new)
        shutil.copytree(WORK/"evaluation"/method,arm/"trackeval",dirs_exist_ok=True)
        shutil.copytree(WORK/"trackers"/method/"data",arm/"tracks",dirs_exist_ok=True)
        with (ROOT/"results/association"/method/"metrics.csv").open(newline="") as stream:
            for old,row in zip(csv.DictReader(stream),new,strict=True):
                if old["sequence"]!=row["sequence"] or int(old["frames"])!=row["frames"]:
                    raise ValueError("Reference misalignment")
                for k in ("HOTA","IDF1","MOTA","IDSW","CLR_FP","CLR_FN"):
                    rows.append(dict(method=method,sequence=row["sequence"],metric=k,
                                     before=old[k],after=row[k],delta=round(row[k]-float(old[k]),4)))
    write(RESULT/"comparison.csv",rows)


def external(detector,cfg):
    """Evaluate detection only on a fixed stride of MOT20 frames with existing GT."""
    lock = json.loads((RESULT/"locked.json").read_text())
    if lock["weights_sha256"]!=cfg["weights_sha256"] or lock["settings"]!=detector.options:
        raise ValueError("Detector settings differ from Tune")
    mode = lock["mode"]
    if mode=="global640":
        return
    raw = ROOT/"data/raw/MOT20/train"
    expected = json.loads((ROOT/"results/mot20/cache_sha256.json").read_text())
    threshold = cfg["tracker"]["track_high_thresh"]
    rows = []
    for name,n in LENGTHS.items():
        chosen = set(range(1,n+1,20))
        gt = {}
        for row in np.loadtxt(raw/name/"gt/gt.txt",delimiter=",",ndmin=2):
            if row[6]==row[7]==1 and int(row[0]) in chosen:
                gt.setdefault(int(row[0]),[]).append(row)
        before,after,elapsed = [],[],0.
        for lo in range(1,n+1,100):
            path = CACHE/f"{name}_{lo:06}.npz"
            if digest(path)!=expected[path.name]:
                raise ValueError(f"MOT20 cache mismatch: {path}")
            with np.load(path) as archive:
                base, offsets = archive["boxes"],archive["offsets"]
            for t in range(lo,min(lo+100,n+1),20):
                i = t-lo
                add_boxes(before,base[offsets[i]:offsets[i+1]],t,threshold)
                image = cv2.imread(str(raw/name/"img1"/f"{t:06d}.jpg"))
                if image is None:
                    raise FileNotFoundError((name,t))
                if t==1:
                    detector.variants(image,(mode,))
                candidate,seconds = detector.variants(image,(mode,))[mode]
                add_boxes(after,candidate,t,threshold)
                elapsed += seconds
        total = sum(map(len,gt.values()))
        for key,dets,ms in (("global640",before,""),(mode,after,1000*elapsed/len(chosen))):
            rows.append(metrics(key,name,len(chosen),total,len(dets),len(match(gt,dets)),ms))
        print(name,rows[-2:],flush=True)
    for key in ("global640",mode):
        selected = [r for r in rows if r["mode"]==key]
        n,gt,d,m = [sum(r[k] for r in selected) for k in ("frames","gt","candidates","matches")]
        ms = "" if key=="global640" else sum(r["detector_ms"]*r["frames"] for r in selected)/n
        rows.append(metrics(key,"COMBINED",n,gt,d,m,ms))
    write(RESULT/"mot20_stride20.csv",rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("tune","test","external"))
    args = parser.parse_args()
    cv2.setNumThreads(2)
    RESULT.mkdir(parents=True,exist_ok=True)
    cfg = json.loads((ROOT/"results/association/test_inputs.json").read_text())
    {"tune":tune,"test":test,"external":external}[args.stage](Detector(cfg),cfg)
