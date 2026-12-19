"""Render two matched visibility events with synchronized GT and five methods."""
import configparser
import csv
import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from eval_recovery import match, outcome
from robustness import METHODS, OUT, ROOT, person_gt, tracks_for

CASES = {"retained_id": ("MOT17-05-FRCNN",128,62,102),
         "changed_id": ("MOT17-05-FRCNN",89,354,362)}


def render(label, event):
    name, tid, before, after = (event[k] for k in ("sequence","gt_id","before_local","after_local"))
    tid, before, after = int(tid), int(before), int(after)
    data = Path("data/raw/MOT17/train") / name
    info = configparser.ConfigParser()
    info.read(data/"seqinfo.ini")
    seq = info["Sequence"]
    length, fps = seq.getint("seqLength"), seq.getint("frameRate")
    gt = person_gt(name)
    target = {t: row for t, rows in gt.items() for row in rows if int(row[1]) == tid}
    vis = {t: float(r[8]) for t,r in target.items()}
    indexes, links = {}, {}
    for m in METHODS:
        tracks = tracks_for(m,name)
        indexes[m] = {(int(row[0]),int(row[1])): row for row in tracks}
        links[m] = match(gt,tracks)
        if outcome(links[m],tid,vis,before,after) != event[m]:
            raise ValueError(f"Recovery label mismatch: {m}")
    start,end = max(1,before-fps), min(length-length//2,after+fps)
    out = OUT / (label+".mp4")
    ff = [imageio_ffmpeg.get_ffmpeg_exe(),"-loglevel","error","-y","-f","rawvideo","-pix_fmt",
          "bgr24","-s","1200x540","-r",str(fps),"-i","-","-c:v","libx264","-pix_fmt","yuv420p",
          "-crf","20","-movflags","+faststart",str(out)]
    with subprocess.Popen(ff,stdin=subprocess.PIPE) as process:
        for frame in range(start,end+1):
            source = frame+length//2
            path = data / "img1" / f"{source:06d}.jpg"
            image = cv2.imread(str(path))
            if image is None:
                raise FileNotFoundError(path)
            current = target.get(frame)
            nearest = current if current is not None else target[min(target, key=lambda t: abs(frame-t))]
            cx,cy = nearest[2:4] + nearest[4:6]/2
            height, width = image.shape[:2]
            scale = max(min(400/width,202/height), min(150/max(nearest[5],35), 2.4))
            left = ((400-width*scale)/2 if width*scale <= 400
                    else np.clip(200-cx*scale, 400-width*scale, 0))
            top = (138-height*scale/2 if height*scale <= 202
                   else np.clip(138-cy*scale, 239-height*scale, 37))
            transform = np.float32([[scale,0,left],[0,scale,top]])
            patch = cv2.warpAffine(image,transform,(400,270))
            panels = []
            for method in ("GT", *METHODS):
                panel = patch.copy()
                track_id = tid if current is not None and method == "GT" else (
                    links[method].get((frame,tid)) if method != "GT" else None)
                row = current if method == "GT" else indexes[method].get((frame,track_id))
                if row is not None:
                    x,y,w,h = row[2:6]
                    corners = transform @ np.array([[x,x+w],[y,y+h],[1,1]])
                    color = (83,223,133) if method == "GT" else (76,204,251)
                    cv2.rectangle(panel,tuple(corners[:,0].astype(int)),tuple(corners[:,1].astype(int)),color,2)
                cv2.rectangle(panel,(0,0),(399,37),(29,24,16),-1)
                cv2.putText(panel,f"{method}  /  ID {track_id if track_id is not None else '--'}",
                            (12,25),0,.7,(238,244,244),2,cv2.LINE_AA)
                cv2.rectangle(panel,(0,239),(399,269),(29,24,16),-1)
                foot = (f"{name[:8]}   source {source}   GT vis {vis.get(frame,float('nan')):.2f}"
                        if method == "GT" else "Event outcome: "+event[method].replace("_"," "))
                cv2.putText(panel,foot,(12,260),0,.54,(238,244,244),1,cv2.LINE_AA)
                panels.append(panel)
            canvas = np.vstack([np.hstack(panels[:3]),np.hstack(panels[3:])])
            process.stdin.write(canvas.tobytes())
            if frame == after:
                cv2.imwrite(str(OUT/(label+".jpg")),canvas)
    if process.returncode:
        raise RuntimeError(f"Video encoding failed: {out}")
    capture = cv2.VideoCapture(str(out))
    count = 0
    while capture.grab():
        count += 1
    capture.release()
    if count != end-start+1:
        raise ValueError(f"Frame count mismatch: {out}")
    return dict(case=label, **event, first_source_frame=start+length//2,
                last_source_frame=end+length//2, video_frames=count,fps=fps)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    with (ROOT/"visibility_events.csv").open(newline="") as stream:
        events = {(r["sequence"],int(r["gt_id"]),int(r["before_local"]),int(r["after_local"])):r
                  for r in csv.DictReader(stream)}
    outputs = [render(label,events[key]) for label,key in CASES.items()]
    with (OUT/"cases.csv").open("w",newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=outputs[0])
        writer.writeheader()
        writer.writerows(outputs)


if __name__ == "__main__":
    main()
