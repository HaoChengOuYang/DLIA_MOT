"""Render all optimized MOT17 tracks directly from the evaluated MOT files."""
import configparser
import csv
import subprocess
from collections import defaultdict, deque
from contextlib import ExitStack
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path("results/association")
OUT = ROOT / "videos"
LABELS = dict(B0="ByteTrack", B1="Gated ReID", P1="Motion", P2="Protection", P3="Combined")
FF = imageio_ffmpeg.get_ffmpeg_exe()


def render():
    OUT.mkdir(exist_ok=True)
    cv2.setNumThreads(2)
    with ExitStack() as stack:
        writers = {}
        for method in LABELS:
            writers[method] = stack.enter_context(subprocess.Popen([
                FF, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", "1280x720", "-r", "30", "-i", "-", "-c:v", "libx264", "-threads", "2",
                "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", "-movflags",
                "+faststart", str(OUT / f"{method}.mp4")], stdin=subprocess.PIPE))
        for folder in sorted(Path("data/raw/MOT17/train").glob("*-FRCNN")):
            info = configparser.ConfigParser()
            info.read(folder/"seqinfo.ini")
            n, fps, w, h = [info["Sequence"].getint(k) for k in ("seqLength","frameRate","imWidth","imHeight")]
            scale = min(1280/w, 720/h)
            dx, dy = (1280-round(w*scale))//2, (720-round(h*scale))//2
            tracks = defaultdict(list)
            trails = defaultdict(lambda: deque(maxlen=24))
            for method in LABELS:
                for t, tid, x, y, bw, bh, *_ in np.loadtxt(ROOT/method/"tracks"/(folder.name+".txt"), delimiter=","):
                    tracks[method,int(t)].append((int(tid),round(x*scale)+dx,round(y*scale)+dy,
                                                  round((x+bw)*scale)+dx,round((y+bh)*scale)+dy))
            for t in range(1, n-n//2+1):
                frame = t+n//2
                raw = cv2.imread(str(folder / "img1" / f"{frame:06d}.jpg"))
                base = np.zeros((720,1280,3),np.uint8)
                base[dy:dy+round(h*scale),dx:dx+round(w*scale)] = cv2.resize(raw,(round(w*scale),round(h*scale)))
                for method, label in LABELS.items():
                    im = base.copy()
                    for tid,x,y,r,b in tracks[method,t]:
                        color = tuple(75+(tid*k)%180 for k in (47,83,129))
                        trail = trails[method,tid]
                        trail.append(((x+r)//2,b))
                        cv2.polylines(im,[np.int32(trail)],False,color,2,cv2.LINE_AA)
                        cv2.rectangle(im,(x,y),(r,b),color,2)
                        y = max(y,18)
                        cv2.rectangle(im,(x,y-18),(x+11*len(str(tid))+5,y),color,-1)
                        cv2.putText(im,str(tid),(x+2,y-3),0,.53,(0,0,0),1,cv2.LINE_AA)
                    cv2.rectangle(im,(0,0),(1280,38),(34,25,18),-1)
                    cv2.putText(im,method+"   /   "+label,(17,27),0,.78,(179,240,112),2,cv2.LINE_AA)
                    cv2.putText(im,f"{folder.name[:8]}   |   Frame {frame}   |   Tracks {len(tracks[method,t])}",
                                (730,26),0,.65,(245,245,245),1,cv2.LINE_AA)
                    for _ in range(round(t*30/fps)-round((t-1)*30/fps)):
                        writers[method].stdin.write(im.tobytes())
            print(folder.name, flush=True)
    if any(w.returncode for w in writers.values()):
        raise RuntimeError("Video encoding failed")


def combine():
    panel = np.full((360,640,3),(34,25,18),np.uint8)
    with (ROOT/"test.csv").open() as f:
        rows = list(csv.DictReader(f))
    cv2.putText(panel,"MOT17   /   Locked association",(20,42),0,1,(179,240,112),2,cv2.LINE_AA)
    keys = ["method","HOTA","IDF1","MOTA","IDSW"]
    for i, row in enumerate([dict(zip(keys,keys))]+rows):
        for x,k in zip([22,144,265,385,514],keys):
            v = row[k] if not i or k in ("method","IDSW") else f"{float(row[k]):.2f}"
            cv2.putText(panel,v,(x,95+46*i),0,.74,(245,245,245),2,cv2.LINE_AA)
    cv2.imwrite(str(OUT/"panel.png"),panel)
    cmd = [FF,"-loglevel","error","-y"]
    for m in LABELS:
        cmd.extend(["-threads","2","-i",str(OUT/f"{m}.mp4")])
    filters = "".join(f"[{i}:v]scale=640:360[v{i}];" for i in range(5))
    filters += "[v0][v1][v2]hstack=inputs=3[top];[v3][v4][5:v]hstack=inputs=3:shortest=1[bot];[top][bot]vstack=shortest=1[out]"
    subprocess.run(cmd+["-loop","1","-framerate","30","-i",str(OUT/"panel.png"),"-filter_complex",filters,
                        "-map","[out]","-c:v","libx264","-threads","5","-preset","veryfast","-crf","23",
                        "-pix_fmt","yuv420p","-movflags","+faststart",str(OUT/"all.mp4")],check=True)
    for path in OUT.glob("*.mp4"):
        cap = cv2.VideoCapture(str(path))
        count = 0
        while cap.grab():
            count += 1
            if count == 180 and path.stem == "all":
                cv2.imwrite(str(OUT/"preview.jpg"),cv2.resize(cap.retrieve()[1],(1200,450)))
        if count != 3213 or cap.get(5) != 30:
            raise ValueError((path,count))
        print(path,count)
        cap.release()


if __name__ == "__main__":
    render()
    combine()
