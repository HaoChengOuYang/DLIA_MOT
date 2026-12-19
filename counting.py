"""Line-crossing counting and movement-direction analysis for MOT tracks.

A virtual line is the segment A -> B in original image pixels. Each track is
represented by its bounding-box bottom centre ((x1 + x2) / 2, y2). The signed
side of a point is sign(cross(B - A, P - A)). With image y pointing down, a
left-to-right horizontal line has its positive side below the line. A
crossing from the negative to the positive side is IN; the reverse is OUT.
Reverse the order of A and B to swap the two directions.

Anti-jitter rules, applied identically to ground truth and to every tracker:

* hysteresis: points closer than ``margin`` pixels to the infinite line keep
  the previous confirmed side, so oscillation inside the band never counts;
  with ``margin_rel`` > 0 the band grows to ``margin_rel`` times the box
  height for large boxes, which absorbs box-size jitter near the camera;
* confirmation: a new side must be observed ``confirm`` consecutive times
  before a crossing is accepted;
* extent: the motion from the last confirmed point to the first point on the
  new side must intersect the finite segment (with ``extent_tol`` slack as a
  fraction of the segment length);
* optional ``once`` mode counts each track ID at most once per direction.

Track state is keyed by ID and persists across missing frames, so an ID that
disappears and reappears on the other side is counted, while a switch to a
new ID starts from an unknown side and is not counted until it has been
confirmed on one side and then crosses.
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

DIRECTIONS = ("E", "SE", "S", "SW", "W", "NW", "N", "NE")


@dataclass(frozen=True)
class Line:
    ax: float
    ay: float
    bx: float
    by: float
    name: str = "line"

    @classmethod
    def parse(cls, text, name="line"):
        values = [float(v) for v in str(text).replace(" ", "").split(",")]
        if len(values) != 4:
            raise ValueError("A line needs four numbers: x1,y1,x2,y2")
        line = cls(*values, name=name)
        if line.length == 0:
            raise ValueError("Line endpoints must differ")
        return line

    @property
    def length(self):
        return math.hypot(self.bx - self.ax, self.by - self.ay)

    def signed_distance(self, x, y):
        """Perpendicular signed distance in pixels; positive is the IN side."""
        dx, dy = self.bx - self.ax, self.by - self.ay
        return (dx * (y - self.ay) - dy * (x - self.ax)) / self.length

    def projection(self, x, y):
        """Position along the segment: 0 at A, 1 at B."""
        dx, dy = self.bx - self.ax, self.by - self.ay
        return ((x - self.ax) * dx + (y - self.ay) * dy) / (self.length ** 2)

    def crossing_point(self, p, q):
        """Intersection of the motion p -> q with the infinite line."""
        d0, d1 = self.signed_distance(*p), self.signed_distance(*q)
        if d0 == d1:
            return None
        t = d0 / (d0 - d1)
        return p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])

    def as_list(self):
        return [self.ax, self.ay, self.bx, self.by]


@dataclass
class _State:
    side: int = 0
    anchor: tuple | None = None
    pending: int = 0
    pending_count: int = 0
    pending_start: tuple | None = None
    counted: set = field(default_factory=set)


@dataclass(frozen=True)
class Event:
    frame: int
    track_id: int
    direction: str
    x: float
    y: float
    position: float


class LineCounter:
    """Streaming two-direction counter. Call ``update`` once per frame."""

    def __init__(self, line, margin=10.0, confirm=2, extent_tol=0.0, once=False, margin_rel=0.0):
        if margin < 0 or confirm < 1 or margin_rel < 0:
            raise ValueError("margins must be >= 0 and confirm >= 1")
        self.line, self.margin, self.confirm = line, float(margin), int(confirm)
        self.margin_rel = float(margin_rel)
        self.extent_tol, self.once = float(extent_tol), bool(once)
        self.states = defaultdict(_State)
        self.events = []
        self.counts = {"IN": 0, "OUT": 0}

    def update(self, frame, points):
        """``points`` maps track ID to (x, y) or (x, y, box_height). Returns new events."""
        new = []
        for tid, point in points.items():
            event = self._step(self.states[int(tid)], int(frame), int(tid), point)
            if event:
                new.append(event)
        self.events.extend(new)
        return new

    def _step(self, st, frame, tid, point):
        height = point[2] if len(point) > 2 else 0.0
        point = (float(point[0]), float(point[1]))
        d = self.line.signed_distance(*point)
        if abs(d) <= max(self.margin, self.margin_rel * height):
            st.pending, st.pending_count, st.pending_start = 0, 0, None
            return None
        side = 1 if d > 0 else -1
        if st.side == 0:
            st.side, st.anchor = side, point
            return None
        if side == st.side:
            st.anchor = point
            st.pending, st.pending_count, st.pending_start = 0, 0, None
            return None
        if side != st.pending:
            st.pending, st.pending_count, st.pending_start = side, 0, (frame, point)
        st.pending_count += 1
        if st.pending_count < self.confirm:
            return None
        start_frame, start_point = st.pending_start
        anchor = st.anchor
        st.side, st.anchor = side, point
        st.pending, st.pending_count, st.pending_start = 0, 0, None
        cross = self.line.crossing_point(anchor, start_point)
        if cross is None:
            return None
        u = self.line.projection(*cross)
        if u < -self.extent_tol or u > 1 + self.extent_tol:
            return None
        direction = "IN" if side > 0 else "OUT"
        if self.once and direction in st.counted:
            return None
        st.counted.add(direction)
        self.counts[direction] += 1
        return Event(start_frame, tid, direction, float(cross[0]), float(cross[1]), float(u))


def bottom_centre(x, y, w, h):
    return (x + w / 2.0, y + h)


def load_mot(path, gt=False):
    """Return {frame: {id: (x, y, w, h)}} from a MOT text file.

    For ground truth only rows with consider flag 1 and class 1 (pedestrian)
    are kept, which matches the TrackEval MOT17 pedestrian class.
    """
    data = np.loadtxt(path, delimiter=",", ndmin=2)
    frames = defaultdict(dict)
    for row in data:
        if gt and (int(row[6]) != 1 or int(row[7]) != 1):
            continue
        frames[int(row[0])][int(row[1])] = tuple(float(v) for v in row[2:6])
    return dict(frames)


def count_frames(frames, line, length=None, **params):
    """Run a counter over {frame: {id: box}} and return it."""
    counter = LineCounter(line, **params)
    last = length or (max(frames) if frames else 0)
    for t in range(1, last + 1):
        boxes = frames.get(t, {})
        counter.update(t, {tid: (*bottom_centre(*b), b[3]) for tid, b in boxes.items()})
    return counter


def match_events(pred, truth, frame_tol, dist_tol):
    """One-to-one matching of crossing events with the same direction.

    Two events can match when their frames differ by at most ``frame_tol``
    and their crossing points are at most ``dist_tol`` pixels apart. The
    Hungarian algorithm minimises the normalised time plus distance cost.
    Returns (matched pairs, unmatched predicted, unmatched truth).
    """
    from scipy.optimize import linear_sum_assignment

    pairs, used_p, used_t = [], set(), set()
    for direction in ("IN", "OUT"):
        p_idx = [i for i, e in enumerate(pred) if e.direction == direction]
        t_idx = [j for j, e in enumerate(truth) if e.direction == direction]
        if not p_idx or not t_idx:
            continue
        cost = np.full((len(p_idx), len(t_idx)), 1e6)
        for a, i in enumerate(p_idx):
            for b, j in enumerate(t_idx):
                dt = abs(pred[i].frame - truth[j].frame)
                dd = math.hypot(pred[i].x - truth[j].x, pred[i].y - truth[j].y)
                if dt <= frame_tol and dd <= dist_tol:
                    cost[a, b] = dt / max(frame_tol, 1) + dd / max(dist_tol, 1)
        rows, cols = linear_sum_assignment(cost)
        for a, b in zip(rows, cols):
            if cost[a, b] < 1e6:
                pairs.append((p_idx[a], t_idx[b]))
                used_p.add(p_idx[a])
                used_t.add(t_idx[b])
    return pairs, [i for i in range(len(pred)) if i not in used_p], [j for j in range(len(truth)) if j not in used_t]


def direction_label(dx, dy, speed, min_speed):
    """Eight-way compass label in image space (N is up) or STOP."""
    if speed < min_speed:
        return "STOP"
    angle = math.degrees(math.atan2(dy, dx)) % 360
    return DIRECTIONS[int(((angle + 22.5) % 360) // 45)]


class MotionAnalyzer:
    """Per-track velocity over a fixed window of bottom-centre positions.

    Speed is normalised by box height so it is comparable across depths:
    a pedestrian is STOP when it moves less than ``min_speed`` box heights
    per second over the window.
    """

    def __init__(self, fps, window_s=0.5, min_speed=0.15):
        self.window = max(2, round(fps * window_s))
        self.fps, self.min_speed = fps, min_speed
        self.history = defaultdict(dict)

    def update(self, frame, boxes):
        out = {}
        for tid, (x, y, w, h) in boxes.items():
            hist = self.history[tid]
            hist[frame] = bottom_centre(x, y, w, h)
            for old in [f for f in hist if f < frame - self.window]:
                del hist[old]
            first = min(hist)
            if first == frame:
                out[tid] = None
                continue
            (x0, y0), (x1, y1) = hist[first], hist[frame]
            dt = (frame - first) / self.fps
            vx, vy = (x1 - x0) / dt, (y1 - y0) / dt
            speed = math.hypot(vx, vy) / max(h, 1.0)
            out[tid] = (vx, vy, direction_label(vx, vy, speed, self.min_speed))
        return out
