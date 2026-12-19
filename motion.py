"""Causal image-plane motion from seven consecutive matched centers."""
from collections import deque
import numpy as np


class Motion:
    def __init__(self):
        self.samples = deque(maxlen=7)
        self.previous = self.state = "warmup"
        self.frame = None

    def observe(self, frame, center, height):
        if self.frame != frame - 1:
            self.samples.clear()
            self.previous = self.state = "warmup"
        self.frame = frame
        self.samples.append((*center, height))
        if len(self.samples) < 7:
            return
        data = np.array(self.samples, dtype=float)
        self.height = max(1., np.median(data[:, 2]))
        # Mean velocities over adjacent three-frame windows.
        before, self.velocity = np.diff(data[::3, :2], axis=0) / 3
        self.acceleration = (self.velocity - before) / 3
        u, v = np.linalg.norm([before, self.velocity], axis=1) / self.height
        if v < .005:
            candidate = "stop"
        elif u > .007 and v > .007 and before @ self.velocity < .819152 * u * v * self.height**2:
            candidate = "turn"
        elif v-u > max(.004, .25*u):
            candidate = "accel"
        elif u-v > max(.004, .25*u):
            candidate = "decel"
        else:
            candidate = "move"
        if candidate == self.previous:
            self.state = candidate
        elif self.state == "warmup" or candidate != self.state:
            self.state = "move"
        self.previous = candidate

    def offset(self, frame, kf_velocity):
        if self.frame != frame-1 or self.state in ("warmup", "move"):
            return np.zeros(2)
        target = self.velocity
        if self.state == "stop":
            target = np.zeros(2)
        elif self.state in ("accel", "decel"):
            target = self.velocity + self.acceleration
            if target @ self.velocity < 0:
                target = np.zeros(2)
        shift = .6 * (target - kf_velocity)
        return shift * min(1., .025*self.height / max(1e-9, np.linalg.norm(shift)))
