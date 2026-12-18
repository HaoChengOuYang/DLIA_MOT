"""Causal image-plane motion from seven consecutive matched centers."""
from collections import deque
import numpy as np


class Motion:
    def __init__(self, fps=30):
        self.scale = 30 / fps  # per-frame constants below are defined at 30 fps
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
        k = self.scale
        if v < .005*k:
            candidate = "stop"
        elif u > .007*k and v > .007*k and before @ self.velocity < .819152 * u * v * self.height**2:
            candidate = "turn"
        elif v-u > max(.004*k, .25*u):
            candidate = "accel"
        elif u-v > max(.004*k, .25*u):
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
        return shift * min(1., .025*self.scale*self.height / max(1e-9, np.linalg.norm(shift)))

    def warp(self, H):
        """Map the stored history into the next frame's coordinates (2x3 camera-motion transform)."""
        A, t = H[:, :2], H[:, 2]
        s = float(np.linalg.norm(A[:, 0]))
        self.samples = deque([(*(A @ (x, y) + t), h * s) for x, y, h in self.samples], maxlen=7)
        if hasattr(self, "velocity"):
            self.velocity = A @ self.velocity
            self.acceleration = A @ self.acceleration
            self.height *= s
