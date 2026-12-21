"""CPU implementations of the BYTE two-pass and observation-centric SORT association rules."""

from collections import deque
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .detection import ious


def measurement(box):
    return np.r_[(box[:2] + box[2:]) / 2, box[2:] - box[:2]]


class BoxKalman:
    def __init__(self, box):
        self.x = np.r_[measurement(box), np.zeros(4)]
        self.p = np.diag([12.0] * 4 + [100.0] * 4)

    def predict(self, dt):
        f = np.eye(8)
        f[:4, 4:] = np.eye(4) * dt
        self.x = f @ self.x
        self.p = f @ self.p @ f.T + np.diag([0.5] * 4 + [0.2] * 4) * dt
        self.x[2:4] = np.maximum(1, self.x[2:4])

    def update(self, z):
        r = np.diag([2.0, 2.0, 4.0, 4.0])
        gain = np.linalg.solve(self.p[:4, :4] + r, self.p[:4, :]).T
        self.x += gain @ (z - self.x[:4])
        self.p -= gain @ self.p[:4, :]
        self.p = (self.p + self.p.T) / 2

    @property
    def box(self):
        center, wh = self.x[:2], np.maximum(1, self.x[2:4])
        return np.r_[center - wh / 2, center + wh / 2]


class Track:
    def __init__(self, number, det, frame, clock):
        self.id, self.cls, self.score = number, det.cls, det.score
        self.kf = BoxKalman(det.box)
        self.observations = deque([(frame, det.box.copy())], maxlen=6)
        self.snapshot = self.kf.x.copy(), self.kf.p.copy()
        self.observed_at = clock
        self.lost = False

    def observe(self, det, frame, clock, oc_sort):
        last_frame, last_box = self.observations[-1]
        if oc_sort and self.lost and frame - last_frame > 1:
            # ORU: replay virtual observations from the last posterior after an occlusion.
            self.kf.x, self.kf.p = (v.copy() for v in self.snapshot)
            gap = frame - last_frame
            dt = (clock - self.observed_at) / gap
            start, end = measurement(last_box), measurement(det.box)
            for step in range(1, gap):
                self.kf.predict(dt)
                self.kf.update(start + (end - start) * step / gap)
            self.kf.predict(dt)
        self.kf.update(measurement(det.box))
        self.snapshot = self.kf.x.copy(), self.kf.p.copy()
        self.observations.append((frame, det.box.copy()))
        self.observed_at, self.score, self.lost = clock, det.score, False


def associate(tracks, detections, gate, *, momentum=False, last_boxes=False):
    if not tracks or not detections:
        return [], list(tracks), list(detections)
    boxes = [t.observations[-1][1] if last_boxes else t.kf.box for t in tracks]
    overlaps = ious(boxes, [d.box for d in detections])
    valid = (overlaps >= gate) & np.equal.outer(
        [t.cls for t in tracks], [d.cls for d in detections]
    )
    score = overlaps.copy()
    if momentum:
        centers = np.array([measurement(d.box)[:2] for d in detections])
        for i, track in enumerate(tracks):
            if len(track.observations) < 2:
                continue
            old = measurement(track.observations[max(-len(track.observations), -3)][1])[
                :2
            ]
            latest = measurement(track.observations[-1][1])[:2]
            velocity = latest - old
            candidates = centers - latest
            norm = np.linalg.norm(candidates, axis=1) * np.linalg.norm(velocity)
            cosine = np.divide(
                candidates @ velocity, norm, out=np.zeros(len(norm)), where=norm > 1e-9
            )
            score[i] += 0.20 * (0.5 - np.arccos(np.clip(cosine, -1, 1)) / np.pi)
    # Prefer maximum valid cardinality before the sum of matching scores.
    rs, cs = linear_sum_assignment(np.where(valid, -(len(tracks) + score), 1e6))
    pairs = [(r, c) for r, c in zip(rs, cs) if valid[r, c]]
    used_t = {r for r, _ in pairs}
    used_d = {c for _, c in pairs}
    return (
        [(tracks[r], detections[c]) for r, c in pairs],
        [t for i, t in enumerate(tracks) if i not in used_t],
        [d for i, d in enumerate(detections) if i not in used_d],
    )


@dataclass
class TrackedObject:
    id: int
    cls: int
    box: np.ndarray
    predicted: bool
    score: float


class MultiObjectTracker:
    def __init__(self, config, max_age=30):
        self.config, self.max_age = config, max_age
        self.tracks = []
        self.next_id = 1
        self.clock = 0.0

    def step(self, detections, frame, dt_frames=1.0):
        """None means intentionally skipped inference. [] means an observed miss."""
        self.clock += dt_frames
        self.tracks = [
            t for t in self.tracks if frame - t.observations[-1][0] <= self.max_age
        ]
        for t in self.tracks:
            t.kf.predict(dt_frames)
        if detections is not None:
            high = [d for d in detections if d.score >= self.config.threshold]
            low = [d for d in detections if 0.10 <= d.score < self.config.threshold]
            oc = self.config.tracker == "OC-SORT"
            pairs, unmatched, remaining = associate(
                self.tracks, high, 0.25, momentum=oc
            )
            if oc:
                recovered, _, remaining = associate(
                    unmatched, remaining, 0.25, last_boxes=True
                )
            else:
                recovered, _, _ = associate(
                    [t for t in unmatched if not t.lost], low, 0.30
                )
            for t in unmatched:
                if all(t is not matched for matched, _ in recovered):
                    t.lost = True
            for t, d in pairs + recovered:
                t.observe(d, frame, self.clock, oc)
            for d in remaining:
                self.tracks.append(Track(self.next_id, d, frame, self.clock))
                self.next_id += 1
        return [
            TrackedObject(t.id, t.cls, t.kf.box, detections is None, t.score)
            for t in self.tracks
            if not t.lost
        ]
