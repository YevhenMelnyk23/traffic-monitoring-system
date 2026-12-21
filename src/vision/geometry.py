from collections import Counter, deque
from dataclasses import dataclass

import cv2
import numpy as np


def _normalize(points):
    mean = points.mean(axis=0)
    radius = np.linalg.norm(points - mean, axis=1).mean()
    if radius < 1e-10:
        raise ValueError("Опорні точки мають бути різними")
    s = np.sqrt(2) / radius
    t = np.array([[s, 0, -s * mean[0]], [0, s, -s * mean[1]], [0, 0, 1]])
    return (points - mean) * s, t


class HomographyEstimator:
    def __init__(self, image_points, world_points):
        src, dst = np.asarray(image_points, float), np.asarray(world_points, float)
        if (
            src.shape != dst.shape
            or src.ndim != 2
            or src.shape[1] != 2
            or len(src) < 4
            or not np.isfinite(src).all()
            or not np.isfinite(dst).all()
        ):
            raise ValueError("Для DLT потрібні щонайменше чотири пари скінченних точок")
        a, ta = _normalize(src)
        b, tb = _normalize(dst)
        rows = []
        for (x, y), (u, v) in zip(a, b):
            rows.extend(
                [
                    [-x, -y, -1, 0, 0, 0, u * x, u * y, u],
                    [0, 0, 0, -x, -y, -1, v * x, v * y, v],
                ]
            )
        if np.linalg.matrix_rank(rows) < 8:
            raise ValueError("Вироджене розташування опорних точок")
        _, _, vt = np.linalg.svd(rows, full_matrices=True)
        h = np.linalg.solve(tb, vt[-1].reshape(3, 3)) @ ta
        if np.linalg.matrix_rank(h) < 3:
            raise ValueError("Гомографія має неповний ранг")
        self.H = h / (h[2, 2] if abs(h[2, 2]) > 1e-10 else np.linalg.norm(h))

    def project(self, xy):
        p = self.H @ np.r_[xy, 1]
        if abs(p[2]) < 1e-9:
            return None
        return p[:2] / p[2]


def cross(a, b):
    return float(a[0] * b[1] - a[1] * b[0])


def intersection(a, b, c, d):
    ab, cd = b - a, d - c
    divisor = cross(ab, cd)
    if abs(divisor) < 1e-9:
        return None
    t, u = cross(c - a, cd) / divisor, cross(c - a, ab) / divisor
    return a + t * ab if 0 <= t <= 1 and 0 <= u <= 1 else None


class Scene:
    def __init__(self, data):
        self.size = tuple(data["frame_size"])
        self.source_id = data["source_id"]
        self.restrict_speed = bool(data.get("restrict_speed_to_lanes", False))
        w, h = self.size

        def pixels(values, minimum):
            arr = np.asarray(values, dtype=float)
            if (
                arr.ndim != 2
                or arr.shape[1] != 2
                or len(arr) < minimum
                or not np.isfinite(arr).all()
                or (arr < 0).any()
                or (arr > [w - 1, h - 1]).any()
                or len(np.unique(arr, axis=0)) != len(arr)
            ):
                raise ValueError(
                    "Перевірте кількість, унікальність і координати точок на кадрі"
                )
            return arr

        self.homography = HomographyEstimator(
            pixels(data["image_points"], 4), data["world_points_m"]
        )
        self.line = pixels(data["line"], 2)
        if len(self.line) != 2:
            raise ValueError("Лінія підрахунку потребує двох кінців")
        self.lanes = {}
        for lane in data["lanes"]:
            name = str(lane["name"]).strip()
            if not name or name in self.lanes:
                raise ValueError("Назви смуг мають бути непорожніми й різними")
            poly = pixels(lane["points"], 3).astype(np.float32)
            edges = list(zip(poly, np.roll(poly, -1, axis=0)))
            for i, (a, b) in enumerate(edges):
                for j in range(i + 2, len(edges)):
                    if (i, j) != (0, len(edges) - 1) and intersection(
                        a, b, *edges[j]
                    ) is not None:
                        raise ValueError("Полігон смуги перетинає сам себе")
            if cv2.contourArea(poly) < 1:
                raise ValueError("Полігон смуги має нульову площу")
            self.lanes[name] = poly
        if not self.lanes:
            raise ValueError("Позначте хоча б одну смугу руху")

    def lane_at(self, point):
        return next(
            (
                name
                for name, poly in self.lanes.items()
                if cv2.pointPolygonTest(poly, tuple(map(float, point)), False) >= 0
            ),
            None,
        )


@dataclass
class Vehicle:
    track: object
    foot: np.ndarray
    speed: float | None
    lane: str | None
    trail: list


class TrafficAnalysis:
    def __init__(self, scene, speed_window=6, max_speed_kmh=200.0):
        self.scene = scene
        self.speed_window = max(2, int(speed_window))
        self.max_speed_kmh = max_speed_kmh
        self.previous = {}
        self.history = {}
        self.trails = {}
        self.side_points = {}
        self.counted = set()
        self.counts = Counter({name: 0 for name in scene.lanes} if scene else {})

    def update(self, tracks, time_s, frame):
        vehicles, crossings = [], []
        for t in tracks:
            x1, _, x2, y2 = t.box
            foot = np.array([(x1 + x2) / 2, y2])
            lane = self.scene.lane_at(foot) if self.scene else None
            world = (
                self.scene.homography.project(foot)
                if self.scene and (lane or not self.scene.restrict_speed)
                else None
            )
            prev = self.previous.get(t.id)
            hist = self.history.setdefault(t.id, deque(maxlen=self.speed_window))
            if prev and time_s - prev[0] > 0.5:
                hist.clear()
            if world is not None:
                hist.append((time_s, frame, world))
            speed = None
            if world is not None and len(hist) >= 2:
                t0, _, w0 = hist[0]
                dt = time_s - t0
                if 0 < dt <= 0.8:
                    candidate = float(3.6 * np.linalg.norm(world - w0) / dt)
                    if self.max_speed_kmh is None or candidate <= self.max_speed_kmh:
                        speed = candidate
            if self.scene:
                a, b = self.scene.line
                side = np.sign(cross(b - a, foot - a))
                last = self.side_points.get(t.id)
                if side and last and last[0] != side and t.id not in self.counted:
                    p = intersection(last[1], foot, a, b)
                    crossing_lane = self.scene.lane_at(p) if p is not None else None
                    if crossing_lane:
                        self.counted.add(t.id)
                        self.counts[crossing_lane] += 1
                        crossings.append(
                            dict(
                                track_id=t.id,
                                class_id=t.cls,
                                lane=crossing_lane,
                                frame=frame,
                                video_s=time_s,
                                speed_kmh=speed,
                                predicted=t.predicted,
                            )
                        )
                if side:
                    self.side_points[t.id] = (side, foot)
            self.previous[t.id] = time_s, frame, world
            trail = self.trails.setdefault(t.id, deque(maxlen=48))
            trail.append(tuple(foot.astype(int)))
            vehicles.append(Vehicle(t, foot, speed, lane, list(trail)))
        for tid in [i for i, (_, k, _) in self.previous.items() if frame - k > 60]:
            self.previous.pop(tid)
            self.history.pop(tid, None)
            self.trails.pop(tid, None)
            self.side_points.pop(tid, None)
            self.counted.discard(tid)
        return vehicles, crossings
