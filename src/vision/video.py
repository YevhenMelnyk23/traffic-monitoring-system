import hashlib
import time
from pathlib import Path

import cv2
import numpy as np

from src.common import DATA, read_json


def source_id(source):
    if str(source).lower().startswith(("rtsp://", "rtsps://")):
        return "stream-" + hashlib.sha256(str(source).encode()).hexdigest()[:24]
    with Path(source).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class VideoSource:
    def __init__(self, uri):
        self.live = str(uri).lower().startswith(("rtsp://", "rtsps://"))
        if self.live:
            params = [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                4000,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                3000,
            ]
            self.cap = cv2.VideoCapture(str(uri), cv2.CAP_FFMPEG, params)
        else:
            self.cap = cv2.VideoCapture(
                str(uri), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2]
            )
        if not self.cap.isOpened():
            self.cap.release()
            raise ValueError("Не вдалося відкрити джерело відео")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = float(fps) if np.isfinite(fps) and 0.1 < fps < 1000 else 25.0
        self.size = (
            int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        frames = self.cap.get(cv2.CAP_PROP_FRAME_COUNT)
        self.frame_count = (
            int(frames)
            if not self.live and np.isfinite(frames) and frames > 0
            else None
        )
        self.frame, self.prev = -1, -1.0
        self.wall_start = time.monotonic()
        self.pts_offset = None

    def read(self):
        ok, image = self.cap.read()
        if not ok:
            if self.live:
                raise OSError("RTSP-потік перервався або перевищив час очікування")
            return None
        self.frame += 1
        pts = self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if self.live:
            wall = time.monotonic()
            if self.frame == 0:
                self.wall_start = wall
            if np.isfinite(pts) and pts >= 0 and self.pts_offset is None:
                self.pts_offset = pts - (wall - self.wall_start)
            camera = pts - self.pts_offset if self.pts_offset is not None else -1
            ts = (
                camera
                if np.isfinite(camera) and camera > self.prev
                else max(wall - self.wall_start, self.prev + 1e-6)
            )
        else:
            ts = (
                pts
                if np.isfinite(pts) and pts > self.prev and pts >= 0
                else max(self.frame / self.fps, self.prev + 1 / self.fps)
            )
        self.prev = ts
        return self.frame, ts, image

    def close(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


ROAD = DATA / "road" / "vehicle.mp4"
CONTROL = DATA / "control" / "traffic.mp4"
UA_DETRAC = DATA / "academic/ua_detrac/MVI_40905.avi"
BRNO = DATA / "academic/brno/session2_center.mp4"


def bundled_calibration(identity):
    for clip in (ROAD, CONTROL, BRNO):
        path = clip.with_name("calibration.json")
        if path.is_file() and read_json(path)["source_id"] == identity:
            return path
    return None


def bundled_truth(identity):
    scene = bundled_calibration(identity)
    if scene and scene.parent == CONTROL.parent:
        return scene.with_name("truth.csv")
    return None
