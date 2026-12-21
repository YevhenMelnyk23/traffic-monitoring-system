import time
import uuid
from dataclasses import dataclass

import cv2
import numpy as np

from .detection import CLASSES, ONNXInferenceEngine
from .geometry import TrafficAnalysis
from .profiling import MetricsProfiler
from .tracking import MultiObjectTracker
from .video import VideoSource, source_id


@dataclass
class FrameResult:
    index: int
    time_s: float
    image: np.ndarray
    detections: list | None
    vehicles: list
    crossings: list


class VideoPipeline:
    def __init__(
        self, source, config, scene=None, telemetry=None, *, engine=None, identity=None
    ):
        self.config, self.scene, self.telemetry = config, scene, telemetry
        if scene and scene.source_id != (identity or source_id(source)):
            raise ValueError("Калібрування належить іншому джерелу відео")
        self.engine = engine if engine is not None else ONNXInferenceEngine(config)
        self.source = VideoSource(source)
        if scene and self.source.size != scene.size:
            self.close()
            raise ValueError("Розмір кадру не збігається з калібруванням")
        self.tracker = MultiObjectTracker(config)
        self.analysis = TrafficAnalysis(scene)
        self.profiler = MetricsProfiler()
        self.previous_time = None
        self.run_id = str(uuid.uuid4())

    def step(self):
        start = time.perf_counter_ns()
        packet = self.source.read()
        if packet is None:
            return None
        k, ts, frame = packet
        detect = k % (self.config.interval + 1) == 0
        detections = self.engine.infer(frame) if detect else None
        dt = (
            1.0
            if self.previous_time is None
            else max(1e-3, (ts - self.previous_time) * self.source.fps)
        )
        self.previous_time = ts
        tracks = self.tracker.step(detections, k, dt)
        vehicles, crossings = self.analysis.update(tracks, ts, k)
        if self.telemetry:
            for event in crossings:
                self.telemetry.emit("crossing", run_id=self.run_id, **event)
        self.profiler.record(start, detect)
        return FrameResult(k, ts, frame, detections, vehicles, crossings)

    def close(self):
        self.source.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def annotate(result, scene, max_width=None):
    h, w = result.image.shape[:2]
    scale = min(1.0, max_width / w) if max_width else 1.0
    img = (
        cv2.resize(
            result.image,
            (round(w * scale), round(h * scale)),
            interpolation=cv2.INTER_AREA,
        )
        if scale < 1
        else result.image.copy()
    )

    def points(values):
        return np.rint(np.asarray(values) * scale).astype(np.int32)

    if scene:
        for number, lane in enumerate(scene.lanes.values(), 1):
            cv2.polylines(img, [points(lane)], True, (210, 196, 65), 1, cv2.LINE_AA)
            bottom = points(lane).mean(axis=0).astype(int)
            cv2.putText(
                img,
                f"L{number}",
                tuple(bottom),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (42, 40, 21),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                img,
                f"L{number}",
                tuple(bottom),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (226, 230, 127),
                1,
                cv2.LINE_AA,
            )
        cv2.line(img, *points(scene.line), (50, 195, 245), 2, cv2.LINE_AA)
    for obj in result.vehicles:
        t = obj.track
        p, q = tuple(points(t.box[:2])), tuple(points(t.box[2:]))
        color = (130, 216, 248) if t.predicted else (165, 225, 113)
        cv2.rectangle(img, p, q, color, 2)
        cv2.polylines(img, [points(obj.trail)], False, color, 2, cv2.LINE_AA)
        label = f"#{t.id} {CLASSES[t.cls]}"
        if obj.speed is not None:
            label += f"  ~{obj.speed:.0f} km/h"
        x, y = max(1, p[0]), max(19, p[1])
        tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0]
        cv2.rectangle(img, (x, y - 19), (x + tw + 7, y), color, -1)
        cv2.putText(
            img,
            label,
            (x + 3, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (27, 35, 28),
            1,
            cv2.LINE_AA,
        )
    return img
