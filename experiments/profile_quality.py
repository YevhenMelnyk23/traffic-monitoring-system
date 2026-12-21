"""Collect detector outputs once per model/input, then replay the exact tracking pipeline."""

import argparse
import hashlib
import sys
from dataclasses import asdict
from itertools import groupby
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import CONFIG, MODELS, PC, read_json, write_json
from src.optimizer.config import PipelineConfig
from src.vision.detection import ONNXInferenceEngine
from src.vision.geometry import Scene, TrafficAnalysis
from src.vision.pipeline import FrameResult
from src.vision.tracking import MultiObjectTracker
from src.vision.video import (
    CONTROL,
    VideoSource,
    bundled_calibration,
    bundled_truth,
    source_id,
)
from experiments.evaluation import Evaluator, load_truth


def checksum(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def collect(source, calibration, truth_file, directory, frames):
    scene = Scene(read_json(calibration))
    if scene.source_id != source_id(source):
        raise ValueError("Джерело відео та калібрування не збігаються")
    truth = load_truth(truth_file)
    rows = []
    weights = {}
    for key, group in groupby(
        PipelineConfig.space(), key=lambda c: (c.arch, c.resolution, c.precision)
    ):
        configs = list(group)
        engine = ONNXInferenceEngine(configs[0])
        cache = []
        with VideoSource(source) as video:
            if video.size != scene.size:
                raise ValueError("Розмір кадру відрізняється від калібрування")
            fps = video.fps
            for _ in range(frames):
                packet = video.read()
                if packet is None:
                    break
                k, ts, image = packet
                cache.append((k, ts, engine.infer(image)))
        del engine
        if not cache:
            raise ValueError("Порожнє відео")
        arch, _, precision = key
        filename = f"{arch}-{precision.lower()}.onnx"
        weights[filename] = checksum(MODELS / filename)
        for cfg in configs:
            tracker, analytics, scores = (
                MultiObjectTracker(cfg),
                TrafficAnalysis(scene),
                Evaluator(truth),
            )
            prev = None
            for k, ts, all_dets in cache:
                dets = all_dets if k % (cfg.interval + 1) == 0 else None
                tracks = tracker.step(
                    dets, k, 1.0 if prev is None else max(1e-3, (ts - prev) * fps)
                )
                prev = ts
                vehicles, crossings = analytics.update(tracks, ts, k)
                scores.record(FrameResult(k, ts, None, dets, vehicles, crossings))
            quality = scores.summary()
            rows.append(
                dict(
                    config_id=cfg.key,
                    **asdict(cfg),
                    **quality,
                    frames=len(cache),
                    **{k + "_origin": PC for k, v in quality.items() if v is not None},
                )
            )
        print(f"{arch} {key[1]} {precision} · {len(cache)} кадрів", flush=True)
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        directory / "quality_control.csv", index=False, encoding="utf-8-sig"
    )
    write_json(
        directory / "quality_control_meta.json",
        dict(
            source_sha256=source_id(source),
            frames=len(cache),
            truth_sha256=checksum(truth_file),
            calibration_sha256=checksum(calibration),
            models=weights,
            origin=PC,
            method="CPUExecutionProvider. Детекції кешовані без зміни порядку або чисел. "
            "Для кожної конфігурації повторно виконано пропуски, трекінг, геометрію та зіставлення з еталоном.",
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, default=CONTROL)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--truth", type=Path)
    p.add_argument("--frames", type=int, default=96)
    p.add_argument("--out", type=Path, default=CONFIG)
    a = p.parse_args()
    identity = source_id(a.video)
    calibration = a.calibration or bundled_calibration(identity)
    truth = a.truth or bundled_truth(identity)
    if not calibration or not truth:
        p.error(
            "Для таблиці якості вкажіть калібрування та покадрову еталонну розмітку цього відео."
        )
    collect(a.video, calibration, truth, a.out, a.frames)
