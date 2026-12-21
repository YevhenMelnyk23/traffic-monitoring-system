"""A single clean process for one CPU measurement. Used by CLI, UI and Docker."""

import argparse
import os
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.evaluation import Evaluator, load_truth
from src.common import PC, read_json, write_json
from src.optimizer.config import PipelineConfig
from src.vision.detection import ONNXInferenceEngine
from src.vision.geometry import Scene
from src.vision.pipeline import VideoPipeline
from src.vision.video import VideoSource


def cgroup_value(name):
    try:
        return (Path("/sys/fs/cgroup") / name).read_text().strip()
    except OSError:
        return None


def measure(source, cfg, frames, calibration=None, truth=None):
    scene = Scene(read_json(calibration)) if calibration else None
    evaluator = Evaluator(load_truth(truth))
    engine = ONNXInferenceEngine(cfg)
    with VideoSource(source) as source_reader:
        first = source_reader.read()
        if first is None:
            raise ValueError("Джерело не містить кадрів")
        for _ in range(3):
            engine.infer(first[2])
    with VideoPipeline(source, cfg, scene, engine=engine) as pipeline:
        for _ in range(frames):
            result = pipeline.step()
            if result is None:
                break
            evaluator.record(result)
        if not pipeline.profiler.elapsed_ms:
            raise ValueError("Не вдалося обробити жодного кадру")
        stats = pipeline.profiler.summary() | evaluator.summary()
        stats["crossings"] = sum(pipeline.analysis.counts.values()) if scene else None
        stats["lane_counts"] = dict(pipeline.analysis.counts) if scene else None
        for key in list(stats):
            stats[key + "_origin"] = PC if stats[key] is not None else None
    return dict(
        **asdict(cfg),
        config_id=cfg.key,
        **stats,
        cpu_max=cgroup_value("cpu.max"),
        memory_max=cgroup_value("memory.max"),
        profile=os.getenv("TRAFFIC_PROFILE", "ПК"),
        threads=int(os.getenv("TRAFFIC_THREADS", "2")),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument(
        "--config", required=True, help="JSON object with PipelineConfig fields"
    )
    p.add_argument("--frames", type=int, required=True)
    p.add_argument("--result", required=True)
    p.add_argument("--calibration")
    p.add_argument("--truth")
    args = p.parse_args()
    import json

    cfg = PipelineConfig(**json.loads(args.config))
    result = measure(args.source, cfg, args.frames, args.calibration, args.truth)
    if args.result == "-":
        print(json.dumps(result, allow_nan=False))
    else:
        write_json(args.result, result)


if __name__ == "__main__":
    main()
