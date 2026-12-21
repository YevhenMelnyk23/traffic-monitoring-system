"""Run the camera in a session-owned process; the browser samples the latest result."""

import json
import os
import subprocess
import sys
import tempfile
import time
import weakref
from dataclasses import asdict
from pathlib import Path

from src.common import ROOT, read_json, write_json


def _dispose(process, directory, log_handle=None):
    path = Path(directory.name)
    try:
        if process.poll() is None:
            (path / "stop").touch()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
    finally:
        if log_handle is not None:
            try:
                log_handle.close()
            except OSError:
                pass
        directory.cleanup()


class LiveRun:
    def __init__(self, source, cfg, calibration, identity, limit):
        folder = tempfile.TemporaryDirectory(prefix="traffic-live-")
        self.root = Path(folder.name)
        (self.root / "heartbeat").touch()
        self.log_path = self.root / "worker.log"
        self._log_handle = self.log_path.open("wb")
        request = dict(
            source=str(source),
            config=asdict(cfg),
            calibration=calibration,
            identity=identity,
            limit=int(limit),
        )
        self.process = subprocess.Popen(
            [sys.executable, "-m", "src.vision.live", str(self.root)],
            cwd=ROOT,
            env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=self._log_handle,
        )
        self.cleanup = weakref.finalize(
            self, _dispose, self.process, folder, self._log_handle
        )
        try:
            self.process.stdin.write(json.dumps(request).encode("utf-8"))
            self.process.stdin.close()
        except OSError:
            self.cleanup()
            raise
        self.version = None

    def poll(self):
        (self.root / "heartbeat").touch()
        status_path, frame_path = self.root / "status.json", self.root / "frame.bin"
        # The worker publishes the last image before making completion visible.
        status = read_json(status_path) if status_path.exists() else None
        snap = None
        if frame_path.exists():
            version = frame_path.stat().st_mtime_ns
            if version != self.version or status:
                header, image = frame_path.read_bytes().split(b"\n", 1)
                snap = dict(json.loads(header), image=image)
                self.version = version
        if not status and self.process.poll() is not None:
            if status_path.exists():
                status = read_json(status_path)
            else:
                tail = (
                    self.log_path.read_text(encoding="utf-8", errors="replace").strip()[
                        -400:
                    ]
                    if self.log_path.is_file()
                    else ""
                )
                msg = "Процес відеоаналізу завершився передчасно."
                status = dict(state="error", message=f"{msg} {tail}".strip())
        # A just-completed process may have replaced the preview after our first read.
        if status and status["state"] == "done" and frame_path.is_file():
            header, image = frame_path.read_bytes().split(b"\n", 1)
            snap = dict(json.loads(header), image=image)
        return snap, status

    def stop(self):
        (self.root / "stop").touch()

    def close(self):
        self.cleanup()


def publish(root, pipe, frame, queue, elapsed_ms):
    import cv2
    from src.vision.detection import CLASSES_UK
    from src.vision.pipeline import annotate

    data = dict(
        frame=frame.index,
        ts=frame.time_s,
        cycle=pipe.profiler.elapsed_ms[-1],
        fps=(frame.index + 1) * 1000 / elapsed_ms,
        calls=pipe.profiler.detector_calls,
        detect=frame.detections is not None,
        config=pipe.config.key,
        run_id=pipe.run_id,
        counts=dict(pipe.analysis.counts) if pipe.scene else None,
        dropped=queue.dropped,
        pending=queue.buffer.qsize(),
        vehicles=[
            {
                "ID": v.track.id,
                "Клас": CLASSES_UK[v.track.cls],
                "Смуга": v.lane,
                "Швидкість, км/год": round(v.speed, 1) if v.speed is not None else None,
                "Стан": "Прогноз" if v.track.predicted else "Детекція",
            }
            for v in frame.vehicles
        ],
    )
    ok, buf = cv2.imencode(
        ".jpg",
        annotate(frame, pipe.scene, max_width=1280),
        [cv2.IMWRITE_JPEG_QUALITY, 84],
    )
    if not ok:
        raise ValueError("Не вдалося закодувати кадр")
    temp = root / "frame.tmp"
    with temp.open("wb") as handle:
        handle.write(json.dumps(data, ensure_ascii=False).encode("utf-8") + b"\n")
        handle.write(buf.tobytes())
    for attempt in range(5):
        try:
            os.replace(temp, root / "frame.bin")
            break
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.01)


def produce(root, request):
    from src.optimizer.config import PipelineConfig
    from src.telemetry.queue import TelemetryQueue
    from src.vision.geometry import Scene
    from src.vision.pipeline import VideoPipeline

    cfg = PipelineConfig(**request["config"])
    scene = Scene(request["calibration"]) if request["calibration"] else None
    q = TelemetryQueue()
    try:
        with VideoPipeline(
            request["source"], cfg, scene, q, identity=request["identity"]
        ) as pipe:
            limit = request["limit"]
            frame, elapsed_ms, next_preview = None, 0.0, 0.0
            reason = "Оброблено задану кількість кадрів."
            while pipe.source.frame + 1 < limit:
                if (root / "stop").exists() or time.time() - (
                    root / "heartbeat"
                ).stat().st_mtime > 90:
                    reason = "Аналіз зупинено."
                    break
                current = pipe.step()
                if current is None:
                    reason = "Відео оброблено повністю."
                    break
                frame = current
                elapsed_ms += pipe.profiler.elapsed_ms[-1]
                if time.monotonic() >= next_preview:
                    publish(root, pipe, frame, q, elapsed_ms)
                    next_preview = time.monotonic() + 0.18
            if frame is not None:
                publish(root, pipe, frame, q, elapsed_ms)
                if pipe.source.frame_count == frame.index + 1:
                    reason = "Відео оброблено повністю."
            elif reason != "Аналіз зупинено.":
                raise ValueError("Джерело не містить доступного кадру")
    finally:
        q.close()
    return reason


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    try:
        reason = produce(directory, json.loads(sys.stdin.buffer.read()))
        status = dict(state="done", message=reason)
    except Exception as exc:
        status = dict(state="error", message=str(exc))
    write_json(directory / "status.json", status)
