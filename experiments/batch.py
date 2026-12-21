import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from src.common import ROOT


def run_one(source, cfg, frames, calibration=None, truth=None, service=None):
    """A fresh process per repeat keeps model loading and peak RSS independent."""
    files = {"source": source, "calibration": calibration, "truth": truth}
    args = []
    if service:
        cmd = [
            "docker",
            "compose",
            "run",
            "--rm",
            "--no-deps",
            "-T",
            "-e",
            "OPENBLAS_NUM_THREADS=1",
            "-e",
            "OMP_NUM_THREADS=1",
        ]
        for name, path in files.items():
            if path:
                target = f"/inputs/{name}{Path(path).suffix}"
                cmd += ["-v", f"{Path(path).resolve()}:{target}:ro"]
                args += [f"--{name}", target]
        cmd += [service, "python", "experiments/worker.py"]
    else:
        cmd = [sys.executable, str(ROOT / "experiments/worker.py")]
        for name, path in files.items():
            if path:
                args += [f"--{name}", str(Path(path).resolve())]
    cmd += [
        *args,
        "--result",
        "-",
        "--config",
        json.dumps(asdict(cfg)),
        "--frames",
        str(frames),
    ]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    run = subprocess.run(
        cmd,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if run.returncode:
        raise RuntimeError(run.stderr.strip()[-1800:] or "Процес вимірювання зупинився")
    return json.loads(run.stdout.strip().splitlines()[-1])
