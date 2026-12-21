"""Shared paths and atomic persistence for the local stand."""

import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs"
DATA = ROOT / "data"
MODELS = ROOT / "models"
OUTPUT = ROOT / "outputs"
RUNTIME = ROOT / "runtime"
PC = "вимірювання на ПК"
EXTERNAL = "зовнішній бенчмарк Jetson / RPi 5"
ESTIMATE = "розрахункова оцінка"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", dir=path.parent, delete=False, encoding="utf-8"
        ) as f:
            tmp = Path(f.name)
            json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
        if path.exists():
            tmp.chmod(path.stat().st_mode & 0o777)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
