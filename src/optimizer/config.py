from dataclasses import asdict, dataclass
from itertools import product

from src.common import CONFIG, read_json, write_json

ARCHS = ("yolov8n", "yolov8s", "yolov10n")
SIZES = (320, 512, 640)
PRECISIONS = ("FP32", "INT8")
TRACKERS = ("ByteTrack", "OC-SORT")
THRESHOLDS = (0.45, 0.55, 0.65)
PLATFORMS = ("Jetson Orin Nano 8GB", "RPi 5 + Hailo-8L")


@dataclass(frozen=True)
class PipelineConfig:
    arch: str = "yolov8n"
    resolution: int = 512
    precision: str = "FP32"
    interval: int = 0
    tracker: str = "ByteTrack"
    threshold: float = 0.55

    def __post_init__(self):
        if (
            self.arch not in ARCHS
            or self.resolution not in SIZES
            or self.precision not in PRECISIONS
            or self.interval not in (0, 1, 2)
            or self.tracker not in TRACKERS
            or self.threshold not in THRESHOLDS
        ):
            raise ValueError("Невідома конфігурація конвеєра")

    @property
    def key(self):
        return f"{self.arch}/{self.resolution}/{self.precision}/I{self.interval}/{self.tracker}/{self.threshold:.2f}"

    @property
    def tau_track(self):
        return self.tracker, self.threshold

    @classmethod
    def space(cls):
        return [
            cls(*v)
            for v in product(ARCHS, SIZES, PRECISIONS, (0, 1, 2), TRACKERS, THRESHOLDS)
        ]

    @classmethod
    def load(cls, path=CONFIG / "config.json"):
        return cls(**read_json(path)["pipeline"])

    def save(self, path=CONFIG / "config.json", **metadata):
        write_json(path, {"schema": 1, "pipeline": asdict(self), **metadata})


@dataclass(frozen=True)
class Limits:
    cycle_ms: float = 33.3
    ram_mib: float = 4096
    power_w: float = 15.0
    map50: float = 0.85
    mape_v: float = 0.05

    def accepts(self, metrics):
        return (
            metrics["cycle_ms"] <= self.cycle_ms
            and metrics["ram_mib"] <= self.ram_mib
            and metrics["power_w"] <= self.power_w
            and metrics["map50"] >= self.map50
            and metrics["mape_v"] <= self.mape_v
        )


def compatible(platform, config):
    if platform == PLATFORMS[0]:
        return True
    if platform == PLATFORMS[1]:
        # Exactly the precompiled HEFs covered by our Hailo-8L deployment profile.
        return (
            config.precision == "INT8"
            and config.arch in ARCHS[:2]
            and config.resolution == 640
        )
    raise ValueError(f"Невідома платформа {platform}")
