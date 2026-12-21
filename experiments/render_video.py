"""Encode a full annotated playback with original timestamps for a constant-rate MP4."""

import csv
import subprocess

import cv2

from src.common import read_json
from src.vision.geometry import Scene
from src.vision.pipeline import VideoPipeline, annotate


def render(source, calibration, cfg, limit, path):
    scene = Scene(read_json(calibration)) if calibration else None
    fields = [
        "frame",
        "video_s",
        "lane",
        "track_id",
        "class_id",
        "predicted",
        "speed_kmh",
    ]
    with (
        VideoPipeline(source, cfg, scene) as pipe,
        path.with_name("vehicle_events.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as events,
    ):
        writer = csv.DictWriter(events, fieldnames=fields)
        writer.writeheader()
        w, h = pipe.source.size
        target = min(1280, w)
        dims = f"{target}x{round(h * target / w)}"
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "bgr24",
            "-video_size",
            dims,
            "-framerate",
            str(pipe.source.fps),
            "-i",
            "pipe:0",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "fast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ffmpeg:
            try:
                for _ in range(limit):
                    result = pipe.step()
                    if result is None:
                        break
                    img = annotate(result, scene, max_width=target)
                    counts = "   ".join(
                        f"L{i}  {v}"
                        for i, v in enumerate(pipe.analysis.counts.values(), 1)
                    )
                    text = f"{result.time_s:05.2f} s    I={cfg.interval}    {counts}"
                    width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1)[0][
                        0
                    ]
                    cv2.rectangle(img, (12, 12), (width + 36, 47), (35, 45, 40), -1)
                    cv2.putText(
                        img,
                        text,
                        (23, 36),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (245, 248, 246),
                        1,
                        cv2.LINE_AA,
                    )
                    writer.writerows(result.crossings)
                    ffmpeg.stdin.write(img.tobytes())
            finally:
                ffmpeg.stdin.close()
            if ffmpeg.wait():
                raise RuntimeError("FFmpeg не зміг записати анотоване відео")
