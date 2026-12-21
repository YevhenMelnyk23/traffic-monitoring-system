"""Regenerate the annotated, planar control sequence from the two bundled COCO cutouts."""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import DATA, write_json
from src.vision.video import source_id


def generate():
    dest = DATA / "control"
    rng = np.random.default_rng(21)
    width, height, fps, scale = 896, 432, 25, 0.035
    base = np.full((height, width, 3), (72, 77, 78), np.uint8)
    noise = rng.normal(0, 2, (height, width, 1))
    base = np.clip(base.astype(float) + noise, 0, 255).astype(np.uint8)
    for y in (51, 374):
        cv2.line(base, (0, y), (width - 1, y), (200, 207, 203), 3)
    for x in range(-16, width, 95):
        cv2.line(base, (x, 215), (x + 47, 215), (174, 188, 191), 3)
    cars = []
    for name, w, start, dx, bottom in (
        ("wagon", 182, 15, 7, 168),
        ("sedan", 170, 718, -7.5, 321),
    ):
        im = cv2.imread(str(dest / f"{name}.png"), cv2.IMREAD_UNCHANGED)
        im = cv2.resize(
            im, (w, round(w * im.shape[0] / im.shape[1])), interpolation=cv2.INTER_AREA
        )
        cars.append((im, start, dx, bottom))
    video = dest / "traffic.mp4"
    out = cv2.VideoWriter(
        str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not out.isOpened():
        raise RuntimeError("OpenCV не відкрив кодек MPEG-4")
    try:
        with (dest / "truth.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(
                ("frame", "track_id", "class_id", "x1", "y1", "x2", "y2", "speed_kmh")
            )
            for k in range(96):
                frame = base.copy()
                for i, (im, start, dx, bottom) in enumerate(cars, 1):
                    h, w = im.shape[:2]
                    x, y = round(start + dx * k), bottom - h
                    roi = frame[y:bottom, x : x + w]
                    alpha = im[:, :, 3:4].astype(float) / 255
                    roi[:] = np.rint(roi * (1 - alpha) + im[:, :, :3] * alpha).astype(
                        np.uint8
                    )
                    writer.writerow(
                        (
                            k,
                            i,
                            2,
                            x,
                            y,
                            x + w,
                            bottom,
                            round(abs(dx) * fps * scale * 3.6, 4),
                        )
                    )
                out.write(frame)
    finally:
        out.release()
    points = [[0, 0], [895, 0], [895, 431], [0, 431]]
    scene = dict(
        schema=1,
        source_id=source_id(video),
        frame_size=[width, height],
        image_points=points,
        world_points_m=[[round(x * scale, 4), round(y * scale, 4)] for x, y in points],
        line=[[447, 45], [447, 379]],
        lanes=[
            dict(name="Смуга 1", points=[[0, 52], [895, 52], [895, 213], [0, 213]]),
            dict(name="Смуга 2", points=[[0, 217], [895, 217], [895, 373], [0, 373]]),
        ],
    )
    write_json(dest / "calibration.json", scene)


if __name__ == "__main__":
    generate()
