"""COCO-style AP@0.50, global identity F1, and speed error on matched objects."""

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from src.vision.detection import CLASSES, ious


@dataclass
class Truth:
    identity: int
    cls: int
    box: np.ndarray
    speed: float | None


def load_truth(path):
    truth = defaultdict(list)
    if path is None:
        return None
    with open(path, newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"frame", "track_id", "class_id", "x1", "y1", "x2", "y2"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("У CSV бракує обов’язкових полів еталона")
        seen = set()
        for line, row in enumerate(reader, 2):
            k, tid, cls = (int(row[col]) for col in ("frame", "track_id", "class_id"))
            box = np.array([float(row[col]) for col in ("x1", "y1", "x2", "y2")])
            speed = (
                float(row["speed_kmh"]) if row.get("speed_kmh", "").strip() else None
            )
            if (
                k < 0
                or cls not in CLASSES
                or (k, tid) in seen
                or not np.isfinite(box).all()
                or (box[2:] <= box[:2]).any()
                or (speed is not None and not (np.isfinite(speed) and speed >= 0))
            ):
                raise ValueError(f"Некоректний еталон, рядок {line}")
            seen.add((k, tid))
            truth[k].append(Truth(tid, cls, box, speed))
    return truth


class Evaluator:
    def __init__(self, truth):
        self.truth = truth
        self.ap = defaultdict(list)
        self.class_counts = Counter()
        self.gt_ids, self.pred_ids, self.pairs = Counter(), Counter(), Counter()
        self.abs_error, self.rel_error = [], []

    def record(self, result):
        if self.truth is None:
            return
        gt = self.truth.get(result.index, [])
        if result.detections is not None:
            self.class_counts.update(g.cls for g in gt)
            used = set()
            for d in sorted(result.detections, key=lambda v: -v.score):
                eligible = [
                    i for i, g in enumerate(gt) if g.cls == d.cls and i not in used
                ]
                hit = False
                if eligible:
                    overlaps = ious([d.box], [gt[i].box for i in eligible])[0]
                    best = int(np.argmax(overlaps))
                    if overlaps[best] >= 0.5:
                        hit = True
                        used.add(eligible[best])
                self.ap[d.cls].append((d.score, hit))
        vehicles = result.vehicles
        self.gt_ids.update(g.identity for g in gt)
        self.pred_ids.update(v.track.id for v in vehicles)
        if not gt or not vehicles:
            return
        overlap = ious([g.box for g in gt], [v.track.box for v in vehicles])
        valid = (overlap >= 0.5) & np.equal.outer(
            [g.cls for g in gt], [v.track.cls for v in vehicles]
        )
        for i, j in zip(*np.where(valid)):
            self.pairs[gt[i].identity, vehicles[j].track.id] += 1
        rows, cols = linear_sum_assignment(np.where(valid, -1 - overlap, 1e6))
        for i, j in zip(rows, cols):
            ref, pred = gt[i].speed, vehicles[j].speed
            if valid[i, j] and ref is not None and pred is not None:
                self.abs_error.append(abs(ref - pred))
                if ref > 0:
                    self.rel_error.append(abs(ref - pred) / ref)

    def summary(self):
        metrics = dict(
            map50=None,
            idf1=None,
            mape_v=None,
            mae_kmh=None,
            speed_pairs=0,
            relative_pairs=0,
        )
        if self.truth is None:
            return metrics
        aps = []
        for cls, n in self.class_counts.items():
            hits = [h for _, h in sorted(self.ap[cls], key=lambda row: -row[0])]
            tp = np.cumsum(hits)
            recall, precision = tp / n, tp / np.arange(1, len(hits) + 1)
            aps.append(
                np.mean(
                    [
                        np.max(precision[recall >= threshold], initial=0)
                        for threshold in np.linspace(0, 1, 101)
                    ]
                )
            )
        if aps:
            metrics["map50"] = float(np.mean(aps))
        ids, tracks = list(self.gt_ids), list(self.pred_ids)
        total = self.gt_ids.total() + self.pred_ids.total()
        if total:
            match_count = np.array(
                [[self.pairs[g, t] for t in tracks] for g in ids], int
            ).reshape(len(ids), len(tracks))
            rs, cs = linear_sum_assignment(match_count, maximize=True)
            metrics["idf1"] = float(2 * match_count[rs, cs].sum() / total)
        if self.abs_error:
            metrics.update(
                mae_kmh=float(np.mean(self.abs_error)), speed_pairs=len(self.abs_error)
            )
        if self.rel_error:
            metrics.update(
                mape_v=float(np.mean(self.rel_error)),
                relative_pairs=len(self.rel_error),
            )
        return metrics
