from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.common import CONFIG, ESTIMATE, EXTERNAL, PC, read_json
from .ahp import AHPSolver, CRITERIA
from .config import Limits, PipelineConfig, PLATFORMS, compatible

METRICS = ("map50", "idf1", "mape_v", "k1", "cycle_ms", "ram_mib", "power_w")


class ParetoOptimizer:
    def __init__(
        self, platform, limits=None, model_path=CONFIG / "platform_model.json"
    ):
        if platform not in PLATFORMS:
            raise ValueError("Невідома платформа")
        self.platform = platform
        self.limits = limits or Limits()
        model_path = Path(model_path)
        self.model = read_json(model_path)
        self.quality = pd.read_csv(
            model_path.parent / self.model["quality_table"]
        ).set_index("config_id")

    def estimate(self, c):
        """Explicit design assumptions. Measured PC quality and source FPS feed the target-platform design model."""
        jetson = self.platform == PLATFORMS[0]
        size = c.resolution / 640
        rate = 1 / (1 + c.interval)
        oc = int(c.tracker == "OC-SORT")
        quantized = c.precision == "INT8"
        arch_load = {"yolov8n": 1, "yolov8s": 1.85, "yolov10n": 1.16}[c.arch]
        if jetson:
            reference = "yolov8n" if c.arch == "yolov10n" else c.arch
            detector = 1000 / self.model["jetson_fps_640"][reference][c.precision]
            detector *= size**1.7
            if c.arch == "yolov10n":
                detector *= self.model["v10_relative_time_assumption"]
        else:
            detector = 1000 / self.model["hailo_fps_batch1_640"][c.arch]
        cycle = (2.4 if jetson else 4.3) + detector * rate + 0.55 * oc
        map50, idf1, mape = self.quality.loc[c.key, ["map50", "idf1", "mape_v"]]
        ram = (
            (760 if jetson else 380)
            + 215 * arch_load * size**2 * (0.67 if quantized else 1)
            + 13 * oc
        )
        power = (
            (5.4 if jetson else 4.6)
            + (5.8 if jetson else 2.9)
            * arch_load
            * size**1.5
            * rate
            * (0.74 if quantized else 1)
            + 0.18 * oc
        )
        metrics = dict(
            map50=map50,
            idf1=idf1,
            mape_v=mape,
            k1=(map50 + idf1 + 1 - mape) / 3,
            cycle_ms=cycle,
            ram_mib=ram,
            power_w=power,
        )
        return {key: round(float(value), 8) for key, value in metrics.items()}

    def evaluate(self):
        rows = []
        for c in PipelineConfig.space():
            ok = compatible(self.platform, c)
            row = dict(
                platform=self.platform,
                config_id=c.key,
                **asdict(c),
                compatible=ok,
                feasible=False,
            )
            if ok:
                values = self.estimate(c)
                row.update(
                    values,
                    feasible=all(np.isfinite(v) for v in values.values())
                    and self.limits.accepts(values),
                )
                row.update(
                    {
                        f"{m}_origin": (
                            PC if m in ("map50", "idf1", "mape_v") else ESTIMATE
                        )
                        for m in METRICS
                        if np.isfinite(values[m])
                    }
                )
                if self.platform == PLATFORMS[1]:
                    row.update(
                        anchor_fps=self.model["hailo_fps_batch1_640"][c.arch],
                        anchor_fps_origin=EXTERNAL,
                        anchor_source=self.model["hailo_anchor_url"],
                        anchor_arch=c.arch,
                    )
                else:
                    ref = c.arch if c.arch != "yolov10n" else "yolov8n"
                    row.update(
                        anchor_fps=self.model["jetson_fps_640"][ref][c.precision],
                        anchor_arch=ref,
                        anchor_fps_origin=EXTERNAL,
                        anchor_source=self.model["jetson_anchor_url"],
                    )
            rows.append(row)
        table = pd.DataFrame(rows)
        table["pareto"] = False
        feasible = table.loc[table.feasible]
        costs = feasible[list(CRITERIA)].to_numpy() * [-1, 1, 1, 1]
        for idx, point in zip(feasible.index, costs):
            dominated = (
                (costs <= point).all(axis=1) & (costs < point).any(axis=1)
            ).any()
            table.at[idx, "pareto"] = not dominated
        return table

    def evaluate_with_relaxation(self, max_steps=2, cycle_factor=1.15, map_step=0.02):
        """Iterative constraint relaxation when the initial feasible set S(0) is empty."""
        base_limits = self.limits
        table = None
        try:
            for step in range(max_steps + 1):
                self.limits = replace(
                    base_limits,
                    cycle_ms=base_limits.cycle_ms * (cycle_factor**step),
                    map50=max(0.0, base_limits.map50 - map_step * step),
                )
                table = self.evaluate()
                if table.pareto.any():
                    return table, step
            return table, max_steps
        finally:
            self.limits = base_limits

    @staticmethod
    def rank(table, matrix):
        weights, cr = AHPSolver.solve(matrix)
        front = table.loc[table.pareto].copy()
        if front.empty:
            return front.assign(score=pd.Series(dtype=float)), weights, cr
        benefit = front[list(CRITERIA)].to_numpy() * [1, -1, -1, -1]
        span = np.ptp(benefit, axis=0)
        norm = (benefit - benefit.min(axis=0)) / np.where(span == 0, 1, span)
        norm[:, span == 0] = 1
        front["score"] = norm @ weights
        return (
            front.sort_values(["score", "config_id"], ascending=[False, True]),
            weights,
            cr,
        )


def config_from_row(row):
    return PipelineConfig(
        str(row["arch"]),
        int(row["resolution"]),
        str(row["precision"]),
        int(row["interval"]),
        str(row["tracker"]),
        float(row["threshold"]),
    )
