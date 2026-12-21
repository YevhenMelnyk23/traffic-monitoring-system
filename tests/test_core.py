import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments.evaluation import Evaluator, Truth
from src.common import DATA, read_json
from src.dispatch.receiver import Dispatcher
from src.optimizer.ahp import AHPSolver, CRITERIA
from src.optimizer.config import Limits, PipelineConfig, PLATFORMS, compatible
from src.optimizer.pareto import ParetoOptimizer
from src.telemetry.agent import RelayAgent
from src.telemetry.datex import build_measured_data_publication
from src.telemetry.queue import TelemetryQueue
from src.vision.detection import Detection
from src.vision.geometry import HomographyEstimator, Scene, TrafficAnalysis, Vehicle
from src.vision.pipeline import FrameResult
from src.vision.tracking import MultiObjectTracker, TrackedObject


class OptimizerTests(unittest.TestCase):
    def test_space_and_front(self):
        space = PipelineConfig.space()
        self.assertEqual(len({c.key for c in space}), 324)
        self.assertEqual(sum(compatible(PLATFORMS[1], c) for c in space), 36)
        for platform in PLATFORMS:
            table = ParetoOptimizer(platform).evaluate()
            front = table[table.pareto]
            self.assertTrue(len(front) > 0 and front.feasible.all())
            costs = table.loc[table.feasible, list(CRITERIA)].to_numpy() * [-1, 1, 1, 1]
            for row in front[list(CRITERIA)].to_numpy() * [-1, 1, 1, 1]:
                self.assertFalse(((costs <= row).all(1) & (costs < row).any(1)).any())
        self.assertFalse(
            ParetoOptimizer(PLATFORMS[0], Limits(power_w=0)).evaluate().pareto.any()
        )

    def test_relaxation_recovers_feasible_front(self):
        opt = ParetoOptimizer(PLATFORMS[0], Limits(cycle_ms=10.5))
        self.assertFalse(opt.evaluate().pareto.any())
        relaxed, steps = opt.evaluate_with_relaxation(max_steps=2)
        self.assertGreater(steps, 0)
        self.assertTrue(relaxed.pareto.any())

    def test_inconsistent_judgments(self):
        a = AHPSolver.matrix([4, 3, 2, 1])
        w, cr = AHPSolver.solve(a)
        np.testing.assert_allclose(w, [0.4, 0.3, 0.2, 0.1])
        self.assertLess(cr, 1e-8)
        a[0, 1], a[1, 0] = 1 / 9, 9
        with self.assertRaises(ValueError):
            AHPSolver.solve(a)


class VisionTests(unittest.TestCase):
    def test_dlt_and_segment(self):
        src = [[0, 0], [100, 0], [90, 100], [10, 100]]
        h = HomographyEstimator(src, [[0, 0], [10, 0], [10, 20], [0, 20]])
        np.testing.assert_allclose(h.project([90, 100]), [10, 20], atol=1e-7)
        with self.assertRaises(ValueError):
            HomographyEstimator([[0, 0], [1, 0], [2, 0], [3, 0]], src)
        scene = Scene(read_json(DATA / "control/calibration.json"))

        def observe(analysis, i, x, y):
            t = TrackedObject(1, 2, np.array([x - 5, y - 10, x + 5, y]), False, 0.9)
            return analysis.update([t], i / 25, i)

        a = TrafficAnalysis(scene)
        observe(a, 0, 440, 120)
        vehicles, events = observe(a, 1, 454, 120)
        self.assertEqual(events[0]["lane"], "Смуга 1")
        self.assertAlmostEqual(vehicles[0].speed, 14 * 0.035 * 25 * 3.6, places=6)
        self.assertFalse(observe(a, 2, 440, 120)[1])
        off = TrafficAnalysis(scene)
        observe(off, 0, 440, 16)
        self.assertFalse(observe(off, 1, 454, 16)[1])

    def test_speed_outlier_filter(self):
        scene = Scene(read_json(DATA / "control/calibration.json"))
        analysis = TrafficAnalysis(scene, speed_window=4, max_speed_kmh=200.0)
        t0 = TrackedObject(1, 2, np.array([100, 100, 110, 120]), False, 0.9)
        t1 = TrackedObject(1, 2, np.array([600, 100, 610, 120]), False, 0.9)
        analysis.update([t0], 0.0, 0)
        vehicles, _ = analysis.update([t1], 0.04, 1)
        self.assertIsNone(vehicles[0].speed)

    def test_byte_low_confidence_and_skips(self):
        def det(x, conf=0.91):
            return Detection(np.array([x, 0, x + 30, 20]), conf, 2)

        for tracker in ("ByteTrack", "OC-SORT"):
            tr = MultiObjectTracker(replace(PipelineConfig(), tracker=tracker))
            first = tr.step([det(0)], 0)[0]
            tr.step([det(3)], 1)
            predicted = tr.step(None, 2)[0]
            self.assertTrue(predicted.predicted)
            self.assertGreater(predicted.box[0], 3)
            self.assertEqual(tr.step([], 3), [])
            recovered = tr.step([det(12)], 4)[0]
            self.assertEqual(first.id, recovered.id)
            if tracker == "ByteTrack":
                self.assertEqual(tr.step([det(15, 0.2)], 5)[0].id, first.id)

    def test_global_id_switch_and_missing_truth(self):
        box = np.array([0, 0, 10, 10])
        ref = Truth(1, 2, box, 20.0)
        ev = Evaluator({0: [ref], 1: [ref]})
        for k in range(2):
            t = TrackedObject(k + 1, 2, box, False, 0.9)
            v = Vehicle(t, np.zeros(2), 22.0, "Смуга 1", [])
            ev.record(FrameResult(k, k / 25, None, [Detection(box, 0.9, 2)], [v], []))
        scores = ev.summary()
        self.assertEqual(scores["idf1"], 0.5)
        self.assertEqual(scores["map50"], 1.0)
        self.assertAlmostEqual(scores["mape_v"], 0.1)
        self.assertIsNone(Evaluator(None).summary()["map50"])


class TelemetryTests(unittest.TestCase):
    def test_offline_replay_and_idempotence(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.dict(
                "os.environ", {"REDIS_URL": "redis://127.0.0.1:1", "MQTT_HOST": ""}
            ),
        ):
            q = TelemetryQueue(Path(folder) / "queue.db", relay=False)
            uid = q.emit("crossing", lane="A", track_id=3)
            q.close()
            payload = json.loads(q.store.pending()[0])
            q.store.put([payload])
            agent = RelayAgent(q.store)
            agent.step()
            self.assertTrue(agent.redis_error)
            self.assertEqual(len(q.store.pending()), 1)
            self.assertEqual(q.store.recent()[0]["uuid"], uid)

    def test_datex_and_dstu_aggregation(self):
        events = [
            {"class_id": 2, "speed_kmh": 60.0},
            {"class_id": 7, "speed_kmh": 40.0},
        ]
        pub = build_measured_data_publication("LVIV-01", events, period_s=60.0)
        self.assertEqual(pub["totalVehicleCount"], 2)
        self.assertAlmostEqual(pub["spaceMeanSpeedKmh"], 48.0, places=2)
        self.assertEqual(pub["countsByDstu8824Category"]["2"], 1)
        self.assertEqual(pub["countsByDstu8824Category"]["4"], 1)
        self.assertAlmostEqual(pub["equivalentFlowPcuPerHour"], 195.0, places=2)

    def test_dispatcher_local_dedup(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Dispatcher(dsn=None, local_path=Path(folder) / "disp.sqlite")
            ev = {
                "uuid": "11111111-1111-4111-8111-111111111111",
                "occurred": 1700000000.0,
                "lane": "Смуга 1",
                "track_id": 7,
                "speed_kmh": 62.5,
            }
            d.accept(ev)
            d.accept(ev)
            recent = d.local.recent()
            self.assertEqual(len(recent), 1)
            self.assertTrue(recent[0]["sent"])


if __name__ == "__main__":
    unittest.main()
