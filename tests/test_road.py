import unittest

import numpy as np

from src.common import read_json
from src.vision.geometry import Scene, TrafficAnalysis
from src.vision.tracking import TrackedObject
from src.vision.video import (
    ROAD,
    CONTROL,
    VideoSource,
    bundled_calibration,
    bundled_truth,
    source_id,
)


class RoadTests(unittest.TestCase):
    def test_real_source_never_inherits_synthetic_truth(self):
        key = source_id(ROAD)
        self.assertIsNone(bundled_truth(key))
        self.assertIsNone(bundled_truth("unrelated"))
        self.assertEqual(
            bundled_truth(source_id(CONTROL)), CONTROL.with_name("truth.csv")
        )
        scene = Scene(read_json(bundled_calibration(key)))
        with VideoSource(ROAD) as source:
            self.assertEqual(
                (source.frame_count, source.fps, source.size), (538, 25, scene.size)
            )

    def test_road_lanes_and_speed_extent(self):
        scene = Scene(read_json(ROAD.with_name("calibration.json")))
        self.assertEqual(scene.lane_at((990, 1440)), "Смуга 1")
        self.assertEqual(scene.lane_at((1500, 1440)), "Смуга 2")
        self.assertIsNone(scene.lane_at((2850, 1440)))
        analysis = TrafficAnalysis(scene)
        for k in range(2):
            other_direction = TrackedObject(
                1, 2, np.array([2700, 1300, 2850, 1440 - k * 10]), False, 0.9
            )
            eastbound, events = analysis.update([other_direction], k / 25, k)
            self.assertIsNone(eastbound[0].speed)
            self.assertEqual(events, [])
