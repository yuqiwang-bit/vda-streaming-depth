"""Check the versioned official run records without weights, data downloads, or CUDA."""

import json
import unittest
from pathlib import Path
from statistics import fmean


RESULTS = Path(__file__).resolve().parents[1] / "experiments" / "baseline" / "results"


class SavedBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = json.loads((RESULTS / "bonn_frames.json").read_text(encoding="utf-8"))
        cls.metrics = json.loads((RESULTS / "bonn_metrics.json").read_text(encoding="utf-8"))

    def test_bonn_window(self):
        self.assertEqual(self.metrics["frame_count"], 110)
        self.assertEqual(self.metrics["start_pair"], 30)
        self.assertEqual([row["pair_index"] for row in self.frames], list(range(30, 140)))
        self.assertTrue(all(row["valid_pixels"] > 0 for row in self.frames))

    def test_reported_means(self):
        for metric in ("absrel", "delta1"):
            with self.subTest(metric=metric):
                mean = fmean(row[metric] for row in self.frames)
                # The official evaluator and per-frame records use different precision.
                self.assertAlmostEqual(mean, self.metrics[metric], delta=2e-6)
        temporal = "temporal_change_mae_m_to_previous"
        self.assertNotIn(temporal, self.frames[0])
        mean_change = fmean(row[temporal] for row in self.frames[1:])
        self.assertAlmostEqual(mean_change, self.metrics["temporal_change_mae_m"], places=10)
