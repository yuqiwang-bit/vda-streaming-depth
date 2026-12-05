
import unittest
import numpy as np
import torch

from unittest.mock import patch

from adaptive_memory.controller import StreamingEngine
from adaptive_memory.reconstruction import HardCutDetector


def fake_transform(*args):
    """Simple image transform that does not require the VDA package."""

    def transform(sample):
        image = sample["image"]
        return {
            "image": np.transpose(image, (2, 0, 1)).astype(np.float32)
        }

    return transform


class MockVDA:
    """Lightweight mock model for testing cache integration."""

    def __init__(self):
        self.training = False
        self.calls = []

    def forward_features(self, image):
        value = image.mean().item()

        return [
            torch.full(
                (1, 16, 4),
                value,
                device=image.device,
            )
        ]

    def forward_depth(self, features, image_shape, cached_hidden_state_list=None):
        self.calls.append(cached_hidden_state_list)

        depth = torch.ones(
            (1, 1, 1, 1),
            device=features[0].device,
        )

        state = torch.full(
            (4, 1, 2),
            len(self.calls),
            device=features[0].device,
        )

        return depth, [state]


class TestHardCutIntegration(unittest.TestCase):

    def setUp(self):
        self.transform_patcher = patch(
            "adaptive_memory.controller.make_transform",
            side_effect=fake_transform,
        )
        self.transform_patcher.start()
        self.addCleanup(self.transform_patcher.stop)

        self.model = MockVDA()

        self.detector = HardCutDetector(
            local_threshold=0.55,
            global_threshold=0.65,
            history_window=3,
        )

        self.engine = StreamingEngine(
            self.model,
            input_size=518,
            device="cpu",
            fp32=True,
            cut_policy=self.detector,
        )

    def make_frame(self, value):
        return np.full(
            (64, 64, 3),
            value,
            dtype=np.uint8,
        )

    def test_scene_cut_resets_temporal_cache(self):
        first = self.engine.step(self.make_frame(0))

        self.assertIsNone(first.reset)
        self.assertEqual(first.scene_generation, 0)
        self.assertEqual(first.read_ids, ())

        second = self.engine.step(self.make_frame(255))

        self.assertIsNotNone(second.reset)
        self.assertEqual(
            second.reset.reason,
            "automatic_hard_cut",
        )
        self.assertEqual(second.scene_generation, 1)
        self.assertEqual(second.shot_index, 0)

        # Old scene memory must not be used.
        self.assertEqual(second.read_ids, ())

        # New scene starts with a fresh cache.
        self.assertEqual(second.cache_ids, (1,) * 32)

        third = self.engine.step(self.make_frame(255))

        self.assertIsNone(third.reset)
        self.assertEqual(third.scene_generation, 1)
        self.assertEqual(third.shot_index, 1)

        # Two fixed references plus 29 recent frames.
        self.assertEqual(third.read_ids, (1,) * 31)

    def test_cache_is_used_without_scene_cut(self):
        first = self.engine.step(self.make_frame(100))
        second = self.engine.step(self.make_frame(100))

        self.assertIsNone(first.reset)
        self.assertIsNone(second.reset)
        self.assertEqual(second.scene_generation, 0)
        self.assertEqual(second.read_ids, (0,) * 31)


if __name__ == "__main__":
    unittest.main()
