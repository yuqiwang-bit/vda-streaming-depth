
import unittest
import torch

from adaptive_memory.controller import History, HistoryFrame
from adaptive_memory.descriptors import FrameDescriptor
from adaptive_memory.reconstruction import HardCutDetector


def make_descriptor(value):
    vector = torch.tensor(value, dtype=torch.float32)
    vector = torch.nn.functional.normalize(vector, dim=0)

    regional = vector.repeat(16, 1)

    return FrameDescriptor(
        regional=regional,
        global_vector=vector,
    )


class TestHardCutDetector(unittest.TestCase):

    def setUp(self):
        self.detector = HardCutDetector(
            local_threshold=0.55,
            global_threshold=0.65,
            history_window=3,
        )

    def test_no_cut_when_scene_is_similar(self):
        descriptor = make_descriptor([1.0, 0.0])

        history = History(
            scene_generation=0,
            shot_start=0,
            frames=(
                HistoryFrame(0, descriptor),
                HistoryFrame(1, descriptor),
            ),
        )

        result = self.detector.decide(2, descriptor, history)

        self.assertIsNone(result)

    def test_cut_when_scene_changes_completely(self):
        old_scene = make_descriptor([1.0, 0.0])
        new_scene = make_descriptor([0.0, 1.0])

        history = History(
            scene_generation=0,
            shot_start=0,
            frames=(
                HistoryFrame(0, old_scene),
                HistoryFrame(1, old_scene),
            ),
        )

        result = self.detector.decide(2, new_scene, history)

        self.assertIsNotNone(result)
        self.assertEqual(result.reason, "automatic_hard_cut")
        self.assertEqual(result.evidence["frame_index"], 2)

    def test_no_cut_without_history(self):
        descriptor = make_descriptor([1.0, 0.0])

        history = History(
            scene_generation=0,
            shot_start=0,
            frames=(),
        )

        result = self.detector.decide(0, descriptor, history)

        self.assertIsNone(result)

    def test_no_cut_without_current_descriptor(self):
        history = History(
            scene_generation=0,
            shot_start=0,
            frames=(),
        )

        result = self.detector.decide(0, None, history)

        self.assertIsNone(result)

    def test_uses_only_recent_history_window(self):
        old_scene = make_descriptor([1.0, 0.0])
        new_scene = make_descriptor([0.0, 1.0])

        history = History(
            scene_generation=0,
            shot_start=0,
            frames=(
                HistoryFrame(0, new_scene),
                HistoryFrame(1, old_scene),
                HistoryFrame(2, old_scene),
                HistoryFrame(3, old_scene),
            ),
        )

        result = self.detector.decide(4, new_scene, history)

        self.assertIsNotNone(result)
        self.assertEqual(result.reason, "automatic_hard_cut")
        self.assertEqual(
            result.evidence["compared_frames"],
            [1, 2, 3],
        )

    def test_ignores_frames_without_descriptors(self):
        old_scene = make_descriptor([1.0, 0.0])
        new_scene = make_descriptor([0.0, 1.0])

        history = History(
            scene_generation=0,
            shot_start=0,
            frames=(
                HistoryFrame(0, old_scene),
                HistoryFrame(1, None),
            ),
        )

        result = self.detector.decide(2, new_scene, history)

        self.assertIsNotNone(result)
        self.assertEqual(
            result.evidence["compared_frames"],
            [0],
        )

    def test_ignores_future_frames(self):
        old_scene = make_descriptor([1.0, 0.0])
        new_scene = make_descriptor([0.0, 1.0])

        history = History(
            scene_generation=0,
            shot_start=0,
            frames=(
                HistoryFrame(0, old_scene),
                HistoryFrame(5, new_scene),
            ),
        )

        result = self.detector.decide(1, new_scene, history)

        self.assertIsNotNone(result)
        self.assertEqual(
            result.evidence["compared_frames"],
            [0],
        )

    def test_no_cut_when_only_one_similarity_is_low(self):
        old_scene = make_descriptor([1.0, 0.0])
        new_scene = make_descriptor([0.0, 1.0])

        current = FrameDescriptor(
            regional=old_scene.regional,
            global_vector=new_scene.global_vector,
        )

        history = History(
            scene_generation=0,
            shot_start=0,
            frames=(
                HistoryFrame(0, old_scene),
            ),
        )

        result = self.detector.decide(1, current, history)

        self.assertIsNone(result)

    def test_reset_evidence_contains_compared_frames(self):
        old_scene = make_descriptor([1.0, 0.0])
        new_scene = make_descriptor([0.0, 1.0])

        history = History(
            scene_generation=0,
            shot_start=0,
            frames=(
                HistoryFrame(0, old_scene),
                HistoryFrame(1, old_scene),
            ),
        )

        result = self.detector.decide(2, new_scene, history)

        self.assertIsNotNone(result)
        self.assertEqual(
            result.evidence["compared_frames"],
            [0, 1],
        )


if __name__ == "__main__":
    unittest.main()
