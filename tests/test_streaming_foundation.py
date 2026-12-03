"""Data-independent tests for the controller, shared descriptors and parity audit."""

import json
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

missing = [name for name in ("numpy", "torch", "torchvision", "cv2") if find_spec(name) is None]
if missing:
    raise unittest.SkipTest(f"Streaming tensor tests require {', '.join(missing)}")

import numpy as np
import torch

from adaptive_memory.controller import ResetRequest, StreamingEngine
from adaptive_memory.descriptors import describe_patches, global_similarity, local_similarity
from scripts.check_streaming_parity import capture_official, compare_engine, main as parity_main


def rgb(index):
    return np.full((14, 28, 3), index, dtype=np.uint8)


def chw(sample):
    return {"image": sample["image"].transpose(2, 0, 1).copy()}


def expected_buffer(index):
    """Closed form after frame i: a zero prefix and the last (at most) 41 nonzero IDs."""
    distinct = list(range(max(1, index - 40), index + 1))
    return [0] * (min(42, 32 + index) - len(distinct)) + distinct


class TinyHead(torch.nn.Module):
    """Write distinguishable site/channel bundles. Read position contributes to the output."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, features, patch_h, patch_w, frames, *, cached_hidden_state_list):
        value = features[-1][0][0, 0, 0].round()
        self.read = []
        result = value
        if cached_hidden_state_list is not None:
            first, second = cached_hidden_state_list
            self.read = first[0, :, 0].tolist()
            torch.testing.assert_close(second, (first + 1000).expand(2, -1, 2))
            weights = torch.arange(1, first.shape[1] + 1, dtype=first.dtype)
            result = value + torch.dot(first[0, :, 0], weights) / 1024
        self.calls += 1
        return result.expand(1, 1, 14, 28), (value.reshape(1, 1, 1), (value + 1000).expand(2, 1, 2))


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.head = TinyHead()
        self.encodes = 0
        self.eval()

    def forward_features(self, image):
        self.encodes += 1
        values = image[:, 0, 0, ::14, ::14].flatten(1) * 255
        tokens = torch.stack((values, torch.ones_like(values)), dim=-1)
        return [(tokens, torch.full((1, 2), -100.0))] * 4

    def forward_depth(self, features, shape, *, cached_hidden_state_list):
        return self.head(features, shape[-2] // 14, shape[-1] // 14, 1,
                         cached_hidden_state_list=cached_hidden_state_list)


class FormulaStream(TinyModel):
    """Independent fixed-stream fixture used to exercise the on-disk parity checker."""

    def __init__(self):
        super().__init__()
        self.frame_cache_list, self.frame_id_list = [], []
        self.id = -1

    def infer_video_depth_one(self, frame, **settings):
        self.id += 1
        bundles = dict(zip(self.frame_id_list, self.frame_cache_list))
        past = self.frame_id_list[:2] + self.frame_id_list[-29:]
        context = None
        if past:
            context = [torch.cat(parts, dim=1) for parts in zip(*(bundles[i] for i in past), strict=True)]
        image = torch.from_numpy(chw({"image": frame.astype(np.float32) / 255})["image"])[None, None]
        features = self.forward_features(image)
        depth, bundles[self.id] = self.forward_depth(features, image.shape, cached_hidden_state_list=context)
        self.frame_id_list = expected_buffer(self.id)
        self.frame_cache_list = [bundles[i] for i in self.frame_id_list]
        return depth[0, 0].numpy()


class DescriptorTests(unittest.TestCase):
    def test_row_major_cells_and_class_exclusion(self):
        patches = torch.eye(16, dtype=torch.float16)[None]
        desc = describe_patches(patches, 4, 4)
        torch.testing.assert_close(desc.regional, torch.eye(16))
        torch.testing.assert_close(desc.global_vector, torch.full((16,), 0.25))
        with self.assertRaises(ValueError):
            describe_patches(torch.cat((patches[:, :1], patches), dim=1), 4, 4)

    def test_global_mean_uses_every_patch_once_on_uneven_grid(self):
        patches = torch.stack((torch.arange(35).float().square(), torch.ones(35)), dim=-1)[None]
        desc = describe_patches(patches, 5, 7)
        expected = patches.mean(dim=(0, 1))
        torch.testing.assert_close(desc.global_vector, expected / expected.norm())

    def test_scores_and_midpoint_median(self):
        x = torch.tensor([1., 0.]).repeat(1, 16, 1)
        y = x.flip(-1)
        left = describe_patches(x, 4, 4)
        for patches, expected in [(x, 1), (-x, -1), (y, 0), (x * 0, 0)]:
            right = describe_patches(patches, 4, 4)
            self.assertAlmostEqual(float(local_similarity(left, right)), expected)
            self.assertAlmostEqual(float(global_similarity(left, right)), expected)
        for occluded, expected in [(7, 1.0), (8, 0.5)]:
            mixed = x.clone()
            mixed[:, :occluded] = y[:, :occluded]
            self.assertEqual(float(local_similarity(left, describe_patches(mixed, 4, 4))), expected)


class ControllerTests(unittest.TestCase):
    def setUp(self):
        make_transform = patch("adaptive_memory.controller.make_transform", return_value=chw)
        self.transform = make_transform.start()
        self.addCleanup(make_transform.stop)
        self.model = TinyModel()

    def engine(self, policy=None):
        return StreamingEngine(self.model, device="cpu", fp32=True, cut_policy=policy)

    def test_fixed_stream_through_warmup_eviction_and_archived_snapshots(self):
        path = Path(__file__).resolve().parents[1] / "experiments/anchor-probe/results/paired_probe_summary.json"
        runs = json.loads(path.read_text(encoding="utf-8"))["videos"]
        before_events = {run["event"]["index"]: run["cache_ids_before"] for run in runs}
        engine = self.engine()
        before = []
        with patch("adaptive_memory.controller.describe_patches", side_effect=AssertionError("E0 scored a frame")):
            for i in range(120):
                if i in before_events:
                    self.assertEqual(before, before_events[i])
                result = engine.step(rgb(i))
                reads = before[:2] + before[-29:]
                self.assertEqual(result.read_ids, tuple(reads))
                self.assertEqual(self.model.head.read, reads)
                self.assertEqual((result.frame_index, result.shot_index, result.scene_generation), (i, i, 0))
                self.assertEqual(result.cache_ids, tuple(expected_buffer(i)))
                self.assertTrue(all(index < i for index in reads))
                expected = i + sum(pos * frame for pos, frame in enumerate(reads, start=1)) / 1024
                np.testing.assert_array_equal(result.inverse_depth, np.full((14, 28), expected, dtype=np.float32))
                if i == 100:
                    self.assertEqual(result.read_ids, (0, 59, *range(71, 100)))
                before = list(result.cache_ids)
        self.assertEqual((self.model.encodes, self.model.head.calls), (120, 120))
        self.transform.assert_called_once()

    def test_reset_reads_only_fresh_shot_and_keeps_global_order(self):
        observed = {}

        class TestPolicy:
            requires_descriptor = True

            def decide(self, frame_index, current, history):
                observed[frame_index] = (current, history)
                return ResetRequest("fixture") if frame_index in (2, 3, 46) else None

        engine = self.engine(TestPolicy())
        fresh = None
        start, generation = 0, 0
        for i in range(51):
            if i in (0, 2, 3, 46):
                fresh = StreamingEngine(TinyModel(), device="cpu", fp32=True)
                start, generation = i, generation + int(i != 0)
            result = engine.step(rgb(i))
            reference = fresh.step(rgb(i))
            np.testing.assert_array_equal(result.inverse_depth, reference.inverse_depth)
            self.assertEqual(result.read_ids, tuple(start + j for j in reference.read_ids))
            self.assertEqual((result.frame_index, result.shot_index, result.scene_generation), (i, i - start, generation))
            if start == i:
                self.assertEqual(result.cache_ids, (i,) * 32)
                self.assertEqual(result.reset is not None, i != 0)
            self.assertTrue(all(f.frame_index >= start for f in engine.history().frames))
        self.assertNotIn(0, observed)
        current, history = observed[4]
        self.assertEqual([f.frame_index for f in history.frames], [3])
        self.assertEqual(history.shot_start, 3)
        self.assertEqual(current.regional.shape, (16, 2))
        self.assertIsNotNone(history.frames[0].descriptor)
        self.assertEqual((self.model.encodes, self.model.head.calls), (51, 51))

    def test_invalid_input_and_failed_head_allow_retry(self):
        engine = self.engine()
        for invalid in (rgb(0).astype(np.float32), rgb(0)[:, :, 0], rgb(0)[:0]):
            with self.assertRaises(ValueError):
                engine.step(invalid)
        self.assertEqual(engine.history().frames, ())
        engine.step(rgb(0))
        with self.assertRaisesRegex(ValueError, "resolution"):
            engine.step(rgb(1)[:7])
        with patch.object(self.model, "forward_depth", side_effect=RuntimeError("fixture failure")):
            with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                engine.step(rgb(1))
        with patch.object(self.model, "forward_depth", return_value=(torch.full((1, 1, 1, 1), torch.nan), ())):
            with self.assertRaisesRegex(ValueError, "non-finite"):
                engine.step(rgb(1))
        self.assertEqual([f.frame_index for f in engine.history().frames], [0])
        self.assertEqual(engine.step(rgb(1)).frame_index, 1)

    def test_parity_reader_detects_numeric_and_cache_regressions(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            root = Path(temp)
            frames = [rgb(i) for i in range(48)]
            control = root / "official"
            capture_official(FormulaStream(), frames, {}, control)
            report = compare_engine(self.engine(), frames, control, root / "passed")
            self.assertEqual((report["frames_compared"], report["max_abs"], report["mean_abs"]), (48, 0., 0.))
            layout = json.loads((control / "head_input_1.json").read_text())
            self.assertEqual([s["shape"] for s in layout["history"]], [[1, 31, 1], [2, 31, 2]])
            path = control / "00000.npy"
            correct = np.load(path)
            np.save(path, correct + 0.01)
            with self.assertRaisesRegex(ValueError, "Raw inverse depth differs at frame 0"):
                compare_engine(self.engine(), frames, control, root / "different-depth")
            np.save(path, correct)
            trace = control / "trace.jsonl"
            rows = [json.loads(line) for line in trace.read_text().splitlines()]
            rows[2]["read_ids"].reverse()
            trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
            with self.assertRaisesRegex(ValueError, "ordered cache IDs differ at frame 2"):
                compare_engine(self.engine(), frames, control, root / "different-ids")

    def test_reference_audit_detects_reordered_head_tensors(self):
        class ReorderedStream(FormulaStream):
            def forward_depth(self, features, shape, *, cached_hidden_state_list):
                history = cached_hidden_state_list
                if history is not None:
                    history = [layer.flip(1) for layer in history]
                return super().forward_depth(features, shape, cached_hidden_state_list=history)

        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            with self.assertRaisesRegex(ValueError, "Official head tensors disagree.*frame 2"):
                capture_official(ReorderedStream(), [rgb(i) for i in range(3)], {}, Path(temp) / "official")

    def test_cli_writes_reproducible_receipt_and_refuses_existing_run(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp:
            output = Path(temp) / "run"
            argv = ["parity", "--device", "cpu", "--output", str(output)]
            with (patch("sys.argv", argv),
                  patch("scripts.check_streaming_parity.load_model_factory", return_value=(FormulaStream, {})),
                  patch("scripts.check_streaming_parity.rgb_frames", side_effect=lambda n, _: (rgb(i) for i in range(n)))):
                parity_main()
                with self.assertRaises(FileExistsError):
                    parity_main()
            receipt = json.loads((output / "run_metadata.json").read_text())
            self.assertEqual((receipt["status"], receipt["frames_compared"], receipt["max_abs"]), ("passed", 48, 0.))
            self.assertTrue(receipt["source_sha256"])
            self.assertTrue(json.loads((output / "config.yaml").read_text())["fp32"])
