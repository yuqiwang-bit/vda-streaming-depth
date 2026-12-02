"""Replay a frozen streaming VDA-S window with an explicit second-reference interval."""

from contextlib import ExitStack
from dataclasses import dataclass
import gc
import importlib.util
import platform
import subprocess
import sys
import time
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from run_anchor_probe import load_ground_truth, read_bgr, scores_for_window, shared_fit
from run_bonn_baseline import paired_frames, sha256


METRICS = ("absrel", "temporal_change_mae_m")
INTERVALS = tuple(range(30, 42))
HOLDOUT_SEQUENCES = ("rgbd_bonn_balloon", "rgbd_bonn_placing_nonobstructing_box")


@dataclass
class Window:
    sequence: dict
    pairs: list
    rgb: list
    targets: list
    event: int
    calibration_frames: int
    archive_sha256: str

    @property
    def frames(self):
        return len(self.rgb) - self.event


@dataclass
class Replay:
    predictions: np.ndarray
    prefix: np.ndarray
    frames: list
    timing: dict


def load_window(archive_path, sequence, protocol, max_frames, *, allow_short=False):
    """Use the official timestamp pairing and an indexed sampled prefix through the window."""
    if max_frames < 1:
        raise ValueError("Evaluation requires at least one frame")
    archive_hash = sha256(archive_path)
    expected_hash = sequence["sha256"]
    if archive_hash != expected_hash:
        raise ValueError(f"Archive hash differs for {archive_path}")
    event = sequence["event_index"]
    calibration = protocol["calibration_frames"]
    if event <= max(INTERVALS) or event < calibration:
        raise ValueError("Evaluation must start after the official cache reaches steady state")
    end = event + max_frames
    with ZipFile(archive_path) as archive:
        matches = paired_frames(archive, protocol["rgb_depth_tolerance_ms"] / 1000)
        indexed = [dict(row, pair_index=index) for index, row in enumerate(matches)]
        sample = indexed[::sequence["stride"]][:end]
        if len(sample) <= event or (not allow_short and len(sample) != end):
            raise ValueError(f"Too few paired frames for {sequence['name']}")
        if "event_pair_index" in sequence and sample[event]["pair_index"] != sequence["event_pair_index"]:
            raise ValueError("Event pair index differs from the frozen window")
        if "calibration_pairs" in sequence:
            endpoints = [sample[event - calibration]["pair_index"], sample[event - 1]["pair_index"]]
            if endpoints != sequence["calibration_pairs"]:
                raise ValueError("Calibration endpoints differ from the frozen window")
        if "evaluation_pairs" in sequence:
            endpoints = [sample[event]["pair_index"], sample[-1]["pair_index"]]
            if endpoints != sequence["evaluation_pairs"]:
                raise ValueError("Evaluation endpoints differ from the frozen window")
        rgb = [cv2.cvtColor(read_bgr(archive, pair), cv2.COLOR_BGR2RGB) for pair in sample]
        targets = [
            load_ground_truth(archive, pair, image.shape[:2])
            for pair, image in zip(sample[event - calibration:], rgb[event - calibration:], strict=True)
        ]
    return Window(sequence, sample, rgb, targets, event, calibration, archive_hash)


def load_holdout_window(data_dir, name, expected_sha256, protocol):
    if name not in HOLDOUT_SEQUENCES:
        raise ValueError(f"{name} is not a frozen held-out sequence")
    sequence = {"name": name, "event_index": 60, "stride": 3, "sha256": expected_sha256}
    return load_window(data_dir / f"{name}.zip", sequence, protocol, 120, allow_short=True)


def create_factory(asset_root, protocol):
    upstream = asset_root.resolve() / "upstream"
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != protocol["upstream_commit"]:
        raise ValueError("Incorrect official VDA commit")
    subprocess.run(["git", "-C", str(upstream), "diff", "--exit-code", "HEAD"], check=True)
    checkpoint = upstream / "checkpoints" / "video_depth_anything_vits.pth"
    weights_hash = sha256(checkpoint)
    if weights_hash != protocol["checkpoint_sha256"]:
        raise ValueError("Incorrect VDA-S checkpoint")
    sys.path.insert(0, str(upstream))
    from video_depth_anything.video_depth_stream import VideoDepthAnything

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)

    def factory():
        model = VideoDepthAnything(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
        model.load_state_dict(state, strict=True)
        return model.cuda().eval()

    return factory, {"upstream_commit": revision, "weight_sha256": weights_hash}


def environment(runtime_name):
    if not torch.cuda.is_available() or torch.get_autocast_dtype("cuda") != torch.float16:
        raise RuntimeError("The frozen benchmark requires Colab CUDA in autocast FP16")
    return {
        "colab_runtime_name": runtime_name,
        "gpu": torch.cuda.get_device_name(0),
        "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory / 2**20,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "xformers_installed": importlib.util.find_spec("xformers") is not None,
    }


class ForwardCalls:
    def __init__(self, model):
        self.model = model
        self.features = model.forward_features
        self.depth = model.forward_depth
        self.encodes = self.decodes = 0

    def __enter__(self):
        self.model.forward_features = self.forward_features
        self.model.forward_depth = self.forward_depth
        return self

    def __exit__(self, *exc_info):
        del self.model.forward_features
        del self.model.forward_depth

    def forward_features(self, *args, **kwargs):
        self.encodes += 1
        return self.features(*args, **kwargs)

    def forward_depth(self, *args, **kwargs):
        self.decodes += 1
        return self.depth(*args, **kwargs)


def infer_direct(model, rgb, interval, protocol):
    """Use the original steady-state operations with one cache concatenation."""
    if interval not in INTERVALS:
        raise ValueError(f"Invalid reference interval {interval}")
    if model.transform is None or rgb.shape[:2] != (model.frame_height, model.frame_width):
        raise RuntimeError("Direct selection requires an initialized stream with fixed resolution")
    model.id += 1
    cache_ids = model.frame_id_list
    capacity = protocol["cache_capacity"]
    recent = protocol["recent_frames"]
    if len(cache_ids) != capacity or len(model.frame_cache_list) != capacity:
        raise RuntimeError("The full official cache is required for fixed-interval evaluation")
    second_id = model.id - interval
    second_pos = cache_ids.index(second_id, 1, capacity - recent)
    positions = [0, second_pos, *range(capacity - recent, capacity)]
    actual_ids = [cache_ids[position] for position in positions]

    transformed = model.transform({"image": rgb.astype(np.float32) / 255.0})["image"]
    image = torch.from_numpy(transformed).unsqueeze(0).unsqueeze(0).to("cuda")
    with torch.autocast(device_type="cuda"):
        features = model.forward_features(image)
    chosen = [model.frame_cache_list[position] for position in positions]
    cache = [torch.cat(layer, dim=1) for layer in zip(*chosen, strict=True)]
    with torch.autocast(device_type="cuda"):
        depth, new_cache = model.forward_depth(features, image.shape, cached_hidden_state_list=cache)
    depth = depth.to(image.dtype)
    depth = F.interpolate(
        depth.flatten(0, 1).unsqueeze(1), size=rgb.shape[:2], mode="bilinear", align_corners=True
    )
    depth = depth[0][0].cpu().numpy()
    model.frame_cache_list.append(new_cache)
    model.frame_id_list.append(model.id)
    del model.frame_id_list[1]
    del model.frame_cache_list[1]
    return depth, actual_ids


def check_cache(model, after_index, capacity):
    expected = [0, *range(after_index - capacity + 2, after_index + 1)]
    if model.id != after_index or model.frame_id_list != expected or len(model.frame_cache_list) != capacity:
        raise RuntimeError(f"Unexpected branch state after sampled frame {after_index}")


def replay_stream(
    factory, window, protocol, *, kind, fixed_interval=None, select_interval=None, b_settings=None, label=None
):
    """Warm the official prefix, then evaluate one uninterrupted branch on Colab.

    A causal selector receives (sample_index, current_rgb) throughout the
    stream, including the prefix. Its prefix return values are ignored.
    """
    if kind not in ("official", "direct", "archived_b"):
        raise ValueError(f"Unknown replay kind {kind}")
    if kind == "direct" and (fixed_interval is None) == (select_interval is None):
        raise ValueError("Supply one fixed interval or one causal selector for a direct replay")
    if kind != "direct" and (fixed_interval is not None or select_interval is not None):
        raise ValueError("Interval selection requires a direct replay")
    capacity = protocol["cache_capacity"]
    recent = protocol["recent_frames"]
    start = window.event
    prefix_start = start - window.calibration_frames
    prefix = []
    post = []
    rows = []
    model = factory()
    with ExitStack() as stack:
        if kind == "archived_b":
            from archived_b_method import build_policy
            from run_parallel import PolicyAdapter

            if b_settings is None:
                raise ValueError("Archived B replay requires the original method settings")
            adapter = stack.enter_context(PolicyAdapter(model, build_policy(b_settings), protocol, window.sequence, "B"))
            calls = None
        else:
            adapter = None
            calls = stack.enter_context(ForwardCalls(model))
        stack.enter_context(torch.inference_mode())
        for index, rgb in enumerate(window.rgb):
            timed = index >= start
            if index == start:
                check_cache(model, index - 1, capacity)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            if timed:
                official_ids = model.frame_id_list[:2] + model.frame_id_list[-recent:]
                if calls is None:
                    adapter.encoder_calls = 0
                else:
                    calls.encodes = calls.decodes = 0
                torch.cuda.synchronize()
                tick = time.perf_counter()

            selected = fixed_interval if select_interval is None else select_interval(index, rgb)
            if timed and kind == "direct":
                prediction, actual_ids = infer_direct(model, rgb, selected, protocol)
            else:
                prediction = model.infer_video_depth_one(rgb, input_size=protocol["input_size"], device="cuda", fp32=False)
                if adapter is not None:
                    adapter.finish_frame()
                if timed:
                    actual_ids = official_ids

            if timed:
                torch.cuda.synchronize()
                latency = (time.perf_counter() - tick) * 1000
                check_cache(model, index, capacity)
                audit = {}
                if calls is not None:
                    encodes, decodes = calls.encodes, calls.decodes
                    decoded_ids = [actual_ids[1]]
                else:
                    audit = adapter.audit.pop(index)
                    actual_ids = audit["actual_reference_ids"]
                    encodes = adapter.encoder_calls
                    decodes = audit["decode_calls"]
                    decoded_ids = audit["decode_second_ids"]
                required = 2 if kind == "archived_b" else 1
                if (encodes, decodes) != (1, required):
                    raise RuntimeError(f"Wrong forward call count at sampled frame {index}")
                if len(actual_ids) != recent + 2 or actual_ids[0] != 0 or actual_ids[2:] != list(range(index - recent, index)):
                    raise RuntimeError(f"Wrong first or recent references at sampled frame {index}")
                if kind == "direct" and actual_ids[1] != index - int(selected):
                    raise RuntimeError("Selected interval differs from the actual cache read")
                rows.append({
                    **audit,
                    "sample_index": index,
                    "input": window.pairs[index],
                    "actual_reference_ids": actual_ids,
                    "official_reference_ids": official_ids,
                    "interval": index - actual_ids[1],
                    "encoder_calls": encodes,
                    "decode_calls": decodes,
                    "decode_second_ids": decoded_ids,
                    "cache_count_after_commit": len(model.frame_cache_list),
                    "latency_ms": latency,
                })

            if index >= prefix_start:
                if prediction.shape != rgb.shape[:2] or not np.isfinite(prediction).all():
                    raise RuntimeError(f"Invalid prediction at sampled frame {index}")
                destination = post if timed else prefix
                destination.append(prediction.astype(np.float32, copy=False))
        peak = torch.cuda.max_memory_allocated() / 2**20
    del model, calls, adapter
    gc.collect()
    torch.cuda.empty_cache()
    times = [row["latency_ms"] for row in rows]
    timing = {
        "mean_ms": float(np.mean(times)),
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "peak_cuda_allocated_mib": peak,
    }
    print(f"{window.sequence['name']} {label or kind}: {len(rows)} evaluation frames complete", flush=True)
    return Replay(np.stack(post), np.stack(prefix), rows, timing)


def fit_official_prefix(official, window):
    return shared_fit(official.prefix, window.targets[:window.calibration_frames])


def evaluate(window, replay, shared_previous, fit):
    """Apply the single shared calibration and include the intervention boundary."""
    pre = window.calibration_frames
    scores = scores_for_window(replay.predictions, window.targets[pre:], shared_previous, window.targets[pre - 1], fit)
    rows = [{**frame, **score} for frame, score in zip(replay.frames, scores, strict=True)]
    result = {name: float(np.mean([row[name] for row in scores])) for name in METRICS}
    return {**result, **replay.timing, "frames": len(rows)}, rows

