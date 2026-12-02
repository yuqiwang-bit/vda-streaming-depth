"""Run the official frozen VDA-S stream on one Bonn RGB-D clip, on a Colab GPU."""

import argparse
import bisect
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from zipfile import ZipFile

import cv2
import numpy as np
import torch


UPSTREAM_COMMIT = "4f5ae23172ba60fd7bc11ef671cca678842c7072"
DEPTH_FACTOR = 5000.0
MIN_DEPTH = 1e-3
MAX_DEPTH = 10.0


def json_file(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_index(archive, filename):
    matches = [name for name in archive.namelist() if PurePosixPath(name).name == filename]
    if len(matches) != 1:
        raise ValueError(f"Expected one {filename} in the Bonn archive")
    index = PurePosixPath(matches[0])
    records = []
    for line in archive.read(str(index)).decode("utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            timestamp, member = line.split()
            records.append((float(timestamp), str(index.parent / member)))
    return sorted(records)


def paired_frames(archive, tolerance):
    rgb = read_index(archive, "rgb.txt")
    depth = read_index(archive, "depth.txt")
    depth_times = [timestamp for timestamp, _ in depth]
    pairs = []
    next_depth = 0
    for rgb_time, rgb_path in rgb:
        position = bisect.bisect_left(depth_times, rgb_time, lo=next_depth)
        eligible = [i for i in (position - 1, position) if next_depth <= i < len(depth)]
        if not eligible:
            break
        index = min(eligible, key=lambda i: abs(depth_times[i] - rgb_time))
        depth_time, depth_path = depth[index]
        if abs(depth_time - rgb_time) <= tolerance:
            pairs.append({"rgb_time": rgb_time, "depth_time": depth_time,
                          "rgb_member": rgb_path, "depth_member": depth_path})
            next_depth = index + 1
    return pairs


def decode(payload, flag):
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), flag)
    if image is None:
        raise ValueError("Could not decode an image from the Bonn archive")
    return image


def load_pair(pred_path, gt_path):
    prediction = np.load(pred_path, allow_pickle=False)
    depth = cv2.imread(str(gt_path), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.shape != prediction.shape:
        raise ValueError(f"Prediction and registered depth shapes differ: {pred_path} / {gt_path}")
    target = depth.astype(np.float64) / DEPTH_FACTOR
    valid = (MIN_DEPTH < target) & (target < MAX_DEPTH)
    return np.maximum(prediction.astype(np.float64), MIN_DEPTH), target, valid


def fit_inverse_depth(paths):
    """One affine fit for the full clip, with the same valid pixels as upstream."""
    count = 0
    sum_pred = sum_target = sum_squared = sum_product = 0.0
    for pred_path, gt_path in paths:
        pred, target, valid = load_pair(pred_path, gt_path)
        x = pred[valid]
        y = 1.0 / (target[valid] + 1e-8)
        count += x.size
        sum_pred += x.sum()
        sum_target += y.sum()
        sum_squared += np.square(x).sum()
        sum_product += (x * y).sum()
    if count < 2:
        raise ValueError("Too few valid ground-truth pixels")
    variance = sum_squared - sum_pred * sum_pred / count
    if variance <= 0:
        raise ValueError("Degenerate inverse-depth prediction")
    scale = float((sum_product - sum_pred * sum_target / count) / variance)
    shift = float((sum_target - scale * sum_pred) / count)
    return scale, shift


def depth_panel(depth, valid, hi, label, shape):
    colors = np.clip(depth * 255.0 / hi, 0, 255).astype(np.uint8)
    panel = cv2.applyColorMap(colors, cv2.COLORMAP_TURBO)
    panel[~valid] = 0
    panel = cv2.resize(panel, shape)
    return label_panel(panel, label)


def label_panel(panel, label):
    panel = cv2.copyMakeBorder(panel, 32, 0, 0, 0, cv2.BORDER_CONSTANT, value=(25, 28, 32))
    cv2.putText(panel, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.51, (245, 245, 245), 1, cv2.LINE_AA)
    return panel


def measure_clip(paths, rows, archive_path, output, scale, shift):
    previous = None
    changes = []
    examples = {0, len(paths) // 2, len(paths) - 1}
    montage = []
    for i, (pred_path, gt_path) in enumerate(paths):
        pred, target, valid = load_pair(pred_path, gt_path)
        aligned = np.clip(1.0 / np.maximum(scale * pred + shift, MIN_DEPTH), MIN_DEPTH, MAX_DEPTH)
        rows[i]["valid_pixels"] = int(valid.sum())
        if valid.any():
            p = aligned[valid]
            g = target[valid]
            rows[i]["absrel"] = float(np.mean(np.abs(p - g) / g))
            rows[i]["delta1"] = float(np.mean(np.maximum(p / g, g / p) < 1.25))
        if previous is not None:
            p0, g0, mask0 = previous
            common = mask0 & valid
            if common.any():
                change_error = (aligned - p0) - (target - g0)
                value = float(np.abs(change_error[common]).mean())
                changes.append(value)
                rows[i]["temporal_change_mae_m_to_previous"] = value
        previous = aligned, target, valid
        if i in examples:
            with ZipFile(archive_path) as archive:
                rgb = decode(archive.read(rows[i]["rgb_member"]), cv2.IMREAD_COLOR)
            shape = (320, 240)
            hi = 5.0
            montage.append(np.hstack((
                label_panel(cv2.resize(rgb, shape), f"RGB | pair {rows[i]['pair_index']}"),
                depth_panel(aligned, valid, hi, "VDA-S | aligned, 0-5 m", shape),
                depth_panel(target, valid, hi, "Bonn RGB-D | 0-5 m", shape),
            )))
    if not changes:
        raise ValueError("No adjacent pairs of valid depth pixels")
    if not cv2.imwrite(str(output / "bonn_depth_comparison.jpg"), np.vstack(montage)):
        raise OSError("Could not write the result preview")
    return float(np.mean(changes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=30)
    parser.add_argument("--frames", type=int, default=110)
    parser.add_argument("--input-size", type=int, default=518)
    parser.add_argument("--tolerance-ms", type=float, default=20.0)
    args = parser.parse_args()
    if args.start < 0 or args.frames < 2 or args.input_size < 14 or args.tolerance_ms <= 0:
        parser.error("Expected nonnegative start, at least two frames, and positive size and tolerance")
    if not torch.cuda.is_available():
        raise RuntimeError("Run the baseline on a Colab CUDA GPU runtime")

    upstream = args.upstream.resolve()
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != UPSTREAM_COMMIT:
        raise ValueError(f"Expected pinned VDA source {UPSTREAM_COMMIT}, got {revision}")
    weight_path = upstream / "checkpoints/video_depth_anything_vits.pth"
    weights_hash = sha256(weight_path)
    archive_hash = sha256(args.archive)
    with ZipFile(args.archive) as archive:
        all_pairs = paired_frames(archive, args.tolerance_ms / 1000)
    selected = all_pairs[args.start:args.start + args.frames]
    if len(selected) != args.frames:
        raise ValueError(f"Requested {args.frames} pairs at {args.start}; found {len(all_pairs)} aligned pairs")

    sys.path.insert(0, str(upstream))
    sys.path.insert(0, str(upstream / "benchmark/eval"))
    from video_depth_anything.video_depth_stream import VideoDepthAnything
    from eval import eval_depthcrafter, eval_metrics

    model = VideoDepthAnything(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
    model.load_state_dict(torch.load(weight_path, map_location="cpu", weights_only=True), strict=True)
    model = model.cuda().eval()

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    preds_dir = output / "raw_inverse_depth"
    preds_dir.mkdir()
    gt_dir = output / "ground_truth_png"
    gt_dir.mkdir()

    rows = []
    paths = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    with ZipFile(args.archive) as archive, torch.inference_mode():
        for i, pair in enumerate(selected):
            rgb = cv2.cvtColor(decode(archive.read(pair["rgb_member"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            gt_bytes = archive.read(pair["depth_member"])
            gt = decode(gt_bytes, cv2.IMREAD_UNCHANGED)
            if rgb.shape[:2] != gt.shape or gt.dtype != np.uint16:
                raise ValueError(f"Expected a registered 16-bit PNG for pair {args.start + i}")
            torch.cuda.synchronize()
            start = time.perf_counter()
            pred = model.infer_video_depth_one(rgb, input_size=args.input_size, device="cuda", fp32=False)
            torch.cuda.synchronize()
            latency_ms = (time.perf_counter() - start) * 1000
            if pred.shape != gt.shape or not np.isfinite(pred).all():
                raise RuntimeError(f"Invalid depth output for pair {args.start + i}")

            pred_path = preds_dir / f"{i:04d}.npy"
            gt_path = gt_dir / f"{i:04d}.png"
            np.save(pred_path, pred.astype(np.float32, copy=False), allow_pickle=False)
            gt_path.write_bytes(gt_bytes)
            paths.append((pred_path, gt_path))
            rows.append({**pair, "pair_index": args.start + i, "prediction": pred_path.relative_to(output).as_posix(),
                         "latency_ms": latency_ms,
                         "rgb_depth_offset_ms": abs(pair["rgb_time"] - pair["depth_time"]) * 1000})
            if (i + 1) % 25 == 0 or i + 1 == args.frames:
                print(f"Inferred {i + 1}/{args.frames} frames", flush=True)

    peak_mib = torch.cuda.max_memory_allocated() / 2**20
    pred_paths, gt_paths = zip(*paths)
    settings = SimpleNamespace(max_eval_len=args.frames, max_depth_eval=MAX_DEPTH, a=0, b=480, c=0, d=640)
    official_values = eval_depthcrafter([str(p) for p in pred_paths], [str(p) for p in gt_paths],
                                       [DEPTH_FACTOR] * len(paths), settings)
    official = dict(zip(eval_metrics, official_values))

    scale, shift = fit_inverse_depth(paths)
    change_error = measure_clip(paths, rows, args.archive, output, scale, shift)
    per_frame = [row for row in rows if row["valid_pixels"] > 0]
    # Check the supplementary frame-level calculations against the official evaluator.
    np.testing.assert_allclose(
        [np.mean([row["absrel"] for row in per_frame]), np.mean([row["delta1"] for row in per_frame])],
        [official["abs_relative_difference"], official["delta1_acc"]],
        atol=2e-6, rtol=0,
    )
    warmup = min(10, len(rows) - 1)
    latencies = [row["latency_ms"] for row in rows[warmup:]]
    report = {
        "status": "complete", "method": "official_training_free_streaming", "upstream_commit": revision,
        "checkpoint": weight_path.name, "checkpoint_sha256": weights_hash,
        "dataset": "Bonn RGB-D", "sequence": args.archive.stem, "archive_sha256": archive_hash,
        "start_pair": args.start, "frame_count": len(rows), "valid_frame_count": len(per_frame),
        "rgb_depth_tolerance_ms": args.tolerance_ms,
        "max_rgb_depth_offset_ms": max(row["rgb_depth_offset_ms"] for row in rows),
        "sequence_duration_s": rows[-1]["rgb_time"] - rows[0]["rgb_time"],
        "input_size": args.input_size, "inference_precision": "CUDA autocast FP16",
        "gpu": torch.cuda.get_device_name(), "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory / 2**20,
        "python": platform.python_version(), "torch": str(torch.__version__), "torch_cuda": torch.version.cuda,
        "protocol": "single Bonn short clip, upstream evaluator, one affine inverse-depth fit per clip",
        "valid_depth_m": [MIN_DEPTH, MAX_DEPTH], "scale": scale, "shift": shift,
        "absrel": official["abs_relative_difference"], "rmse_m": official["rmse_linear"],
        "delta1": official["delta1_acc"], "temporal_change_mae_m": change_error,
        "temporal_metric_note": "Mean absolute error of adjacent depth changes on mutually valid image pixels; no reprojection",
        "timing_excluded_initial_frames": warmup,
        "latency_p50_ms": float(np.percentile(latencies, 50)),
        "latency_p95_ms": float(np.percentile(latencies, 95)),
        "latency_mean_ms": float(np.mean(latencies)),
        "peak_cuda_allocated_mib": peak_mib,
        "timing_scope": "infer_video_depth_one, includes preprocessing and CPU return; excludes PNG decoding, export, evaluation",
        "official_metric_check": "passed",
    }
    json_file(output / "frames.json", rows)
    json_file(output / "metrics.json", report)
    print("BASELINE_JSON", json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
