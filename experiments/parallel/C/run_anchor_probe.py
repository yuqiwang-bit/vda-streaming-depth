"""Paired intervention on one long-term reference in the official VDA-S stream."""

import argparse
import json
import platform
import subprocess
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from run_bonn_baseline import DEPTH_FACTOR, MAX_DEPTH, MIN_DEPTH, UPSTREAM_COMMIT, decode, json_file, label_panel, paired_frames, sha256


@dataclass
class StreamState:
    index: int
    ids: tuple
    cache: tuple


def stream_state(model):
    # The upstream appends to and deletes from these lists. A shallow list snapshot
    # keeps the tensors shared until a choice is made, without changing their content.
    return StreamState(model.id, tuple(model.frame_id_list), tuple(model.frame_cache_list))


def restore_state(model, state):
    model.id = state.index
    model.frame_id_list = list(state.ids)
    model.frame_cache_list = list(state.cache)


def read_bgr(archive, pair):
    return decode(archive.read(pair["rgb_member"]), cv2.IMREAD_COLOR)


def infer(model, archive, pair, config):
    rgb = cv2.cvtColor(read_bgr(archive, pair), cv2.COLOR_BGR2RGB)
    result = model.infer_video_depth_one(rgb, input_size=config["input_size"], device="cuda", fp32=False)
    if result.shape != rgb.shape[:2] or not np.isfinite(result).all():
        raise ValueError("Invalid inverse-depth output")
    return result.astype(np.float32, copy=False)


def local_similarity(left, right):
    return float(np.median(np.sum(left * right, axis=-1)))


def first_event(model, archive, clip, config):
    """Run the official stream until the first RGB-only gate, then keep its paired window."""
    descriptors, scores, post_predictions = [], [], []
    pre_predictions = deque(maxlen=config["shared_calibration_frames"])
    capture = {}
    original_features = model.forward_features
    grid_size = config["descriptor_grid"]

    def capture_features(image):
        features = original_features(image)
        height, width = image.shape[-2] // 14, image.shape[-1] // 14
        patches = features[-1][0][0].reshape(height, width, -1).permute(2, 0, 1).unsqueeze(0)
        pooled = F.adaptive_avg_pool2d(patches.float(), (grid_size, grid_size))[0].permute(1, 2, 0)
        capture["descriptor"] = F.normalize(pooled, dim=-1).cpu().numpy()
        return features

    model.forward_features = capture_features
    previous_eviction = None
    consecutive = 0
    selected = None
    try:
        for index, pair in enumerate(clip):
            state = stream_state(model)
            next_eviction = (state.ids[1], state.cache[1]) if len(state.ids) >= 2 else None
            prediction = infer(model, archive, pair, config)
            if model.id != index or model.frame_id_list[0] != 0:
                raise RuntimeError("Unexpected official stream or anchor indexing")
            if selected is None:
                descriptors.append(capture["descriptor"])
                if index >= config["recent_frames_for_screen"]:
                    nearby = [local_similarity(descriptors[index], descriptors[index - j])
                              for j in range(1, config["recent_frames_for_screen"] + 1)]
                    recent = float(np.median(nearby))
                    anchor = local_similarity(descriptors[index], descriptors[0])
                    row = {"index": index, "pair_index": pair["pair_index"], "anchor_similarity": anchor,
                           "recent_similarity": recent, "previous_similarity": nearby[0],
                           "candidate_index": None, "candidate_similarity": None, "eligible": False}
                    if previous_eviction is not None:
                        candidate_index, candidate_cache = previous_eviction
                        if not (0 < candidate_index < state.ids[1] and candidate_index not in state.ids):
                            raise RuntimeError("The promoted eviction must fit chronologically before the unchanged references")
                        candidate = local_similarity(descriptors[index], descriptors[candidate_index])
                        qualified = (recent >= config["min_recent_similarity"]
                                     and recent - anchor >= config["min_recent_minus_anchor"]
                                     and candidate >= config["min_candidate_similarity"]
                                     and candidate - anchor >= config["min_candidate_minus_anchor"])
                        row.update(candidate_index=candidate_index, candidate_similarity=candidate, eligible=bool(qualified))
                    scores.append(row)
                    consecutive = consecutive + 1 if row["eligible"] else 0
                    enough = (len(pre_predictions) == config["shared_calibration_frames"]
                              and len(clip) - index >= config["branch_window_frames"])
                    if consecutive >= config["consecutive_eligible"] and enough:
                        selected = {"state": state, "candidate_cache": candidate_cache, "event": row.copy(),
                                    "prefix": list(pre_predictions)}
                if selected is None:
                    pre_predictions.append(prediction)

            if selected is not None:
                post_predictions.append(prediction)
                if len(post_predictions) == config["branch_window_frames"]:
                    selected["official"] = post_predictions
                    break

            previous_eviction = None
            if next_eviction is not None and next_eviction[0] > 0 and next_eviction[0] not in model.frame_id_list:
                previous_eviction = next_eviction
            if (index + 1) % 50 == 0:
                print(f"  screened {index + 1}/{len(clip)} frames", flush=True)
    finally:
        del model.forward_features
    return selected, scores


def replay_with_replacement(model, archive, clip, selected, config):
    state = selected["state"]
    event = selected["event"]
    window = clip[event["index"]:event["index"] + config["branch_window_frames"]]
    restore_state(model, state)
    check = infer(model, archive, window[0], config)
    expected = selected["official"][0]
    np.testing.assert_allclose(check, expected, rtol=0, atol=1e-6)
    replay_error = float(np.max(np.abs(check - expected)))

    restore_state(model, state)
    # The alternative is the frame evicted immediately before the chosen input.
    # Promoting it changes only slot zero and leaves the original temporal order.
    model.frame_id_list[0] = event["candidate_index"]
    model.frame_cache_list[0] = selected["candidate_cache"]
    if tuple(model.frame_id_list[1:]) != state.ids[1:] or len(model.frame_cache_list) != len(state.cache):
        raise RuntimeError("Reference replay changed another cache slot or capacity")
    if model.frame_id_list != sorted(set(model.frame_id_list)):
        raise RuntimeError("The replacement made the cache out of order or introduced a duplicate")
    ids_after = list(model.frame_id_list)
    replacement = []
    for pair in window:
        replacement.append(infer(model, archive, pair, config))
        if model.frame_id_list[0] != event["candidate_index"] or len(model.frame_cache_list) != len(state.cache):
            raise RuntimeError("The branch did not keep the chosen anchor and cache capacity")
    return replacement, replay_error, ids_after


def load_ground_truth(archive, pair, shape):
    png = decode(archive.read(pair["depth_member"]), cv2.IMREAD_UNCHANGED)
    if png.dtype != np.uint16 or png.shape != shape:
        raise ValueError("Expected registered uint16 Bonn depth")
    return png.astype(np.float64) / DEPTH_FACTOR


def validity(depth):
    return (depth > MIN_DEPTH) & (depth < MAX_DEPTH)


def shared_fit(raw_frames, targets):
    # Use only the common pre-intervention predictions to set the scale.
    n = 0
    sx = sy = sxx = sxy = 0.0
    for frame, target in zip(raw_frames, targets, strict=True):
        mask = validity(target)
        x = np.maximum(frame[mask].astype(np.float64), MIN_DEPTH)
        y = 1.0 / (target[mask] + 1e-8)
        n += x.size
        sx += x.sum()
        sy += y.sum()
        sxx += np.square(x).sum()
        sxy += (x * y).sum()
    if n < 2:
        raise ValueError("No valid calibration data")
    denom = sxx - sx * sx / n
    if denom <= 0:
        raise ValueError("Degenerate calibration predictions")
    scale = float((sxy - sx * sy / n) / denom)
    shift = float((sy - scale * sx) / n)
    if not np.isfinite([scale, shift]).all() or scale <= 0:
        raise ValueError("Invalid relative-depth calibration")
    return scale, shift


def calibrated_depth(raw, scale, shift):
    disparity = scale * np.maximum(raw.astype(np.float64), MIN_DEPTH) + shift
    return np.clip(1.0 / np.maximum(disparity, MIN_DEPTH), MIN_DEPTH, MAX_DEPTH)


def scores_for_window(raw, targets, last_raw, last_target, fit):
    rows = []
    previous_prediction = calibrated_depth(last_raw, *fit)
    previous_target = last_target
    for prediction, target in zip(raw, targets, strict=True):
        aligned = calibrated_depth(prediction, *fit)
        valid = validity(target)
        common = valid & validity(previous_target)
        if not valid.any() or not common.any():
            raise ValueError("A post-intervention frame does not have evaluable ground truth")
        absrel = np.mean(np.abs(aligned[valid] - target[valid]) / target[valid])
        change_residual = (aligned - previous_prediction) - (target - previous_target)
        change = np.abs(change_residual[common]).mean()
        rows.append({"absrel": float(absrel), "temporal_change_mae_m": float(change),
                     "valid_pixels": int(valid.sum()), "common_valid_pixels": int(common.sum())})
        previous_prediction, previous_target = aligned, target
    return rows


def write_event_preview(archive, clip, event, path):
    frames = [0, event["candidate_index"], event["index"]]
    labels = ["Official long reference", "Promoted reference", "First evaluated input"]
    views = [label_panel(cv2.resize(read_bgr(archive, clip[i]), (320, 240)), f"{name} | sampled {i}")
             for i, name in zip(frames, labels, strict=True)]
    if not cv2.imwrite(str(path), np.hstack(views)):
        raise OSError(f"Could not write {path}")


def run_sequence(model_factory, archive_path, output, config):
    tag = archive_path.stem
    with ZipFile(archive_path) as archive:
        pairs = paired_frames(archive, config["rgb_depth_tolerance_ms"] / 1000)
        for i, pair in enumerate(pairs):
            pair["pair_index"] = i
        attempts = []
        for stride in config["scan_stride_order"]:
            print(f"{tag}: screening at stride {stride}", flush=True)
            clip = pairs[::stride]
            model = model_factory()
            with torch.inference_mode():
                selected, screen = first_event(model, archive, clip, config)
            json_file(output / f"{tag}_screen_stride{stride}.json", screen)
            attempts.append({"stride": stride, "frames_available": len(clip), "samples_scored": len(screen),
                             "eligible_samples": sum(row["eligible"] for row in screen)})
            if selected is None:
                del model
                torch.cuda.empty_cache()
                continue

            event = selected["event"]
            index = event["index"]
            end = index + config["branch_window_frames"]
            print(f"{tag}: event {index}, candidate {event['candidate_index']}, replaying paired window", flush=True)
            with torch.inference_mode():
                changed, replay_error, after_ids = replay_with_replacement(model, archive, clip, selected, config)
            shape = changed[0].shape
            before = index - config["shared_calibration_frames"]
            pre_targets = [load_ground_truth(archive, pair, shape) for pair in clip[before:index]]
            post_targets = [load_ground_truth(archive, pair, shape) for pair in clip[index:end]]
            fit = shared_fit(selected["prefix"], pre_targets)
            control_scores = scores_for_window(selected["official"], post_targets, selected["prefix"][-1], pre_targets[-1], fit)
            changed_scores = scores_for_window(changed, post_targets, selected["prefix"][-1], pre_targets[-1], fit)

            per_frame = [{"offset": j, "input": pair, "official": control, "replacement": replacement}
                         for j, (pair, control, replacement) in enumerate(zip(clip[index:end], control_scores, changed_scores, strict=True))]
            json_file(output / f"{tag}_paired_frames.json", per_frame)
            write_event_preview(archive, clip, event, output / f"{tag}_reference_preview.jpg")
            np.savez_compressed(output / f"{tag}_paired_raw.npz", official=np.stack(selected["official"]),
                                replacement=np.stack(changed), shared_previous=selected["prefix"][-1])

            metrics = {}
            for key in ("absrel", "temporal_change_mae_m"):
                official = float(np.mean([row[key] for row in control_scores]))
                replacement = float(np.mean([row[key] for row in changed_scores]))
                metrics[key] = {"official": official, "replacement": replacement,
                                "relative_change_percent": (replacement / official - 1) * 100}
            report = {
                "sequence": tag, "status": "compared", "archive_sha256": sha256(archive_path),
                "stride": stride, "screen_attempts": attempts, "event": event,
                "candidate_pair_index": clip[event["candidate_index"]]["pair_index"],
                "event_time_s_since_start": clip[index]["rgb_time"] - clip[0]["rgb_time"],
                "calibration_pair_range": [clip[before]["pair_index"], clip[index - 1]["pair_index"]],
                "evaluation_pair_range": [clip[index]["pair_index"], clip[end - 1]["pair_index"]],
                "calibration_scale": fit[0], "calibration_shift": fit[1], "evaluation_frames": len(per_frame),
                "cache_ids_before": list(selected["state"].ids), "cache_ids_after": after_ids,
                "unmodified_replay_max_abs": replay_error, "metrics": metrics,
            }
            print("SEQUENCE_JSON", json.dumps(report, allow_nan=False), flush=True)
            return report
        return {"sequence": tag, "status": "no_qualifying_event", "screen_attempts": attempts}


def plot_results(output, videos):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not videos:
        return
    figure, axes = plt.subplots(2, len(videos), figsize=(6 * len(videos), 5.5), squeeze=False, sharex=True)
    for col, video in enumerate(videos):
        tag = video["sequence"]
        rows = json.loads((output / f"{tag}_paired_frames.json").read_text())
        axes[0, col].set_title(tag.removeprefix("rgbd_bonn_").replace("_", " "))
        for row, (metric, ylabel) in enumerate((("absrel", "AbsRel"), ("temporal_change_mae_m", "Depth-change MAE (m)"))):
            ax = axes[row, col]
            ax.plot([r["official"][metric] for r in rows], label="Official", color="#315d9a", linewidth=2)
            ax.plot([r["replacement"][metric] for r in rows], label="Replace one reference", color="#c15c31", linewidth=2)
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.2)
        axes[1, col].set_xlabel("Frame offset from replacement")
    axes[0, 0].legend(frameon=False, fontsize=9)
    figure.tight_layout()
    figure.savefig(output / "paired_errors.png", dpi=170, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("archives", type=Path, nargs=2)
    args = parser.parse_args()
    config = json.loads(args.protocol.read_text())
    if [path.stem for path in args.archives] != config["dataset_sequences"]:
        raise ValueError("Pass the two development archives in protocol order")
    if not torch.cuda.is_available():
        raise RuntimeError("Use a CUDA GPU runtime in Colab")
    repo = args.upstream.resolve()
    sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    if sha != UPSTREAM_COMMIT:
        raise ValueError(f"Expected official VDA commit {UPSTREAM_COMMIT}, received {sha}")
    subprocess.run(["git", "-C", str(repo), "diff", "--exit-code", "HEAD"], check=True)
    weights = repo / "checkpoints/video_depth_anything_vits.pth"
    weight_hash = sha256(weights)
    if weight_hash != "13379300b739e659f076a59d52e9801bd8d38c541a7e71f73bbca4dcfb013609":
        raise ValueError("Unexpected VDA-S checkpoint digest")

    sys.path.insert(0, str(repo))
    from video_depth_anything.video_depth_stream import VideoDepthAnything
    state_dict = torch.load(weights, map_location="cpu", weights_only=True)

    def model_factory():
        model = VideoDepthAnything(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
        model.load_state_dict(state_dict, strict=True)
        return model.cuda().eval()

    args.output.mkdir(parents=True, exist_ok=False)
    json_file(args.output / "protocol.json", config)
    videos = []
    for archive_path in args.archives:
        videos.append(run_sequence(model_factory, archive_path, args.output, config))
        torch.cuda.empty_cache()
    compared = [video for video in videos if video["status"] == "compared"]
    tolerance = config["decision_relative_change_percent"]
    supports = []
    for video in compared:
        deltas = [pair["relative_change_percent"] for pair in video["metrics"].values()]
        supports.append(min(deltas) <= -tolerance and max(deltas) <= tolerance)
    proceed = len(compared) == 2 and all(supports)
    result = {
        "status": "complete" if len(compared) == 2 else "insufficient_qualifying_events",
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "python": platform.python_version(), "upstream": sha, "checkpoint_sha256": weight_hash,
        "metric_protocol": "Shared affine inverse-depth fit on 30 identical pre-event predictions, evaluated on 20 following frames",
        "temporal_protocol": "Pixelwise MAE of adjacent aligned depth changes vs. true changes, including the event boundary",
        "videos": videos, "local_selection_four_group": "proceed" if proceed else "defer",
        "cut_reset": "defer; tested events retain recent-frame relevance, and reset was outside the intervention",
    }
    json_file(args.output / "paired_probe_summary.json", result)
    plot_results(args.output, compared)
    print("PROBE_JSON", json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
