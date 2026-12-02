"""Align archived VDA B predictions to official inverse depth and score held-out frames."""

import argparse
import csv
import json
import platform
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_anchor_probe import load_ground_truth, scores_for_window
from run_bonn_baseline import MIN_DEPTH, decode, json_file, paired_frames, sha256


METRICS = (
    ("absrel", "AbsRel"),
    ("temporal_change_mae_m", "Depth-change MAE (m)"),
)
BRANCHES = (
    ("official", "Official", "#1e293b"),
    ("method", "B", "#ca582b"),
    ("aligned", "B aligned", "#0f8178"),
)
SEQUENCE_LABELS = {
    "rgbd_bonn_kidnapping_box": "Kidnapping box",
    "rgbd_bonn_person_tracking": "Person tracking",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_file(path, expected_hash, expected_bytes=None):
    actual_bytes = path.stat().st_size
    actual_hash = sha256(path)
    if actual_hash != expected_hash or (expected_bytes is not None and actual_bytes != expected_bytes):
        raise ValueError(f"Unexpected bytes or SHA-256 for {path}")
    return {"path": str(path.resolve()), "bytes": actual_bytes, "sha256": actual_hash}


def load_raw(archive, name, expected_bytes, expected_frames):
    member = f"results/{name}_raw.npz"
    if archive.getinfo(member).file_size != expected_bytes:
        raise ValueError(f"Unexpected length for {member}")
    with np.load(BytesIO(archive.read(member)), allow_pickle=False) as arrays:
        raw = {key: arrays[key] for key in ("official", "method", "shared_previous")}
    official, method, previous = (raw[key] for key in ("official", "method", "shared_previous"))
    if official.ndim != 3 or official.shape != method.shape or official.shape != (expected_frames, *previous.shape):
        raise ValueError(f"Unexpected prediction shapes in {member}")
    for key, array in raw.items():
        if array.dtype != np.float32 or not np.isfinite(array).all() or np.any(array < 0):
            raise ValueError(f"Expected finite nonnegative float32 predictions in {member}, {key}")
    return raw


def fit_alignment(source, target):
    """Fit one positive affine map over all prediction pixels provided by the caller."""
    if source.shape != target.shape or source.size < 2:
        raise ValueError("Inverse-depth predictions must have matching nonempty shapes")
    x = np.array(source, dtype=np.float64, copy=True).ravel()
    y = np.array(target, dtype=np.float64, copy=True).ravel()
    x_mean, y_mean = float(x.mean()), float(y.mean())
    x -= x_mean
    y -= y_mean
    variance = x @ x
    if not np.isfinite(variance) or variance <= 0.0:
        raise ValueError("Degenerate inverse depth in the alignment fit")
    scale = float((x @ y) / variance)
    shift = y_mean - scale * x_mean
    if scale <= 0.0 or not np.isfinite([scale, shift]).all():
        raise ValueError(f"Alignment requires a finite positive slope, got {scale}, {shift}")
    return scale, shift


def apply_alignment(frames, coefficients):
    scale, shift = coefficients
    return frames.astype(np.float64) * scale + shift


def rebuild_targets(path, protocol, sequence, metadata, shape, example_offset):
    with ZipFile(path) as archive:
        pairs = paired_frames(archive, protocol["rgb_depth_tolerance_ms"] / 1000)
        event = sequence["event_index"]
        stride = sequence["stride"]
        event_pair = event * stride
        if event_pair != sequence["event_pair_index"]:
            raise ValueError("Event pair differs from the archived protocol")
        previous_target = load_ground_truth(archive, pairs[event_pair - stride], shape)
        targets = []
        for offset, row in enumerate(metadata):
            index = event + offset
            pair_index = index * stride
            pair = pairs[pair_index]
            if row["sample_index"] != index or row["input"] != {**pair, "pair_index": pair_index}:
                raise ValueError(f"RGB-D pair differs from the archive at frame {index}")
            targets.append(load_ground_truth(archive, pair, shape))
        rgb_member = pairs[(event + example_offset) * stride]["rgb_member"]
        rgb = cv2.cvtColor(decode(archive.read(rgb_member), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return previous_target, targets, rgb


def verify_archived_scores(raw, targets, previous_target, calibration, metadata, archived, atol):
    checks = {}
    for branch in ("official", "method"):
        scores = scores_for_window(raw[branch], targets, raw["shared_previous"], previous_target, calibration)
        checks[branch] = {}
        for key, _ in METRICS:
            rebuilt = np.array([row[key] for row in scores])
            recorded = np.array([row[branch][key] for row in metadata])
            np.testing.assert_allclose(rebuilt, recorded, atol=atol, rtol=0)
            np.testing.assert_allclose(rebuilt.mean(), archived["metrics"][key][branch], atol=atol, rtol=0)
            checks[branch][key] = {"max_abs_per_frame": float(np.max(np.abs(rebuilt - recorded))),
                                   "abs_window_mean": float(abs(rebuilt.mean() - archived["metrics"][key][branch]))}
        for rebuilt, recorded in zip(scores, metadata, strict=True):
            for key in ("valid_pixels", "common_valid_pixels"):
                if rebuilt[key] != recorded[branch][key]:
                    raise ValueError(f"Ground-truth validity differs for {branch}, {key}")
    return checks


def held_scores(predictions, targets, count, calibration):
    # Include the fit-to-holdout temporal step for each branch using its own predecessor.
    return scores_for_window(predictions[count:], targets[count:], predictions[count - 1],
                             targets[count - 1], calibration)


def check_controls(official, targets, count, calibration, config, expected_scores):
    source_scale = config["synthetic_source_transform"]["scale"]
    source_shift = config["synthetic_source_transform"]["shift"]
    transformed = apply_alignment(official, (source_scale, source_shift))
    cases = (
        ("official_to_self", official, (1.0, 0.0), 0.0),
        ("known_affine_recovery", transformed, (1.0 / source_scale, -source_shift / source_scale),
         config["synthetic_atol"]),
    )
    audit = {}
    for name, source, expected, atol in cases:
        fit = fit_alignment(source[:count], official[:count])
        mapped = apply_alignment(source, fit)
        np.testing.assert_allclose(fit, expected, atol=atol, rtol=0)
        np.testing.assert_allclose(mapped[count - 1:], official[count - 1:], atol=atol, rtol=0)
        rebuilt_scores = held_scores(mapped, targets, count, calibration)
        differences = {}
        for key, _ in METRICS:
            rebuilt = np.array([row[key] for row in rebuilt_scores])
            reference = np.array([row[key] for row in expected_scores])
            np.testing.assert_allclose(rebuilt, reference, atol=atol, rtol=0)
            differences[key] = float(np.max(np.abs(rebuilt - reference)))
        audit[name] = {
            "fitted_scale_shift": fit,
            "expected_scale_shift": expected,
            "failed_tolerance_if_above": atol,
            "max_abs_inverse_depth_with_predecessor": float(np.max(np.abs(mapped[count - 1:] - official[count - 1:]))),
            "max_abs_heldout_scores": differences,
        }
    return audit


def metric_comparison(official, method, aligned):
    before = method - official
    after = aligned - official
    return {
        "official": official,
        "method": method,
        "aligned": aligned,
        "method_minus_official": before,
        "aligned_minus_official": after,
        "method_relative_to_official_percent": 100 * before / official if official else None,
        "aligned_relative_to_official_percent": 100 * after / official if official else None,
        "aligned_minus_method": aligned - method,
        "abs_gap_reduction_percent": 100 * (1 - abs(after) / abs(before)) if before else None,
    }


def residual_stats(values):
    return {
        "mean_signed": float(values.mean()),
        "mae": float(np.abs(values).mean()),
        "rmse": float(np.sqrt(np.square(values).mean())),
        "p95_abs": float(np.percentile(np.abs(values), 95)),
        "mean_frame_spatial_std": float(values.std(axis=(-2, -1)).mean()),
        "std_frame_mean_signed": float(values.mean(axis=(-2, -1)).std()),
    }


def summarize_residuals(values, tiles):
    rows = np.array_split(values, tiles, axis=1)
    return {
        **residual_stats(values),
        "tile_mean_signed": [[float(tile.mean()) for tile in np.array_split(row, tiles, axis=2)] for row in rows],
        "tile_mae": [[float(np.abs(tile).mean()) for tile in np.array_split(row, tiles, axis=2)] for row in rows],
    }


def run_video(sequence, archived, metadata, raw, protocol, config, path):
    name = sequence["name"]
    event = sequence["event_index"]
    count = config["fit_frames"]
    window = protocol["evaluation_frames"]
    if (len(metadata) != window or archived["frames"] != window or archived["start_sample"] != event
            or archived["sequence"] != name or archived["stride"] != sequence["stride"]):
        raise ValueError(f"Archived metadata shape differs for {name}")
    official = raw["official"]
    method = raw["method"]
    coefficients = fit_alignment(method[:count], official[:count])
    aligned = apply_alignment(method, coefficients)
    before = method[count:].astype(np.float64) - official[count:]
    after = aligned[count:] - official[count:]
    image_offset = count + (config["heldout_frames"] - 1) // 2
    calibration = tuple(archived["shared_scale_shift"])
    if len(calibration) != 2 or not np.isfinite(calibration).all() or calibration[0] <= 0:
        raise ValueError(f"Invalid archived pre-intervention calibration for {name}")
    previous_target, targets, rgb = rebuild_targets(path, protocol, sequence, metadata, official.shape[1:], image_offset)
    archived_check = verify_archived_scores(raw, targets, previous_target, calibration, metadata,
                                           archived, config["archived_metric_atol"])
    scores = {branch: held_scores(pred, targets, count, calibration)
              for branch, pred in (("official", official), ("method", method), ("aligned", aligned))}
    checks = check_controls(official, targets, count, calibration, config, scores["official"])

    rows = []
    for index in range(config["heldout_frames"]):
        archived_frame = metadata[count + index]
        row = {
            "sequence": name,
            "sample_index": archived_frame["sample_index"],
            "pair_index": archived_frame["input"]["pair_index"],
            "predecessor_sample_index": archived_frame["sample_index"] - 1,
            "official_second_id": archived_frame["decision"]["official_second_id"],
            "method_second_id": archived_frame["decision"]["selected_second_id"],
            "valid_pixels": scores["official"][index]["valid_pixels"],
            "common_valid_pixels": scores["official"][index]["common_valid_pixels"],
        }
        for branch, _, _ in BRANCHES:
            for key, _ in METRICS:
                row[f"{branch}_{key}"] = scores[branch][index][key]
        for branch, residual in (("method", before[index]), ("aligned", after[index])):
            row[f"{branch}_inverse_mean_signed"] = float(residual.mean())
            row[f"{branch}_inverse_mae"] = float(np.abs(residual).mean())
            row[f"{branch}_inverse_rmse"] = float(np.sqrt(np.square(residual).mean()))
            row[f"{branch}_inverse_spatial_std"] = float(residual.std())
        rows.append(row)

    metrics = {}
    for key, _ in METRICS:
        means = [float(np.mean([row[f"{branch}_{key}"] for row in rows])) for branch, _, _ in BRANCHES]
        metrics[key] = metric_comparison(*means)
    fit_before = method[:count].astype(np.float64) - official[:count]
    fit_after = aligned[:count] - official[:count]
    summary = {
        "sequence": name,
        "shape": list(official.shape[1:]),
        "fitted_scale_shift": coefficients,
        "archived_pre_intervention_scale_shift": calibration,
        "fit_sample_indices": list(range(event, event + count)),
        "heldout_sample_indices": [row["sample_index"] for row in rows],
        "first_temporal_predecessor_sample_index": event + count - 1,
        "fitted_prediction_pixel_count": int(method[:count].size),
        "fit_window_inverse_rmse": {"method": residual_stats(fit_before)["rmse"],
                                    "aligned": residual_stats(fit_after)["rmse"]},
        "metrics": metrics,
        "heldout_inverse_residual": {"method": summarize_residuals(before, config["spatial_tiles_per_side"]),
                                     "aligned": summarize_residuals(after, config["spatial_tiles_per_side"])},
        "aligned_heldout_below_shared_raw_floor_fraction": float(np.count_nonzero(aligned[count:] < MIN_DEPTH)
                                                                 / aligned[count:].size),
        "spatial_plot_sample_index": event + image_offset,
    }
    visual = {"sequence": name, "sample_index": event + image_offset, "rgb": rgb,
              "before": before[image_offset - count], "after": after[image_offset - count]}
    return summary, rows, {"archived_scores": archived_check, **checks}, visual


def plot_metrics(path, grouped_rows):
    figure, axes = plt.subplots(len(grouped_rows), 2, figsize=(11.0, 6.5), layout="constrained", squeeze=False)
    for row_index, (name, rows) in enumerate(grouped_rows.items()):
        samples = [row["sample_index"] for row in rows]
        for col_index, (key, label) in enumerate(METRICS):
            ax = axes[row_index, col_index]
            official = np.array([row[f"official_{key}"] for row in rows])
            ax.axhline(0, color=BRANCHES[0][2], linewidth=1, label="Official")
            for branch, legend, color in BRANCHES[1:]:
                error = np.array([row[f"{branch}_{key}"] for row in rows])
                aligned = branch == "aligned"
                ax.plot(samples, error - official, color=color, linewidth=1.5,
                        marker="^" if aligned else "s", markersize=3,
                        linestyle="--" if aligned else "-", label=legend)
            ax.set_title(f"{SEQUENCE_LABELS[name]} · {label}", loc="left")
            ax.set_xlabel("Sampled frame index (0-based)")
            ax.set_ylabel(f"Difference in {label}")
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
            ax.grid(axis="y", linewidth=0.6, alpha=0.35)
            if row_index == 0 and col_index == 0:
                ax.legend(frameon=False, fontsize=9)
    figure.suptitle("Depth error differences from official on 15 held-out frames per clip",
                    x=0.02, ha="left", fontsize=15)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def plot_residuals(path, visuals, percentile):
    figure, axes = plt.subplots(len(visuals), 3, figsize=(11.5, 6.7), layout="constrained", squeeze=False)
    limit = float(np.percentile(np.concatenate([np.abs(item[key]).ravel()
                                              for item in visuals for key in ("before", "after")]), percentile))
    if limit == 0.0:
        limit = 1.0
    for row, item in enumerate(visuals):
        image, before, after = axes[row]
        image.imshow(item["rgb"])
        image.set_title(f"{SEQUENCE_LABELS[item['sequence']]} · frame {item['sample_index']}", loc="left")
        before.imshow(item["before"], cmap="RdBu_r", vmin=-limit, vmax=limit)
        artist = after.imshow(item["after"], cmap="RdBu_r", vmin=-limit, vmax=limit)
        if row == 0:
            before.set_title("B minus official")
            after.set_title("Aligned B minus official")
        for ax in axes[row]:
            ax.set_axis_off()
    figure.colorbar(artist, ax=axes[:, 1:], shrink=0.78, extend="both",
                    label=f"Signed inverse-depth residual (model units, clipped at P{percentile})")
    figure.suptitle("Spatial residuals at the middle held-out frame", x=0.02, ha="left", fontsize=15)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "b-results", "data-dir", "protocol", "config", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--runtime-name", required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    protocol_verification = verify_file(args.protocol, config["protocol_sha256"])
    protocol = read_json(args.protocol)
    count = config["fit_frames"]
    if (config["version"] != 1 or count != 5 or config["heldout_frames"] != 15
            or protocol["evaluation_frames"] != 20 or protocol["calibration_frames"] != 30):
        raise ValueError("Expected five alignment frames, 15 held-out frames and archived pre30 calibration")
    inputs = {
        "protocol": protocol_verification,
        "prediction_archive": verify_file(args.archive, config["prediction_archive"]["sha256"],
                                          config["prediction_archive"]["bytes"]),
        "b_results": {name: verify_file(args.b_results / name, digest)
                      for name, digest in config["b_results_sha256"].items()},
        "bonn_archives": {},
    }
    archive_summary = read_json(args.b_results / "summary.json")
    if archive_summary["status"] != "complete" or archive_summary["label"] != "B":
        raise ValueError("Expected an archived complete B run")
    args.output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    print(f"Started {started} on {args.runtime_name}", flush=True)
    print(f"Verified B ZIP sha256={inputs['prediction_archive']['sha256']}", flush=True)
    grouped_rows, verification = {}, {}
    videos, visuals = [], []
    with ZipFile(args.archive) as archive:
        names = sorted(f"results/{name}_raw.npz" for name in config["prediction_archive"]["entries"])
        if sorted(archive.namelist()) != names:
            raise ValueError("Unexpected B archive entries")
        for sequence, archived in zip(protocol["sequences"], archive_summary["videos"], strict=True):
            name = sequence["name"]
            path = args.data_dir / f"{name}.zip"
            inputs["bonn_archives"][name] = verify_file(path, sequence["sha256"])
            metadata = read_json(args.b_results / f"{name}_frames.json")
            raw = load_raw(archive, name, config["prediction_archive"]["entries"][name],
                           protocol["evaluation_frames"])
            video, rows, checks, visual = run_video(sequence, archived, metadata, raw, protocol, config, path)
            videos.append(video)
            visuals.append(visual)
            grouped_rows[name] = rows
            verification[name] = checks
            print(f"Verified, fitted and evaluated {name}, scale/shift={video['fitted_scale_shift']}", flush=True)
            print(json.dumps(video["metrics"]), flush=True)
            del raw

    all_rows = [row for rows in grouped_rows.values() for row in rows]
    with (args.output / "per_frame.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    plot_metrics(args.output / "heldout_metrics.png", grouped_rows)
    plot_residuals(args.output / "spatial_residuals.png", visuals, config["residual_map_clip_percentile"])
    json_file(args.output / "verification.json", {"status": "passed", "videos": verification})
    json_file(args.output / "summary.json", {
        "status": "complete",
        "runtime": args.runtime_name,
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "execution": "Colab CPU offline diagnostic, with no model inference",
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "opencv": cv2.__version__, "matplotlib": matplotlib.__version__},
        "input_files": inputs,
        "config_sha256": sha256(args.config),
        "source_sha256": {name: sha256(Path(__file__).with_name(name))
                          for name in ("diagnose_scale.py", "run_anchor_probe.py", "run_bonn_baseline.py")},
        "videos": videos,
    })
    print(f"Finished {datetime.now(timezone.utc).isoformat()} and saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
