"""Gate and benchmark all 12 fixed VDA-S intervals on the frozen Bonn development windows."""

import argparse
import csv
from hashlib import sha256 as sha256_bytes
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from fixed_stream import (
    INTERVALS, METRICS, create_factory, environment, evaluate, fit_official_prefix, load_window, replay_stream,
)
from run_anchor_probe import scores_for_window
from run_bonn_baseline import json_file, sha256


SOURCE = Path(__file__).resolve().parent
ARCHIVE_META = SOURCE / "archive_b_metadata"
PROTOCOL_DIGEST = "44177ba83d8571f2e48cd23c4a7323c81f38ca398afe7e5ebe3118fc25d3625c"
ARCHIVE_SUMMARY_DIGEST = "6feb2d53f37a5c8f2f25f56f551fc66a681779ee6f101f03514dd71f3d7dca0b"
ARCHIVE_FRAMES_DIGESTS = {
    "rgbd_bonn_kidnapping_box": "bf3f03af29cb7998b04d0505d7f8d79f900f5a490647560463dbee37a632246b",
    "rgbd_bonn_person_tracking": "51a27f93fa49ea82acb1a592e19478f23824eb1afe6748d6ec06246c646eaab7",
}
PERFORMANCE = ("mean_ms", "p50_ms", "p95_ms", "peak_cuda_allocated_mib")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verified_json(path, expected_hash):
    if sha256(path) != expected_hash:
        raise ValueError(f"Frozen source hash disagrees for {path}")
    return read_json(path)


def load_archived_arrays(args, sequence, window):
    stem = f"{sequence}_raw.npz"
    manifest = read_json(ARCHIVE_META / "prediction_hashes.json")
    info = manifest["files"][stem]
    if args.archive_b_zip:
        with ZipFile(args.archive_b_zip) as archive:
            payload = archive.read(f"results/{stem}")
    else:
        payload = (args.archive_b_root / stem).read_bytes()
    if len(payload) != info["bytes"] or sha256_bytes(payload).hexdigest() != info["sha256"]:
        raise ValueError(f"Archived B predictions differ from the independently exported {stem}")
    with np.load(BytesIO(payload), allow_pickle=False) as raw:
        result = {key: raw[key] for key in ("official", "method", "shared_previous")}
    height, width = window.rgb[window.event].shape[:2]
    for key, prediction in result.items():
        shape = (height, width) if key == "shared_previous" else (window.frames, height, width)
        if prediction.shape != shape or prediction.dtype != np.float32 or not np.isfinite(prediction).all():
            raise ValueError(f"Invalid archived B predictions in {stem}: {key}")
    return result


def frame_differences(left, right):
    if left.shape != right.shape:
        raise ValueError("Cannot compare disparities with different shapes")
    return np.asarray([
        float(np.abs(np.subtract(a, b, dtype=np.float64)).max()) for a, b in zip(left, right, strict=True)
    ])


def comparison_report(differences):
    return {
        "max_abs_inverse_depth_difference": float(differences.max()),
        "exact_frames": int(np.count_nonzero(differences == 0)),
        "per_frame_max_abs_inverse_depth_difference": differences.tolist(),
    }


def ids(replay):
    return [frame["actual_reference_ids"] for frame in replay.frames]


def gate_route(primary, repeated, direct, archived_prediction, archive_ids):
    native = frame_differences(primary.predictions, repeated.predictions)
    direct_primary = frame_differences(direct.predictions, primary.predictions)
    direct_repeated = frame_differences(direct.predictions, repeated.predictions)
    archived_primary = frame_differences(archived_prediction, primary.predictions)
    archived_repeated = frame_differences(archived_prediction, repeated.predictions)
    archived_direct = frame_differences(archived_prediction, direct.predictions)
    same_card_ok = np.maximum(direct_primary, direct_repeated) <= native
    native_archive_envelope = np.maximum(archived_primary, archived_repeated)
    archive_ok = archived_direct <= native_archive_envelope
    id_match = [a == b == c == d for a, b, c, d in zip(
        ids(primary), ids(repeated), ids(direct), archive_ids, strict=True
    )]
    prefix_primary_repeated = frame_differences(primary.prefix, repeated.prefix)
    prefix_direct_primary = frame_differences(direct.prefix, primary.prefix)
    prefix_direct_repeated = frame_differences(direct.prefix, repeated.prefix)
    prefix_ok = np.maximum(prefix_direct_primary, prefix_direct_repeated) <= prefix_primary_repeated
    return {
        "passed": bool(same_card_ok.all() and archive_ok.all() and all(id_match) and prefix_ok.all()),
        "actual_reference_ids_match": id_match,
        "same_runtime_native_repeat": comparison_report(native),
        "direct_to_same_runtime_native": comparison_report(direct_primary),
        "direct_to_same_runtime_native_repeat": comparison_report(direct_repeated),
        "archive_to_same_runtime_native": comparison_report(archived_primary),
        "archive_to_same_runtime_native_repeat": comparison_report(archived_repeated),
        "archive_to_direct": comparison_report(archived_direct),
        "same_runtime_repeat_envelope_passed_by_frame": same_card_ok.tolist(),
        "archive_native_envelope_passed_by_frame": archive_ok.tolist(),
        "prefix_native_repeat": comparison_report(prefix_primary_repeated),
        "prefix_direct_to_native": comparison_report(prefix_direct_primary),
        "prefix_direct_to_native_repeat": comparison_report(prefix_direct_repeated),
        "prefix_repeat_envelope_passed_by_frame": prefix_ok.tolist(),
    }


def perform_gate(args, window, factory, protocol, config, archive_summary):
    source = window.sequence
    sequence = source["name"]
    archived = load_archived_arrays(args, sequence, window)
    archived_frames = verified_json(ARCHIVE_META / f"{sequence}_frames.json", ARCHIVE_FRAMES_DIGESTS[sequence])
    if len(archived_frames) != window.frames:
        raise ValueError("Archived B window has the wrong frame count")
    for index, row in enumerate(archived_frames, start=window.event):
        if row["sample_index"] != index or row["input"] != window.pairs[index]:
            raise ValueError("Archived B uses a different RGB/depth pair or sample index")

    official = replay_stream(factory, window, protocol, kind="official")
    official_repeat = replay_stream(factory, window, protocol, kind="official", label="official repeat")
    b = replay_stream(factory, window, protocol, kind="archived_b", b_settings=config)
    b_repeat = replay_stream(factory, window, protocol, kind="archived_b", b_settings=config, label="archived B repeat")
    fixed41 = replay_stream(factory, window, protocol, kind="direct", fixed_interval=41, label="k=41")
    fixed35 = replay_stream(factory, window, protocol, kind="direct", fixed_interval=35, label="k=35")

    fit = fit_official_prefix(official, window)
    fit_repeat = fit_official_prefix(official_repeat, window)
    old_fit = archive_summary["shared_scale_shift"]
    old_scores_check = {}
    pre = window.calibration_frames
    for key in ("official", "method"):
        archived_scores = scores_for_window(
            archived[key], window.targets[pre:], archived["shared_previous"], window.targets[pre - 1], old_fit
        )
        old_scores_check[key] = {}
        for name in METRICS:
            scores = np.asarray([score[name] for score in archived_scores])
            previous_scores = np.asarray([row[key][name] for row in archived_frames])
            np.testing.assert_allclose(scores, previous_scores, atol=1e-12, rtol=0)
            np.testing.assert_allclose(float(scores.mean()), archive_summary["metrics"][name][key], atol=1e-12, rtol=0)
            old_scores_check[key][name] = float(np.abs(scores - previous_scores).max())
    official_ids = [row["decision"]["official_reference_ids"] for row in archived_frames]
    b_ids = [row["decision"]["actual_reference_ids"] for row in archived_frames]
    official_gate = gate_route(official, official_repeat, fixed41, archived["official"], official_ids)
    b_gate = gate_route(b, b_repeat, fixed35, archived["method"], b_ids)
    prefix_native = frame_differences(official.prefix, official_repeat.prefix)
    prefix_b = frame_differences(official.prefix, b.prefix)
    prefix_b_repeat = frame_differences(official.prefix, b_repeat.prefix)
    prefix_cross_pass = bool((np.maximum(prefix_b, prefix_b_repeat) <= prefix_native).all())
    base_prefix = archived["shared_previous"][None, ...]
    archive_boundary_primary = frame_differences(official.prefix[-1:], base_prefix)
    archive_boundary_repeat = frame_differences(official_repeat.prefix[-1:], base_prefix)
    archive_boundary_direct = frame_differences(fixed35.prefix[-1:], base_prefix)
    archive_boundary_limit = max(float(archive_boundary_primary[0]), float(archive_boundary_repeat[0]))
    boundary_pass = bool(archive_boundary_direct[0] <= archive_boundary_limit)
    report = {
        "sequence": sequence,
        "sample_indices": list(range(window.event, window.event + window.frames)),
        "passed": official_gate["passed"] and b_gate["passed"] and prefix_cross_pass and boundary_pass,
        "environment_archive": archive_summary["environment"],
        "calibration_same_runtime": list(fit),
        "calibration_same_runtime_repeat": list(fit_repeat),
        "calibration_archive": old_fit,
        "calibration_same_runtime_minus_archive": [a - b for a, b in zip(fit, old_fit, strict=True)],
        "archive_recomputed_metric_max_difference": old_scores_check,
        "archived_B_accept_count": sum(row["decision"]["accepted"] for row in archived_frames),
        "same_runtime_B_accept_count": sum(row["accepted"] for row in b.frames),
        "same_runtime_B_repeat_accept_count": sum(row["accepted"] for row in b_repeat.frames),
        "k_41_against_official": official_gate,
        "k_35_against_archived_B_path": b_gate,
        "same_runtime_B_prefix_against_official": comparison_report(prefix_b),
        "same_runtime_B_repeat_prefix_against_official": comparison_report(prefix_b_repeat),
        "archive_boundary_against_native": comparison_report(archive_boundary_primary),
        "archive_boundary_against_native_repeat": comparison_report(archive_boundary_repeat),
        "archive_boundary_against_fixed_35": comparison_report(archive_boundary_direct),
        "archive_boundary_passed": boundary_pass,
    }
    print(f"GATE {sequence}: {'passed' if report['passed'] else 'failed'}", flush=True)
    return report, fit, {"official": official, "B": b, "k_35": fixed35, "k_41": fixed41}


def relative(value, baseline):
    if baseline <= 0 or not np.isfinite(baseline):
        raise ValueError("Relative change requires a finite positive official score")
    return (value / baseline - 1.0) * 100.0


def supports(row, rule):
    deltas = [row[f"{name}_change_percent"] for name in METRICS]
    return min(deltas) <= -rule["relative_error_drop_percent"] and max(deltas) <= rule["allowed_other_error_increase_percent"]


def select_development_route(summaries):
    rows = [summary["fixed_intervals"] for summary in summaries]
    passing = [{row["k"] for row in video if row["passes_window"]} for video in rows]
    decision_rows = []
    for index, k in enumerate(INTERVALS):
        same_k = [video[index] for video in rows]
        decision_rows.append({
            "k": k,
            "passing_windows": sum(row["passes_window"] for row in same_k),
            "worst_absrel_change_percent": max(row["absrel_change_percent"] for row in same_k),
        })
    selected = min(
        decision_rows,
        key=lambda row: (
            -row["passing_windows"], row["worst_absrel_change_percent"], abs(row["k"] - 35), row["k"],
        ),
    )["k"]
    shared = set.intersection(*passing)
    if shared:
        route = "validate_fixed"
    elif all(passing):
        route = "test_motion"
    else:
        route = "stop_fixed_interval_expansion"
    return {
        "route": route,
        "selected_fixed_k": selected,
        "passing_by_video": {video["sequence"]: sorted(ks) for video, ks in zip(summaries, passing, strict=True)},
        "passing_both": sorted(shared),
        "selection_scores": decision_rows,
        "tie_breaker": ["most passing windows", "smallest worst AbsRel relative change", "closest to 35", "smaller k"],
    }


def save_scored_replay(destination, label, replay, window, fit, common_previous):
    summary, rows = evaluate(window, replay, common_previous, fit)
    for row, prediction in zip(rows, replay.predictions, strict=True):
        row["inverse_depth_sha256"] = sha256_bytes(prediction.tobytes()).hexdigest()
    json_file(destination / f"{label}_frames.json", rows)
    np.savez_compressed(destination / f"{label}_raw.npz", inverse_depth=replay.predictions)
    return summary


def verify_scored_replays(destination, window, fit, summaries, recent_frames):
    previous = np.load(destination / "shared_previous.npy", allow_pickle=False)
    pre = window.calibration_frames
    result = {}
    for label, summary in summaries.items():
        rows = read_json(destination / f"{label}_frames.json")
        with np.load(destination / f"{label}_raw.npz", allow_pickle=False) as raw:
            predictions = raw["inverse_depth"]
        scores = scores_for_window(predictions, window.targets[pre:], previous, window.targets[pre - 1], fit)
        for offset, (score, row, prediction) in enumerate(zip(scores, rows, predictions, strict=True)):
            index = window.event + offset
            if row["sample_index"] != index or row["input"] != window.pairs[index]:
                raise RuntimeError("Saved replay has a different frame ID or RGB/depth pair")
            recent_ids = list(range(index - recent_frames, index))
            if row["actual_reference_ids"] != [0, index - row["interval"], *recent_ids]:
                raise RuntimeError("Saved replay has inconsistent actual cache read IDs")
            if label.startswith("k_") and row["interval"] != int(label[2:]):
                raise RuntimeError("Saved fixed replay changed interval")
            if row["encoder_calls"] != 1 or row["decode_calls"] != (2 if label == "B" else 1):
                raise RuntimeError("Saved replay called the encoder or decoder the wrong number of times")
            if row["inverse_depth_sha256"] != sha256_bytes(prediction.tobytes()).hexdigest():
                raise RuntimeError("Saved inverse depth differs from the write-time frame")
            if any(score[key] != row[key] for key in ("valid_pixels", "common_valid_pixels")):
                raise RuntimeError("Saved replay has inconsistent validity masks")
        result[label] = {}
        for name in METRICS:
            rebuilt = np.asarray([score[name] for score in scores])
            recorded = np.asarray([row[name] for row in rows])
            np.testing.assert_allclose(rebuilt, recorded, atol=1e-12, rtol=0)
            np.testing.assert_allclose(float(rebuilt.mean()), summary[name], atol=1e-12, rtol=0)
            result[label][name] = float(np.abs(rebuilt - recorded).max())
    return result


def sweep_window(window, fit, replays, factory, protocol, destination, prefix_limit):
    destination.mkdir()
    previous = replays["official"].prefix[-1]
    np.save(destination / "shared_previous.npy", previous, allow_pickle=False)
    official_prefix = replays["official"].prefix
    results = {}
    for label in ("official", "B", *(f"k_{k}" for k in INTERVALS)):
        replay = replays.pop(label, None)
        if replay is None:
            replay = replay_stream(factory, window, protocol, kind="direct", fixed_interval=int(label[2:]), label=label)
        prefix_difference = frame_differences(replay.prefix, official_prefix)
        if (prefix_difference > prefix_limit).any():
            raise RuntimeError(f"{window.sequence['name']} {label} diverged during the unchanged official prefix")
        results[label] = save_scored_replay(destination, label, replay, window, fit, previous)
        results[label]["max_prefix_inverse_depth_difference"] = float(prefix_difference.max())
    scores_check = verify_scored_replays(destination, window, fit, results, protocol["recent_frames"])
    json_file(destination / "verification.json", {"status": "passed", "max_error_from_saved_npz_and_png": scores_check})
    official = results["official"]
    for entry in results.values():
        for name in METRICS:
            entry[f"{name}_change_percent"] = relative(entry[name], official[name])
        entry["passes_window"] = supports(entry, protocol["support_rule"])
    return {
        "sequence": window.sequence["name"],
        "archive_sha256": window.archive_sha256,
        "event": window.event,
        "frames": window.frames,
        "calibration_frames": window.calibration_frames,
        "shared_scale_shift": list(fit),
        "baseline": official,
        "B": results["B"],
        "fixed_intervals": [{"k": k, **results[f"k_{k}"]} for k in INTERVALS],
    }


def report_development(destination, summaries, decision, rule):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    columns = (
        "sequence", "policy", "k", "frames", *METRICS, *(f"{name}_change_percent" for name in METRICS),
        "passes_window", *PERFORMANCE,
    )
    with (destination / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for video in summaries:
            for label, row in (("official", video["baseline"]), ("B", video["B"])):
                writer.writerow({"sequence": video["sequence"], "policy": label, **row})
            for row in video["fixed_intervals"]:
                writer.writerow({"sequence": video["sequence"], "policy": "fixed", **row})

    path_label = {"absrel": "AbsRel", "temporal_change_mae_m": "Depth-change MAE"}
    for name in METRICS:
        fig, ax = plt.subplots(figsize=(8.3, 4.4), layout="constrained")
        for video in summaries:
            label = video["sequence"].removeprefix("rgbd_bonn_")
            style = "o" if label == "kidnapping_box" else "s"
            ax.plot(INTERVALS, [row[f"{name}_change_percent"] for row in video["fixed_intervals"]],
                    marker=style, linewidth=2, markersize=5, label=label)
        ax.axhline(0, color="#657383", linewidth=1.1, label="Official")
        ax.axhline(-rule["relative_error_drop_percent"], color="#657383", linewidth=1, linestyle="--", label="2% error drop")
        ax.axvline(decision["selected_fixed_k"], color="#aaa69c", linewidth=1, linestyle=":")
        ax.set(xlabel="Second-reference interval k (sampled frames)",
               ylabel=f"{path_label[name]} change vs official (%)", xticks=INTERVALS)
        ax.grid(axis="y", color="#e5e8ec")
        ax.legend(frameon=False, fontsize=9, loc="best")
        fig.savefig(destination / f"{name}_by_interval.png", dpi=180, facecolor="white")
        plt.close(fig)

    timing = {}
    chosen = decision["selected_fixed_k"]
    for video in summaries:
        same_k = {row["k"]: row for row in video["fixed_intervals"]}
        variants = {
            "official": video["baseline"],
            "B": video["B"],
            "fixed_35": same_k[35],
            f"fixed_{chosen}": same_k[chosen],
        }
        timing[video["sequence"]] = {name: {metric: row[metric] for metric in PERFORMANCE} for name, row in variants.items()}
    json_file(destination / "same_card_timing.json", timing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-name", required=True)
    parser.add_argument("--asset-root", type=Path, required=True)
    archive = parser.add_mutually_exclusive_group(required=True)
    archive.add_argument("--archive-b-root", type=Path, help="Directory containing the original B NPZ files")
    archive.add_argument("--archive-b-zip", type=Path, help="Independently exported B predictions ZIP")
    parser.add_argument("--archive-b-config", type=Path, default=ARCHIVE_META / "method_config.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    env = environment(args.runtime_name)
    protocol = verified_json(SOURCE / "protocol.json", PROTOCOL_DIGEST)
    archive_summary = verified_json(ARCHIVE_META / "summary.json", ARCHIVE_SUMMARY_DIGEST)
    config = verified_json(args.archive_b_config, archive_summary["method_config_sha256"])
    if args.archive_b_zip and sha256(args.archive_b_zip) != read_json(ARCHIVE_META / "prediction_hashes.json")["zip_sha256"]:
        raise ValueError("The B ZIP failed its independent export SHA-256")
    for file_name, key in (("archived_b_method.py", "method_sha256"), ("run_parallel.py", "runner_sha256")):
        if sha256(SOURCE / file_name) != archive_summary[key]:
            raise ValueError(f"The archived B replay source has changed: {file_name}")
    factory, provenance = create_factory(args.asset_root, protocol)
    if any(value != archive_summary[key] for key, value in provenance.items()):
        raise ValueError("The original B replay and current asset revision differ")
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    settings = {
        "mode": "development",
        "runtime": env,
        "provenance": provenance,
        "source_hashes": {str(path.relative_to(SOURCE)): sha256(path)
                          for path in sorted(SOURCE.rglob("*")) if path.is_file() and path.suffix in (".py", ".json")},
        "intervals": list(INTERVALS),
        "archive_b_environment": archive_summary["environment"],
        "asset_root": str(args.asset_root.resolve()),
        "command": {"archive_b_root": str(args.archive_b_root) if args.archive_b_root else None,
                    "archive_b_zip": str(args.archive_b_zip) if args.archive_b_zip else None},
        "protocol": protocol,
    }
    json_file(output / "run_config.json", settings)

    gates = []
    inputs = []
    for sequence in protocol["sequences"]:
        name = sequence["name"]
        path = args.asset_root / "data" / f"{name}.zip"
        window = load_window(path, sequence, protocol, protocol["evaluation_frames"])
        old_scan = next({**item, "environment": archive_summary["environment"]}
                        for item in archive_summary["videos"] if item["sequence"] == name)
        gate, fit, replays = perform_gate(args, window, factory, protocol, config, old_scan)
        gates.append(gate)
        inputs.append((window, fit, replays, np.asarray(
            gate["k_41_against_official"]["prefix_native_repeat"]["per_frame_max_abs_inverse_depth_difference"]
        )))
        json_file(output / "gate.json", {"status": "in_progress", "videos": gates})
    passed = all(gate["passed"] for gate in gates)
    json_file(output / "gate.json", {"status": "passed" if passed else "failed", "videos": gates})
    if not passed:
        raise RuntimeError("Fixed interval equivalence gate failed; inspect per-frame gate evidence")

    summaries = []
    for window, fit, replays, prefix_limit in inputs:
        summaries.append(sweep_window(window, fit, replays, factory, protocol, output / window.sequence["name"], prefix_limit))
    decision = select_development_route(summaries)
    report_development(output, summaries, decision, protocol["support_rule"])
    frame_total = sum(video["frames"] * len(INTERVALS) for video in summaries)
    if frame_total != 480:
        raise RuntimeError(f"Unexpected sweep frame count: {frame_total}")
    json_file(output / "decision.json", decision)
    json_file(output / "summary.json", {"status": "complete", "sweep_frame_count": frame_total, "decision": decision,
                                       "videos": summaries, "environment": env, "provenance": provenance})
    print("FIXED_DEV_DECISION", json.dumps(decision, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()

