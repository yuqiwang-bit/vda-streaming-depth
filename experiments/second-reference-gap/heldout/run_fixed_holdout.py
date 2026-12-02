"""Lock a qualified development strategy and evaluate the two frozen held-out Bonn windows."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import sys

import numpy as np

from fixed_stream import (
    HOLDOUT_SEQUENCES, INTERVALS, METRICS, create_factory, environment, fit_official_prefix, load_holdout_window,
    replay_stream,
)
from run_bonn_baseline import json_file, sha256
from run_fixed_dev import (
    PROTOCOL_DIGEST, frame_differences, relative, read_json, save_scored_replay, select_development_route,
    supports, verified_json, verify_scored_replays,
)


SOURCE = Path(__file__).resolve().parent
DEV_RECORDS = ("run_config.json", "gate.json", "summary.json", "decision.json")
ROUTE_FIXED = "validate_fixed"
ROUTE_MOTION = "test_motion"


def require_hash(value, field):
    if not isinstance(value, str) or len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
        raise ValueError(f"Expected lowercase SHA-256 for {field}")
    return value


def assets_from_manifest(manifest):
    if set(manifest) != set(HOLDOUT_SEQUENCES):
        raise ValueError("The asset manifest must list exactly the two frozen held-out videos")
    return {name: require_hash(manifest[name], name) for name in HOLDOUT_SEQUENCES}


def validate_dev(dev_dir, protocol):
    run = read_json(dev_dir / "run_config.json")
    summary = read_json(dev_dir / "summary.json")
    gate = read_json(dev_dir / "gate.json")
    decision = read_json(dev_dir / "decision.json")
    if (run["mode"] != "development" or run["protocol"] != protocol
            or summary["status"] != "complete" or summary["sweep_frame_count"] != 480
            or gate["status"] != "passed" or summary["decision"] != decision):
        raise ValueError("A complete, passed and internally consistent development run is required")
    for source in ("protocol.json", "fixed_stream.py", "run_fixed_dev.py", "run_anchor_probe.py", "run_bonn_baseline.py"):
        if run["source_hashes"][source] != sha256(SOURCE / source):
            raise ValueError(f"Held-out helper differs from the validated development source: {source}")
    provenance = summary["provenance"]
    if (provenance["upstream_commit"] != protocol["upstream_commit"]
            or provenance["weight_sha256"] != protocol["checkpoint_sha256"]):
        raise ValueError("Development source or weights disagree with the frozen protocol")
    records = {name: sha256(dev_dir / name) for name in DEV_RECORDS}
    count = protocol["evaluation_frames"]
    for expected, observed, report in zip(protocol["sequences"], summary["videos"], gate["videos"], strict=True):
        name = expected["name"]
        if (observed["sequence"] != name or observed["archive_sha256"] != expected["sha256"]
                or observed["event"] != expected["event_index"] or observed["frames"] != count
                or report["sequence"] != name or not report["passed"]
                or report["sample_indices"] != list(range(expected["event_index"], expected["event_index"] + count))):
            raise ValueError(f"Development window {name} is not the frozen passing replay")
        for key in ("k_41_against_official", "k_35_against_archived_B_path"):
            branch = report[key]
            if not branch["passed"] or branch["actual_reference_ids_match"] != [True] * count:
                raise ValueError(f"Development equivalence did not pass for {name}: {key}")
        path = f"{name}/verification.json"
        verification = read_json(dev_dir / path)
        if verification["status"] != "passed":
            raise ValueError(f"Saved development predictions were not verified for {name}")
        records[path] = sha256(dev_dir / path)
        if tuple(row["k"] for row in observed["fixed_intervals"]) != INTERVALS:
            raise ValueError(f"Missing fixed intervals for {name}")
        for row in observed["fixed_intervals"]:
            if row["frames"] != count:
                raise ValueError(f"Incomplete fixed development path for {name}")
            for metric in METRICS:
                measured = relative(row[metric], observed["baseline"][metric])
                if not math.isclose(measured, row[f"{metric}_change_percent"], rel_tol=0, abs_tol=1e-11):
                    raise ValueError("Development relative changes differ from their measured scores")
            if supports(row, protocol["support_rule"]) != row["passes_window"]:
                raise ValueError("Development pass flag disagrees with the frozen threshold")
    if select_development_route(summary["videos"]) != decision:
        raise ValueError("Development lock would change the frozen route or fixed tie-breaker")
    return {"records": records, "decision": decision, "videos": summary["videos"], "provenance": provenance}


def comparisons(score, references, rule):
    if any(not math.isfinite(score[metric]) or score[metric] < 0 for metric in METRICS):
        raise ValueError("Compared depth errors must be finite and nonnegative")
    result = {}
    for name, reference, same_arm in references:
        deltas = {f"{metric}_change_percent": relative(score[metric], reference[metric]) for metric in METRICS}
        result[name] = {
            **deltas,
            "same_configuration": same_arm,
            "passes": (not same_arm) and supports(deltas, rule),
        }
    return result


def qualify_motion(evidence_path, source_path, dev, protocol):
    if evidence_path is None or source_path is None:
        raise ValueError("The motion route requires frozen source and a passing development receipt")
    evidence = read_json(evidence_path)
    if (evidence["status"] != "complete"
            or evidence["development_summary_sha256"] != dev["records"]["summary.json"]
            or evidence["motion_source_sha256"] != sha256(source_path)
            or not isinstance(evidence["config"], dict)):
        raise ValueError("The motion development receipt must bind the validated dev run and frozen selector")
    checks = {}
    for fixed_video, motion_video in zip(dev["videos"], evidence["videos"], strict=True):
        name = fixed_video["sequence"]
        if motion_video["sequence"] != name or motion_video["frames"] != fixed_video["frames"]:
            raise ValueError("Motion development used different video windows")
        result = comparisons(
            motion_video["metrics"], [("official", fixed_video["baseline"], False)], protocol["support_rule"]
        )["official"]
        if not result["passes"]:
            raise ValueError(f"Motion did not pass the development threshold for {name}")
        checks[name] = result
    return {
        "source_sha256": evidence["motion_source_sha256"],
        "development_receipt_sha256": sha256(evidence_path),
        "development_checks": checks,
        "config": evidence["config"],
    }


def create_lock(args, protocol):
    dev = validate_dev(args.dev_dir, protocol)
    decision = dev["decision"]
    assets = assets_from_manifest(read_json(args.asset_manifest))
    if decision["route"] == ROUTE_FIXED:
        if args.motion_evidence or args.motion_source:
            raise ValueError("The fixed development route requires only a fixed control")
        motion = None
    elif decision["route"] == ROUTE_MOTION:
        motion = qualify_motion(args.motion_evidence, args.motion_source, dev, protocol)
    else:
        raise ValueError("Development did not authorize held-out quality evaluation")
    record = {
        "kind": "vda_fixed_gap_heldout",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "development_records_sha256": dev["records"],
        "development_route": decision["route"],
        "best_fixed_interval": decision["selected_fixed_k"],
        "motion": motion,
        "archives_sha256": assets,
        "provenance": dev["provenance"],
        "sample_start": 60,
        "max_evaluation_frames": 120,
        "calibration_frames": protocol["calibration_frames"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"HELDOUT_LOCK {args.output}", flush=True)


def load_lock(path, dev, protocol):
    lock = read_json(path)
    if (lock["kind"] != "vda_fixed_gap_heldout" or lock["development_records_sha256"] != dev["records"]
            or lock["development_route"] != dev["decision"]["route"]
            or lock["development_route"] not in (ROUTE_FIXED, ROUTE_MOTION)
            or lock["best_fixed_interval"] != dev["decision"]["selected_fixed_k"]
            or lock["provenance"] != dev["provenance"]
            or lock["sample_start"] != 60 or lock["max_evaluation_frames"] != 120
            or lock["calibration_frames"] != protocol["calibration_frames"]):
        raise ValueError("Invalid held-out lock or altered development inputs")
    assets_from_manifest(lock["archives_sha256"])
    if (lock["motion"] is not None) != (lock["development_route"] == ROUTE_MOTION):
        raise ValueError("Locked motion configuration differs from the development route")
    return lock


def load_motion_factory(lock, evidence_path, source_path, dev, protocol):
    if lock["motion"] is None:
        if evidence_path or source_path:
            raise ValueError("Motion is not the locked strategy")
        return None
    if qualify_motion(evidence_path, source_path, dev, protocol) != lock["motion"]:
        raise ValueError("Motion source or development evidence changed after lock")
    spec = importlib.util.spec_from_file_location("heldout_locked_motion_selector", source_path)
    if spec is None or spec.loader is None:
        raise ValueError("Cannot import the locked motion factory")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.build_motion_selector


def shift_schedule(intervals):
    if not intervals or any(k not in INTERVALS for k in intervals):
        raise ValueError("Expected a nonempty schedule of legal intervals")
    amount = len(intervals) // 2
    shifted = intervals[-amount:] + intervals[:-amount] if amount else intervals[:]
    if Counter(shifted) != Counter(intervals):
        raise RuntimeError("The shifted control changed interval counts")
    return shifted, amount


def replay_shifted_schedule(factory, window, protocol, intervals):
    if len(intervals) != window.frames:
        raise ValueError("Shifted replay schedule length differs from the held-out window")

    def select_interval(index, _rgb):
        if index >= window.event:
            return intervals[index - window.event]
        return None

    replay = replay_stream(factory, window, protocol, kind="direct", select_interval=select_interval, label="shifted_motion")
    actual = [frame["interval"] for frame in replay.frames]
    if actual != intervals:
        raise RuntimeError("The shifted replay did not follow its preserved schedule")
    return replay


def save_branch(replay, label, window, reference, fit, destination):
    prefix = frame_differences(replay.prefix, reference.prefix)
    if prefix.max() != 0:
        raise RuntimeError(f"The official prefix changed for held-out branch {label}")
    result = save_scored_replay(destination, label, replay, window, fit, reference.prefix[-1])
    result["max_prefix_inverse_depth_difference"] = float(prefix.max())
    return result


def evaluate_video(factory, window, protocol, destination, lock, motion_factory=None):
    destination.mkdir()
    best = lock["best_fixed_interval"]
    official = replay_stream(factory, window, protocol, kind="official")
    fit = fit_official_prefix(official, window)
    np.save(destination / "shared_previous.npy", official.prefix[-1], allow_pickle=False)

    roles = {"official": "official", "fixed35": "k_35", "best_fixed": "official" if best == 41 else f"k_{best}"}
    branches = {"official": save_branch(official, "official", window, official, fit, destination)}
    for k in sorted({35, best} - {41}):
        label = f"k_{k}"
        replay = replay_stream(factory, window, protocol, kind="direct", fixed_interval=k, label=label)
        branches[label] = save_branch(replay, label, window, official, fit, destination)
    if motion_factory is not None:
        selector = motion_factory(lock["motion"]["config"])
        replay = replay_stream(factory, window, protocol, kind="direct", select_interval=selector, label="motion")
        branches["motion"] = save_branch(replay, "motion", window, official, fit, destination)
        roles["selected"] = "motion"
        original = [frame["interval"] for frame in replay.frames]
        shifted, amount = shift_schedule(original)
        shifted_replay = replay_shifted_schedule(factory, window, protocol, shifted)
        branches["shifted_motion"] = save_branch(shifted_replay, "shifted_motion", window, official, fit, destination)
        roles["shifted_motion"] = "shifted_motion"
        schedule = {
            "shift_right_by": amount,
            "motion": original,
            "shifted_motion": shifted,
            "interval_counts": dict(sorted(Counter(original).items())),
            "timing_identifiable": shifted != original,
        }
        json_file(destination / "schedules.json", schedule)
    else:
        roles["selected"] = roles["best_fixed"]
        schedule = None

    checks = verify_scored_replays(destination, window, fit, branches, protocol["recent_frames"])
    json_file(destination / "verification.json", {"status": "passed", "max_error_from_saved_npz_and_png": checks})
    target = roles["selected"]
    variants = [(role, branches[branch], branch == target) for role, branch in roles.items() if role != "selected"]
    result = {
        "sequence": window.sequence["name"],
        "archive_sha256": window.archive_sha256,
        "sample_start": window.event,
        "frames": window.frames,
        "shared_scale_shift": list(fit),
        "roles_to_unique_replays": roles,
        "replays": branches,
        "selected_comparisons": comparisons(branches[target], variants, protocol["support_rule"]),
    }
    if schedule is not None:
        result["timing_identifiable"] = schedule["timing_identifiable"]
    json_file(destination / "summary.json", result)
    return result


def evaluate_locked(args, protocol):
    dev = validate_dev(args.dev_dir, protocol)
    lock = load_lock(args.lock, dev, protocol)
    motion_factory = load_motion_factory(lock, args.motion_evidence, args.motion_source, dev, protocol)
    env = environment(args.runtime_name)
    factory, provenance = create_factory(args.asset_root, protocol)
    if provenance != lock["provenance"]:
        raise ValueError("Held-out model differs from the development lock")
    args.output.mkdir(parents=True, exist_ok=False)
    json_file(args.output / "lock.json", lock)
    videos = []
    for name in HOLDOUT_SEQUENCES:
        window = load_holdout_window(args.data_dir, name, lock["archives_sha256"][name], protocol)
        videos.append(evaluate_video(factory, window, protocol, args.output / name, lock, motion_factory))
    result = {
        "status": "complete",
        "environment": env,
        "hexdigest_of_input_lock": sha256(args.lock),
        "development_route": lock["development_route"],
        "best_fixed_interval": lock["best_fixed_interval"],
        "videos": videos,
        "selected_passes_both_vs_official": all(
            report["selected_comparisons"]["official"]["passes"] for report in videos
        ),
    }
    if motion_factory is not None:
        result["motion_timing_supported_in_both"] = all(
            row["timing_identifiable"] and row["selected_comparisons"]["best_fixed"]["passes"]
            and row["selected_comparisons"]["shifted_motion"]["passes"] for row in videos
        )
    json_file(args.output / "summary.json", result)
    print(f"HELDOUT_COMPLETE {args.output / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    lock = actions.add_parser("lock")
    lock.add_argument("--asset-manifest", type=Path, required=True)
    run = actions.add_parser("evaluate")
    run.add_argument("--lock", type=Path, required=True)
    run.add_argument("--runtime-name", required=True)
    run.add_argument("--asset-root", type=Path, required=True)
    run.add_argument("--data-dir", type=Path, required=True)
    for action in (lock, run):
        action.add_argument("--dev-dir", type=Path, required=True)
        action.add_argument("--output", type=Path, required=True)
        action.add_argument("--motion-source", type=Path)
        action.add_argument("--motion-evidence", type=Path)
    args = parser.parse_args()
    protocol = verified_json(SOURCE / "protocol.json", PROTOCOL_DIGEST)
    if args.action == "lock":
        create_lock(args, protocol)
    else:
        evaluate_locked(args, protocol)


if __name__ == "__main__":
    main()

