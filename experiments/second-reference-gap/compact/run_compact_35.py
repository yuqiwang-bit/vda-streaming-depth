"""Compare storage-equivalent full and compact k=35 streaming VDA-S caches."""

import argparse
import gc
from hashlib import sha256 as sha256_bytes
from pathlib import Path
import time

import numpy as np
import torch

from fixed_stream import ForwardCalls, HOLDOUT_SEQUENCES, check_cache, create_factory, environment, infer_direct, load_window
from run_bonn_baseline import json_file, sha256
from run_fixed_dev import PROTOCOL_DIGEST, read_json, verified_json
from run_fixed_holdout import comparisons, load_lock, require_hash, shift_schedule, validate_dev


SOURCE = Path(__file__).resolve().parent
INTERVAL = 35
FULL = 42
COMPACT = INTERVAL + 1


def verify_motion_development(path, dev, protocol):
    if path is None:
        raise ValueError("The development motion result is needed before running the compact comparison")
    motion = read_json(path)
    if (motion["status"] != "complete" or motion["development_summary_sha256"] != dev["records"]["summary.json"]
            or not isinstance(motion["config"], dict)):
        raise ValueError("Motion result differs from the frozen fixed development run")
    require_hash(motion["motion_source_sha256"], "motion selector")
    by_video = {}
    for fixed_video, motion_video in zip(dev["videos"], motion["videos"], strict=True):
        name = fixed_video["sequence"]
        if motion_video["sequence"] != name or motion_video["frames"] != fixed_video["frames"]:
            raise ValueError("Motion development used a different window")
        by_video[name] = comparisons(
            motion_video["metrics"], [("official", fixed_video["baseline"], False)], protocol["support_rule"]
        )["official"]["passes"]
    return by_video


def verify_heldout(run_dir, dev, protocol, motion_development_path):
    if run_dir is None:
        raise ValueError("A completed held-out result is needed before the compact comparison")
    lock_path = run_dir / "lock.json"
    lock = load_lock(lock_path, dev, protocol)
    summary_path = run_dir / "summary.json"
    summary = read_json(summary_path)
    if (summary["status"] != "complete" or summary["hexdigest_of_input_lock"] != sha256(lock_path)
            or summary["development_route"] != lock["development_route"]
            or summary["best_fixed_interval"] != lock["best_fixed_interval"]):
        raise ValueError("Held-out result does not match the validated strategy lock")
    if lock["motion"] is not None and lock["motion"]["development_receipt_sha256"] != sha256(motion_development_path):
        raise ValueError("Held-out motion differs from the provided development receipt")
    official_support = []
    timing_support = []
    for name, video in zip(HOLDOUT_SEQUENCES, summary["videos"], strict=True):
        if (video["sequence"] != name or video["archive_sha256"] != lock["archives_sha256"][name]
                or video["sample_start"] != lock["sample_start"]
                or not 1 <= video["frames"] <= lock["max_evaluation_frames"]):
            raise ValueError("Held-out result does not use the locked windows")
        if read_json(run_dir / name / "verification.json")["status"] != "passed":
            raise ValueError(f"Held-out predictions were not verified for {name}")
        roles = video["roles_to_unique_replays"]
        measured = video["replays"]
        chosen = roles["selected"]
        references = [(role, measured[label], label == chosen) for role, label in roles.items() if role != "selected"]
        checks = comparisons(measured[chosen], references, protocol["support_rule"])
        if checks != video["selected_comparisons"]:
            raise ValueError("Held-out decisions differ from saved metrics")
        official_support.append(checks["official"]["passes"])
        if lock["motion"] is not None:
            schedule = read_json(run_dir / name / "schedules.json")
            shifted, amount = shift_schedule(schedule["motion"])
            different = shifted != schedule["motion"]
            if (shifted != schedule["shifted_motion"] or amount != schedule["shift_right_by"]
                    or different != schedule["timing_identifiable"] or different != video["timing_identifiable"]):
                raise ValueError("Held-out shift evidence disagrees with the schedule")
            timing_support.append(different and checks["best_fixed"]["passes"] and checks["shifted_motion"]["passes"])
    confirmed = all(official_support)
    if confirmed != summary["selected_passes_both_vs_official"]:
        raise ValueError("Held-out official comparison is inconsistent")
    if lock["motion"] is not None:
        timing_confirmed = all(timing_support)
        if timing_confirmed != summary["motion_timing_supported_in_both"]:
            raise ValueError("Held-out motion timing decision is inconsistent")
        confirmed = confirmed and timing_confirmed
    return confirmed, sha256(summary_path)


def quality_route(args, protocol):
    dev = validate_dev(args.dev_dir, protocol)
    route = dev["decision"]["route"]
    proof = {"development_records_sha256": dev["records"], "development_route": route}
    if route == "stop_fixed_interval_expansion":
        return {**proof, "reason": "no_fixed_interval_passed_in_at_least_one_development_video"}
    if route == "test_motion":
        by_video = verify_motion_development(args.motion_dev_evidence, dev, protocol)
        proof["motion_development_sha256"] = sha256(args.motion_dev_evidence)
        proof["motion_development_pass_by_video"] = by_video
        if not all(by_video.values()):
            return {**proof, "reason": "motion_did_not_pass_both_development_windows"}
    confirmed, digest = verify_heldout(args.heldout_run, dev, protocol, args.motion_dev_evidence)
    if confirmed:
        raise ValueError("The locked quality strategy met the required held-out comparison")
    return {**proof, "heldout_summary_sha256": digest, "reason": "quality_did_not_replicate_in_both_heldout_windows"}


def trim_at_event(model, capacity, event):
    check_cache(model, event - 1, FULL)
    if capacity == COMPACT:
        model.frame_id_list[1:] = model.frame_id_list[-INTERVAL:]
        model.frame_cache_list[1:] = model.frame_cache_list[-INTERVAL:]
    check_cache(model, event - 1, capacity)


def resident_storage_bytes(model):
    sizes = {}
    for entry in model.frame_cache_list:
        for tensor in entry:
            storage = tensor.untyped_storage()
            key = (tensor.device, storage.data_ptr())
            size = storage.nbytes()
            if key in sizes and sizes[key] != size:
                raise RuntimeError("One cache storage address reported inconsistent byte sizes")
            sizes[key] = size
    return sum(sizes.values())


def tensor_fingerprint(tensor):
    payload = tensor.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
    return {
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "sha256": sha256_bytes(payload.tobytes()).hexdigest(),
    }


def inverse_depth_fingerprint(prediction):
    return sha256_bytes(prediction.tobytes()).hexdigest()


def latency_summary(times):
    return {
        "mean_ms": float(np.mean(times)),
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
    }


def replay(factory, window, protocol, capacity, *, audit):
    """Run equality hashing and synchronized timing in separate continuous streams."""
    if capacity not in (FULL, COMPACT):
        raise ValueError("Unexpected cache capacity")
    stream_protocol = {**protocol, "cache_capacity": capacity}
    model = factory()
    performance = not audit
    times = []
    rows = []
    prefix = []
    predictions = []
    transition_ms = warmup_peak = start_resident = None
    with torch.inference_mode(), ForwardCalls(model) as calls:
        if performance:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        for index, rgb in enumerate(window.rgb):
            evaluated = index >= window.event
            if index == window.event:
                if performance:
                    torch.cuda.synchronize()
                    start_resident = resident_storage_bytes(model)
                    trim_start = time.perf_counter()
                trim_at_event(model, capacity, window.event)
                if performance:
                    torch.cuda.synchronize()
                    transition_ms = (time.perf_counter() - trim_start) * 1000
                    warmup_peak = torch.cuda.max_memory_allocated()
                    torch.cuda.reset_peak_memory_stats()

            calls.encodes = calls.decodes = 0
            if performance:
                torch.cuda.synchronize()
                start = time.perf_counter()
            if evaluated:
                prediction, actual_ids = infer_direct(model, rgb, INTERVAL, stream_protocol)
            else:
                prediction = model.infer_video_depth_one(rgb, input_size=protocol["input_size"], device="cuda", fp32=False)
            if performance:
                torch.cuda.synchronize()
                times.append((time.perf_counter() - start) * 1000)

            if (calls.encodes, calls.decodes) != (1, 1):
                raise RuntimeError(f"An unexpected forward call count occurred at sampled frame {index}")
            if prediction.shape != rgb.shape[:2] or prediction.dtype != np.float32 or not np.isfinite(prediction).all():
                raise RuntimeError(f"Invalid inverse depth at sampled frame {index}")
            if not evaluated:
                if audit:
                    prefix.append(inverse_depth_fingerprint(prediction))
                continue

            check_cache(model, index, capacity)
            expected = [0, index - INTERVAL, *range(index - protocol["recent_frames"], index)]
            if actual_ids != expected:
                raise RuntimeError(f"Wrong cache read at sampled frame {index}")
            row = {
                "sample_index": index,
                "pair_index": window.pairs[index]["pair_index"],
                "actual_reference_ids": actual_ids,
                "encoder_calls": calls.encodes,
                "decode_calls": calls.decodes,
                "cache_count_after_commit": len(model.frame_cache_list),
            }
            if audit:
                layers = model.frame_cache_list[-1]
                if not layers:
                    raise RuntimeError("The stream did not commit any cache layers")
                row["committed_layers"] = [tensor_fingerprint(tensor) for tensor in layers]
                del layers
                row["inverse_depth_sha256"] = inverse_depth_fingerprint(prediction)
                predictions.append(prediction)
            else:
                row["latency_ms"] = times[-1]
                row["resident_cache_storage_bytes"] = resident_storage_bytes(model)
            rows.append(row)
        if performance:
            steady_peak = torch.cuda.max_memory_allocated()

    del calls, model
    gc.collect()
    torch.cuda.empty_cache()
    if audit:
        return {"frames": rows, "prefix_inverse_depth_sha256": prefix, "predictions": np.stack(predictions)}

    stream_times = times.copy()
    stream_times[window.event] += transition_ms
    residency = [row["resident_cache_storage_bytes"] for row in rows]
    return {
        "frames": rows,
        "steady_state_latency": latency_summary(times[window.event:]),
        "warmup_inclusive_latency": latency_summary(stream_times),
        "transition_ms": transition_ms,
        "peak_steady_state_allocated_mib": steady_peak / 2**20,
        "peak_warmup_inclusive_allocated_mib": max(warmup_peak, steady_peak) / 2**20,
        "resident_bytes_before_intervention": start_resident,
        "resident_bytes_after_steady_commits_mean": float(np.mean(residency)),
        "resident_bytes_after_steady_commits_min": min(residency),
        "resident_bytes_after_steady_commits_max": max(residency),
    }


def verify_equality(destination, full_path, compact_path, full_perf, compact_perf):
    full = read_json(destination / "full_42_audit.json")
    compact = read_json(destination / "compact_36_audit.json")
    if full["prefix_inverse_depth_sha256"] != compact["prefix_inverse_depth_sha256"]:
        raise RuntimeError("The full and compact warmup outputs differ")
    max_difference = 0.0
    layer_checks = 0
    with np.load(full_path, allow_pickle=False) as raw_full, np.load(compact_path, allow_pickle=False) as raw_compact:
        for old, new, old_timed, new_timed, old_prediction, new_prediction in zip(
            full["frames"], compact["frames"], full_perf["frames"], compact_perf["frames"],
            raw_full["inverse_depth"], raw_compact["inverse_depth"], strict=True,
        ):
            for key in ("sample_index", "pair_index", "actual_reference_ids", "encoder_calls", "decode_calls"):
                if not old[key] == new[key] == old_timed[key] == new_timed[key]:
                    raise RuntimeError(f"Audit and timing read different inputs or cache IDs at {old['sample_index']}")
            if any(row["cache_count_after_commit"] != expected for row, expected in
                   ((old, FULL), (old_timed, FULL), (new, COMPACT), (new_timed, COMPACT))):
                raise RuntimeError("Cache record count differs from the declared comparison")
            old_hash = inverse_depth_fingerprint(old_prediction)
            new_hash = inverse_depth_fingerprint(new_prediction)
            if not old_hash == new_hash == old["inverse_depth_sha256"] == new["inverse_depth_sha256"]:
                raise RuntimeError(f"Saved inverse-depth hashes diverged at {old['sample_index']}")
            if old["committed_layers"] != new["committed_layers"]:
                raise RuntimeError(f"Current cache layer data or metadata diverged at {old['sample_index']}")
            max_difference = max(max_difference, float(np.abs(old_prediction - new_prediction).max()))
            layer_checks += len(old["committed_layers"])
    if full_perf["resident_bytes_before_intervention"] != compact_perf["resident_bytes_before_intervention"]:
        raise RuntimeError("The pre-intervention full caches do not have equal resident storage sizes")
    return {
        "status": "passed",
        "equal_eval_frames": len(full["frames"]),
        "equal_prefix_frames": len(full["prefix_inverse_depth_sha256"]),
        "equal_commit_layer_fingerprints": layer_checks,
        "max_abs_inverse_depth_difference": max_difference,
    }


def run_video(window, protocol, factory, destination):
    destination.mkdir()
    full_perf = replay(factory, window, protocol, FULL, audit=False)
    compact_perf = replay(factory, window, protocol, COMPACT, audit=False)
    json_file(destination / "full_42_performance.json", full_perf)
    json_file(destination / "compact_36_performance.json", compact_perf)
    files = {}
    for capacity, label in ((FULL, "full_42"), (COMPACT, "compact_36")):
        result = replay(factory, window, protocol, capacity, audit=True)
        raw = destination / f"{label}_inverse_depth.npz"
        np.savez_compressed(raw, inverse_depth=result.pop("predictions"))
        json_file(destination / f"{label}_audit.json", result)
        files[label] = raw
    verification = verify_equality(destination, files["full_42"], files["compact_36"], full_perf, compact_perf)
    json_file(destination / "verification.json", verification)
    original_bytes = full_perf["resident_bytes_after_steady_commits_mean"]
    compact_bytes = compact_perf["resident_bytes_after_steady_commits_mean"]
    result = {
        "sequence": window.sequence["name"],
        "frames": window.frames,
        "verification": verification,
        "cache_record_reduction_percent": (1 - COMPACT / FULL) * 100,
        "resident_byte_reduction_percent": (1 - compact_bytes / original_bytes) * 100,
        "variants": {
            "full_42": {key: value for key, value in full_perf.items() if key != "frames"},
            "compact_36": {key: value for key, value in compact_perf.items() if key != "frames"},
        },
    }
    print(f"COMPACT35 {result['sequence']} verified {window.frames} frames", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dev-dir", type=Path, required=True)
    parser.add_argument("--heldout-run", type=Path)
    parser.add_argument("--motion-dev-evidence", type=Path)
    parser.add_argument("--asset-root", type=Path, required=True)
    parser.add_argument("--runtime-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = verified_json(SOURCE / "protocol.json", PROTOCOL_DIGEST)
    proof = quality_route(args, protocol)
    env = environment(args.runtime_name)
    factory, provenance = create_factory(args.asset_root, protocol)
    args.output.mkdir(parents=True, exist_ok=False)
    json_file(args.output / "run_config.json", {
        "environment": env,
        "provenance": provenance,
        "quality_outcome": proof,
        "source_sha256": sha256(Path(__file__)),
        "interval": INTERVAL,
        "full_capacity": FULL,
        "compact_capacity": COMPACT,
        "protocol": protocol,
    })
    videos = []
    for sequence in protocol["sequences"]:
        name = sequence["name"]
        archive = args.asset_root / "data" / f"{name}.zip"
        window = load_window(archive, sequence, protocol, protocol["evaluation_frames"])
        videos.append(run_video(window, protocol, factory, args.output / name))
    json_file(args.output / "summary.json", {"status": "complete", "environment": env, "videos": videos})


if __name__ == "__main__":
    main()

