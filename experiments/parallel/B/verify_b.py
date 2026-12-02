"""Validate the B decision path and inspect an executed Colab experiment."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import torch

from method import build_policy
from run_anchor_probe import load_ground_truth, scores_for_window
from run_bonn_baseline import paired_frames


def check_gate(settings):
    policy = build_policy(settings)
    reference = torch.linspace(0.2, 2.0, 4096, device="cuda", dtype=torch.float32).reshape(1, 1, 64, 64)
    median = float(reference[..., ::policy.sample_stride, ::policy.sample_stride].flatten().median().item())
    cases = (
        (reference, reference * 1.02 + 0.01 * median, True, "within_scale_and_shift_limits"),
        (reference, reference * 1.10, False, "scale_outside_limit"),
        (reference, reference + 0.05 * median, False, "shift_outside_limit"),
        (torch.ones_like(reference), torch.ones_like(reference), False, "insufficient_official_dynamic_range"),
        (reference, torch.full_like(reference, float("nan")), False, "nonfinite_fit"),
    )
    audited = []
    with torch.inference_mode():
        for before, after, expected, reason in cases:
            official = (before, ["official_cache"])
            candidate = (after, ["candidate_cache"])
            calls = []

            def decode(second_id=None):
                calls.append(second_id)
                return official if second_id is None else candidate

            ctx = SimpleNamespace(reference_ids=[0, 15, *range(27, 56)], proposed_second_id=21,
                                  eligible_ids=list(range(15, 27)), decode=decode, frame_index=56)
            chosen, audit = policy.step(ctx)
            assert calls == [None, 21]
            assert chosen is (candidate if expected else official)
            assert audit["accepted"] is expected and audit["reason"] == reason
            assert audit["selected_second_id"] == (21 if expected else 15)
            audited.append(audit)
    return audited


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def recalculate_metrics(raw, frames, video, protocol, sequence, archive_path):
    assert digest(archive_path) == sequence["sha256"]
    with ZipFile(archive_path) as archive:
        paired = paired_frames(archive, protocol["rgb_depth_tolerance_ms"] / 1000)
        stride = sequence["stride"]
        event = sequence["event_index"]
        previous = paired[(event - 1) * stride]
        shape = raw["shared_previous"].shape
        previous_depth = load_ground_truth(archive, previous, shape)
        targets = []
        for offset, row in enumerate(frames):
            pair_index = (event + offset) * stride
            pair = paired[pair_index]
            assert row["input"] == {**pair, "pair_index": pair_index}
            targets.append(load_ground_truth(archive, pair, shape))

    fit = video["shared_scale_shift"]
    errors = {}
    for branch in ("official", "method"):
        scores = scores_for_window(raw[branch], targets, raw["shared_previous"], previous_depth, fit)
        branch_errors = {}
        for key in ("absrel", "temporal_change_mae_m"):
            recorded = np.asarray([row[branch][key] for row in frames])
            rebuilt = np.asarray([row[key] for row in scores])
            np.testing.assert_allclose(rebuilt, recorded, rtol=0, atol=1e-12)
            np.testing.assert_allclose(video["metrics"][key][branch], rebuilt.mean(), rtol=0, atol=1e-12)
            branch_errors[key] = float(np.abs(rebuilt - recorded).max())
        for rebuilt, recorded in zip(scores, frames, strict=True):
            for key in ("valid_pixels", "common_valid_pixels"):
                assert rebuilt[key] == recorded[branch][key]
        errors[branch] = branch_errors
    return errors


def verify_run(run_dir, sources, data_dir):
    settings = read_json(sources / "method_config.json")
    protocol = read_json(sources / "protocol.json")
    summary = read_json(run_dir / "summary.json")
    assert summary["status"] == "complete" and summary["label"] == "B"
    assert settings["colab_runtime_name"] == summary["environment"]["colab_runtime_name"]
    assert summary["upstream_commit"] == protocol["upstream_commit"]
    assert summary["weight_sha256"] == protocol["checkpoint_sha256"]
    for field, file_name in (
        ("protocol_sha256", "protocol.json"), ("method_sha256", "method.py"),
        ("method_config_sha256", "method_config.json"), ("runner_sha256", "run_parallel.py"),
    ):
        assert summary[field] == digest(sources / file_name)

    evidence = {}
    for sequence, video in zip(protocol["sequences"], summary["videos"], strict=True):
        name = sequence["name"]
        frames = read_json(run_dir / f"{name}_frames.json")
        count = protocol["evaluation_frames"]
        assert video["sequence"] == name and video["archive_sha256"] == sequence["sha256"]
        assert len(frames) == count == video["frames"]
        assert video["encoder_calls"] == [1] * count and video["decode_calls"] == [2] * count
        assert video["prefix_max_abs"] <= 1e-5 and video["stride"] == sequence["stride"]
        acceptance = 0
        refusals = {}
        for offset, row in enumerate(frames):
            index = sequence["event_index"] + offset
            decision = row["decision"]
            proposal_id = sequence["b_proposals"][str(index)]
            official_ids = decision["official_reference_ids"]
            actual_ids = decision["actual_reference_ids"]
            assert row["sample_index"] == index
            assert decision["encoder_calls"] == 1 and decision["decode_calls"] == 2
            assert decision["cache_count_after_commit"] == protocol["cache_capacity"]
            assert decision["proposed_second_id"] == proposal_id
            assert decision["official_second_id"] == official_ids[1]
            assert decision["decode_second_ids"] == [official_ids[1], proposal_id]
            assert proposal_id in decision["eligible_ids"]
            assert len(actual_ids) == len(official_ids) == protocol["recent_frames"] + 2
            assert actual_ids[0] == official_ids[0] == 0 and actual_ids[2:] == official_ids[2:]
            assert actual_ids[1] == decision["selected_second_id"]
            assert row["input"]["pair_index"] == sequence["event_pair_index"] + offset * sequence["stride"]
            affine_scale = decision.get("affine_scale")
            shift_fraction = decision.get("affine_shift_fraction_of_official_median")
            median = decision.get("official_median_abs_inverse_depth")
            relative_spread = decision.get("official_spread_fraction")
            complete_fit = all(value is not None and math.isfinite(value) for value in
                               (affine_scale, shift_fraction, median, relative_spread))
            safe = (
                complete_fit
                and median >= settings["reference_median_floor"]
                and relative_spread >= settings["relative_spread_floor"]
                and 1 / settings["scale_factor_limit"] <= affine_scale <= settings["scale_factor_limit"]
                and abs(shift_fraction) <= settings["shift_fraction_limit"]
            )
            assert decision["accepted"] is safe
            assert actual_ids[1] == (proposal_id if safe else official_ids[1])
            acceptance += int(safe)
            if not safe:
                reason = decision["reason"]
                refusals[reason] = refusals.get(reason, 0) + 1
        assert acceptance == video["second_reference_changes"]
        with np.load(run_dir / f"{name}_raw.npz", allow_pickle=False) as raw:
            predictions = {key: raw[key] for key in ("official", "method", "shared_previous")}
        assert predictions["official"].shape == predictions["method"].shape == (count, 480, 640)
        assert predictions["shared_previous"].shape == (480, 640)
        assert all(np.isfinite(value).all() for value in predictions.values())
        equal_maps = int(np.all(predictions["official"] == predictions["method"], axis=(1, 2)).sum())
        recompute_errors = recalculate_metrics(
            predictions, frames, video, protocol, sequence, data_dir / f"{name}.zip"
        )

        metrics = video["metrics"]
        for branch in ("official", "method"):
            times = [row[branch]["latency_ms"] for row in frames]
            for key, timing in (("mean_ms", np.mean(times)), ("p50_ms", np.percentile(times, 50)),
                                ("p95_ms", np.percentile(times, 95))):
                np.testing.assert_allclose(metrics[key][branch], timing, rtol=0, atol=1e-9)
            assert metrics["peak_cuda_allocated_mib"][branch] > 0
        evidence[name] = {"accepted": acceptance, "rejected": refusals, "identical_inverse_depth_frames": equal_maps,
                          "max_score_difference_from_raw_and_png": recompute_errors}
    return {"status": "passed", "videos": evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--run-output", type=Path)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    if args.run_output and args.data_dir is None:
        parser.error("--data-dir is required when verifying saved predictions")
    if not torch.cuda.is_available():
        raise RuntimeError("Run B checks on the assigned Colab GPU")
    tests = check_gate(read_json(args.source_dir / "method_config.json"))
    result = {"synthetic_cases": len(tests), "synthetic_status": "passed"}
    if args.run_output:
        result.update(verify_run(args.run_output, args.source_dir, args.data_dir))
        (args.run_output / "verification.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("B_VERIFICATION", json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
