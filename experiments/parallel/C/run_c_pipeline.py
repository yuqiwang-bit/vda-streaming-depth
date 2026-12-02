"""Run and independently audit the C benchmark on its dedicated Colab GPU."""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from run_anchor_probe import load_ground_truth, scores_for_window
from run_bonn_baseline import json_file, paired_frames, sha256


def run_logged(workspace, logfile, script, arguments):
    command = [sys.executable, "-u", str(workspace / script), *map(str, arguments)]
    with logfile.open("x", encoding="utf-8") as output:
        output.write(shlex.join(command) + "\n")
        output.flush()
        with subprocess.Popen(command, cwd=workspace, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) as process:
            for line in process.stdout:
                output.write(line)
                output.flush()
                print(line, end="", flush=True)
            returncode = process.wait()
    if returncode:
        raise subprocess.CalledProcessError(returncode, command)


def verify_trace(rows, settings, protocol):
    touched_regions = 0
    spatially_varying_frames = 0
    for row in rows:
        decision = row["decision"]
        official_ids = decision["official_reference_ids"]
        assert len(official_ids) == protocol["recent_frames"] + 2
        assert official_ids[0] == 0 and decision["actual_reference_ids"] == official_ids
        assert decision["selected_second_id"] == official_ids[1]
        assert decision["decode_second_ids"] == [official_ids[1]]
        assert decision["decode_calls"] == decision["encoder_calls"] == 1
        assert decision["gated_key_index"] == 1
        assert decision["cache_count_after_commit"] == protocol["cache_capacity"]
        assert sum(decision["attention_calls"].values()) == 8
        weights = np.asarray(decision["region_weights"], dtype=np.float64)
        assert weights.shape == (protocol["descriptor_grid"],) * 2
        assert np.isfinite(weights).all() and weights.min() >= settings["weight_floor"] - 1e-7
        assert weights.max() <= 1 + 1e-7
        count = int((weights < 1.0).sum())
        assert count == decision["downweighted_region_count"]
        touched_regions += count
        spatially_varying_frames += int(np.ptp(weights) > 1e-6)
    return {"downweighted_regions": touched_regions, "spatially_varying_frames": spatially_varying_frames}


def recalculate_window(workspace, result, sequence, estimate, protocol, settings):
    archive_path = workspace / "data" / (sequence["name"] + ".zip")
    stem = sequence["name"]
    assert sha256(archive_path) == sequence["sha256"] == estimate["archive_sha256"]
    trace = json.loads((result / f"{stem}_frames.json").read_text())
    with np.load(result / f"{stem}_raw.npz", allow_pickle=False) as raw:
        baseline, method, shared_previous = raw["official"], raw["method"], raw["shared_previous"]
    assert baseline.shape == method.shape == (protocol["evaluation_frames"], *shared_previous.shape)
    assert all(np.isfinite(value).all() for value in (baseline, method, shared_previous))
    count = protocol["evaluation_frames"]
    assert estimate["frames"] == len(trace) == count and estimate["prefix_max_abs"] <= 1e-6
    assert estimate["second_reference_changes"] == 0
    start = sequence["event_index"]
    assert [r["sample_index"] for r in trace] == list(range(start, start + count))
    mask_checks = verify_trace(trace, settings, protocol)

    with ZipFile(archive_path) as archive:
        pairs = paired_frames(archive, protocol["rgb_depth_tolerance_ms"] / 1000)
        sample = pairs[::sequence["stride"]]
        previous_target = load_ground_truth(archive, sample[start - 1], shared_previous.shape)
        targets = [load_ground_truth(archive, pair, shared_previous.shape) for pair in sample[start:start + count]]

    for mode, values in (("official", baseline), ("method", method)):
        recalculated = scores_for_window(values, targets, shared_previous, previous_target,
                                         estimate["shared_scale_shift"])
        for metric in ("absrel", "temporal_change_mae_m"):
            actual = np.asarray([row[metric] for row in recalculated])
            logged = np.asarray([row[mode][metric] for row in trace])
            np.testing.assert_allclose(actual, logged, atol=1e-8, rtol=0)
            np.testing.assert_allclose(actual.mean(), estimate["metrics"][metric][mode], atol=1e-8, rtol=0)
        latency = np.asarray([row[mode]["latency_ms"] for row in trace])
        for metric, value in (("mean_ms", latency.mean()), ("p50_ms", np.percentile(latency, 50)),
                              ("p95_ms", np.percentile(latency, 95))):
            np.testing.assert_allclose(estimate["metrics"][metric][mode], value, atol=1e-8, rtol=0)
        peak = estimate["metrics"]["peak_cuda_allocated_mib"][mode]
        assert np.isfinite(peak) and peak > 0
    return {"sequence": stem, **mask_checks, "verified_frames": count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runtime-name", required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Run C on its assigned independent Colab GPU")
    if not args.runtime_name.startswith("runtimes/"):
        raise ValueError("Use the assigned C runtime resource name")
    workspace = args.workspace.resolve()
    output = args.output.resolve()
    protocol_path = workspace / "protocol.json"
    protocol = json.loads(protocol_path.read_text())
    settings = json.loads((workspace / "method_config.json").read_text())
    settings["colab_runtime_name"] = args.runtime_name
    output.mkdir(parents=True, exist_ok=False)
    config = output / "method_config.json"
    json_file(config, settings)
    common = ["--upstream", workspace / "upstream", "--data-dir", workspace / "data",
              "--protocol", protocol_path, "--method-config", config]
    run_logged(workspace, output / "verification.log", "verify_c.py",
               [*common, "--output", output / "verification_c.json"])
    results = output / "results"
    run_logged(workspace, output / "benchmark.log", "run_parallel.py",
               [*common, "--method", workspace / "method.py", "--label", "C", "--output", results])

    summary = json.loads((results / "summary.json").read_text())
    assert summary["status"] == "complete" and summary["label"] == "C"
    assert summary["environment"]["colab_runtime_name"] == args.runtime_name
    assert summary["protocol_sha256"] == sha256(protocol_path)
    assert summary["method_sha256"] == sha256(workspace / "method.py")
    assert summary["method_config_sha256"] == sha256(config)
    parity = json.loads((output / "verification_c.json").read_text())
    assert parity["status"] == "passed"
    audit = [recalculate_window(workspace, results, video, estimate, protocol, settings)
             for video, estimate in zip(protocol["sequences"], summary["videos"], strict=True)]
    json_file(output / "audit_c.json", {"status": "passed", "parity": parity, "sequences": audit})
    print("C_AUDIT", json.dumps(audit, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
