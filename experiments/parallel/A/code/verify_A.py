"""Recompute A's window metrics from raw depths and audit its cache choices."""

import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

import numpy as np

from run_anchor_probe import load_ground_truth, scores_for_window
from run_bonn_baseline import paired_frames, sha256


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def inspect_window(root, protocol, expected, summary):
    run = root / "run-v1"
    name = expected["name"]
    window = load(run / f"{name}_frames.json")
    assert len(window) == protocol["evaluation_frames"] == summary["frames"]
    start = expected["event_index"]
    assert [row["sample_index"] for row in window] == list(range(start, start + len(window)))
    assert [row["input"]["pair_index"] for row in window] == list(
        range(expected["evaluation_pairs"][0], expected["evaluation_pairs"][1] + 1, expected["stride"])
    )
    changes = 0
    for row in window:
        choice = row["decision"]
        control = choice["official_reference_ids"]
        active = choice["actual_reference_ids"]
        assert len(control) == len(active) == 2 + protocol["recent_frames"]
        assert active[0] == control[0] == 0 and active[2:] == control[2:]
        assert len(active) == len(set(active)) and active == sorted(active)
        assert choice["encoder_calls"] == choice["decode_calls"] == 1
        assert choice["decode_second_ids"] == [active[1]]
        assert active[1] == choice["selected_second_id"] and active[1] in choice["eligible_ids"]
        eligible = [item for item in choice["candidates"] if item["passes"]]
        best = max(eligible, key=lambda item: (
            item["support_quadrants"], item["support_cells"], item["median_advantage"], -item["frame_id"],
        ), default=None)
        assert active[1] == (best["frame_id"] if best else control[1])
        changes += active[1] != control[1]
    assert changes == summary["second_reference_changes"]
    assert summary["prefix_max_abs"] <= 1e-6

    data = root / "data" / f"{name}.zip"
    assert sha256(data) == summary["archive_sha256"] == expected["sha256"]
    with ZipFile(data) as archive, np.load(run / f"{name}_raw.npz", allow_pickle=False) as depth:
        pairs = paired_frames(archive, protocol["rgb_depth_tolerance_ms"] / 1000)
        size = depth["shared_previous"].shape
        previous = load_ground_truth(archive, pairs[expected["calibration_pairs"][1]], size)
        targets = [load_ground_truth(archive, row["input"], size) for row in window]
        for kind in ("official", "method"):
            predictions = depth[kind]
            assert predictions.shape == (len(window), *size) and np.isfinite(predictions).all()
            verified = scores_for_window(predictions, targets, depth["shared_previous"], previous,
                                         summary["shared_scale_shift"])
            for metric in ("absrel", "temporal_change_mae_m"):
                values = [frame[metric] for frame in verified]
                np.testing.assert_allclose(values, [row[kind][metric] for row in window], rtol=0, atol=1e-10)
                np.testing.assert_allclose(np.mean(values), summary["metrics"][metric][kind], rtol=0, atol=1e-10)
            samples = np.array([row[kind]["latency_ms"] for row in window])
            assert np.isfinite(samples).all() and (samples > 0).all()
            for metric, statistic in (("mean_ms", samples.mean()), ("p50_ms", np.percentile(samples, 50)),
                                      ("p95_ms", np.percentile(samples, 95))):
                np.testing.assert_allclose(statistic, summary["metrics"][metric][kind], rtol=0, atol=1e-10)
            memory = summary["metrics"]["peak_cuda_allocated_mib"][kind]
            assert np.isfinite(memory) and memory > 0
    return {"sequence": name, "frames": len(window), "second_reference_changes": changes,
            "cache_selection": "passed", "raw_quality_and_latency_aggregates": "passed"}


def main():
    root = Path(__file__).resolve().parent
    run = root / "run-v1"
    protocol = load(root / "protocol.json")
    summary = load(run / "summary.json")
    manifest = load(root / "run_manifest.json")
    assets = load(root / "assets.json")
    assert manifest["state"] == summary["status"] == "complete"
    assert manifest["runtime"] == assets["runtime_name"] == summary["environment"]["colab_runtime_name"]
    assert manifest["gpu"] == assets["gpu"] == summary["environment"]["gpu"]
    for name, expected in manifest["source_sha256"].items():
        assert sha256(root / name) == expected
    assert summary["protocol_sha256"] == manifest["source_sha256"]["protocol.json"]
    assert summary["weight_sha256"] == protocol["checkpoint_sha256"]
    assert summary["upstream_commit"] == assets["revision"] == protocol["upstream_commit"]
    verified = [inspect_window(root, protocol, expected, window)
                for expected, window in zip(protocol["sequences"], summary["videos"], strict=True)]
    report = {"runtime": manifest["runtime"], "gpu": manifest["gpu"], "result": "passed",
              "videos": verified, "source_sha256": manifest["source_sha256"]}
    (root / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print("VERIFIED_A", json.dumps(report), flush=True)

    small = root / "coverage_A_results.zip"
    with ZipFile(small, "w", compression=ZIP_DEFLATED, compresslevel=3) as bundle:
        for name in ("run_parallel.py", "run_bonn_baseline.py", "run_anchor_probe.py", "method.py",
                     "method_config.json", "protocol.json", "launch_A.py", "verify_A.py"):
            bundle.write(root / name, f"code/{name}")
        for name in ("assets.json", "run_manifest.json", "pipeline_launch.json", "policy_check.json",
                     "colab_A.log", "verification.json"):
            bundle.write(root / name, name)
        for path in sorted(run.glob("*.json")):
            bundle.write(path, f"results/{path.name}")
    raw = root / "coverage_A_raw.zip"
    with ZipFile(raw, "w", compression=ZIP_STORED) as bundle:
        for path in sorted(run.glob("*_raw.npz")):
            bundle.write(path, path.name)
        for path in sorted(run.glob("*.json")):
            bundle.write(path, path.name)
    packages = [{"name": path.name, "bytes": path.stat().st_size, "sha256": sha256(path),
                 "remote_path": str(path).lstrip("/")} for path in (small, raw)]
    (root / "export_manifest.json").write_text(json.dumps(packages, indent=2) + "\n")
    print("A_EXPORT", json.dumps(packages), flush=True)


if __name__ == "__main__":
    main()
