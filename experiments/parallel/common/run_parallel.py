"""Replay the official and one modified VDA-S stream on the shared Bonn windows."""

import argparse
import gc
import importlib.util
import json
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
from run_bonn_baseline import json_file, paired_frames, sha256


class StepContext:
    """Decode one already encoded RGB frame with a choice of second reference."""

    def __init__(self, adapter, features, input_shape, official_cache):
        self.model = adapter.model
        self.sequence = adapter.sequence["name"]
        self.frame_index = self.model.id
        self.input_shape = input_shape
        ids = tuple(self.model.frame_id_list)
        recent = adapter.protocol["recent_frames"]
        capacity = adapter.protocol["cache_capacity"]
        if len(ids) != capacity or len(self.model.frame_cache_list) != capacity or ids[0] != 0:
            raise RuntimeError("Unexpected cache at the evaluation start")
        if ids != tuple(sorted(set(ids))):
            raise RuntimeError("Expected distinct chronological frame IDs in steady state")
        self.reference_ids = ids[:2] + ids[-recent:]
        self.eligible_ids = ids[1:-recent]
        self.proposed_second_id = adapter.sequence["b_proposals"][str(self.frame_index)]
        if self.proposed_second_id not in self.eligible_ids:
            raise RuntimeError("The fixed proposal is absent from the stored older frames")
        self.grid = adapter.grids.get(self.frame_index)
        self.history_grids = {index: adapter.grids[index] for index in ids if index in adapter.grids}
        self._features = features
        self._official_cache = official_cache
        self._origin_decode = adapter.original_depth
        self._stored_cache = dict(zip(ids, self.model.frame_cache_list, strict=True))
        self.calls = []

    def decode(self, second_id=None):
        official = self.reference_ids[1]
        second_id = official if second_id is None else int(second_id)
        if second_id not in self.eligible_ids:
            raise ValueError(f"Second reference {second_id} is not eligible")
        if second_id == official:
            cache = self._official_cache
        else:
            candidate = self._stored_cache[second_id]
            cache = [torch.cat((tensor[:, :1], ref, tensor[:, 2:]), dim=1)
                     for tensor, ref in zip(self._official_cache, candidate, strict=True)]
        result = self._origin_decode(self._features, self.input_shape, cached_hidden_state_list=cache)
        self.calls.append((second_id, result))
        return result


class PolicyAdapter:
    """Use the original stream for preprocessing and cache commits."""

    def __init__(self, model, policy, protocol, sequence, label):
        self.model = model
        self.policy = policy
        self.protocol = protocol
        self.sequence = sequence
        self.label = label
        self.grids = {}
        self.audit = {}
        self.original_features = model.forward_features
        self.original_depth = model.forward_depth
        self.encoder_calls = 0

    def __enter__(self):
        self.model.forward_features = self.forward_features
        self.model.forward_depth = self.forward_depth
        return self

    def __exit__(self, *exc):
        del self.model.forward_features
        del self.model.forward_depth

    def forward_features(self, image):
        self.encoder_calls += 1
        features = self.original_features(image)
        if self.policy.uses_grid:
            height, width = image.shape[-2] // 14, image.shape[-1] // 14
            size = self.protocol["descriptor_grid"]
            tokens = features[-1][0][0].reshape(height, width, -1).permute(2, 0, 1).unsqueeze(0)
            pooled = F.adaptive_avg_pool2d(tokens.float(), (size, size))[0].permute(1, 2, 0)
            self.grids[self.model.id] = F.normalize(pooled, dim=-1)
        return features

    def forward_depth(self, features, input_shape, cached_hidden_state_list=None):
        if self.model.id < self.sequence["event_index"]:
            return self.original_depth(features, input_shape, cached_hidden_state_list=cached_hidden_state_list)

        state_index = self.model.id
        ids_before = tuple(self.model.frame_id_list)
        tensors_before = tuple(self.model.frame_cache_list)
        context = StepContext(self, features, input_shape, cached_hidden_state_list)
        decoded, audit = self.policy.step(context)
        if self.model.id != state_index or tuple(self.model.frame_id_list) != ids_before:
            raise RuntimeError("The policy changed stream metadata outside the official commit")
        if len(self.model.frame_cache_list) != len(tensors_before) or any(
            old is not new for old, new in zip(tensors_before, self.model.frame_cache_list, strict=True)
        ):
            raise RuntimeError("The policy changed stored cache tensors outside the official commit")
        chosen = [frame_id for frame_id, output in context.calls if output is decoded]
        if len(chosen) != 1 or int(audit["selected_second_id"]) != chosen[0]:
            raise RuntimeError("Policy must return one of this frame's actual decoded branches")
        read_second = [frame_id for frame_id, _ in context.calls]
        if self.label == "B":
            if read_second != [context.reference_ids[1], context.proposed_second_id]:
                raise RuntimeError("B must decode the official and predeclared proposal once each")
        elif len(read_second) != 1:
            raise RuntimeError("A and C each decode once")
        if self.label == "C" and chosen[0] != context.reference_ids[1]:
            raise RuntimeError("C must use the official second reference")
        self.audit[state_index] = {
            **audit,
            "official_reference_ids": list(context.reference_ids),
            "actual_reference_ids": [context.reference_ids[0], chosen[0], *context.reference_ids[2:]],
            "eligible_ids": list(context.eligible_ids),
            "decode_second_ids": read_second,
            "decode_calls": len(read_second),
        }
        return decoded

    def finish_frame(self):
        if self.policy.uses_grid:
            active = set(self.model.frame_id_list)
            self.grids = {index: grid for index, grid in self.grids.items() if index in active}


def replay(model, images, sequence, protocol, policy, label):
    start = sequence["event_index"]
    pre_start = start - protocol["calibration_frames"]
    predictions = []
    latency = []
    adapter = None if policy is None else PolicyAdapter(model, policy, protocol, sequence, label)
    if adapter is not None:
        adapter.__enter__()
    try:
        with torch.inference_mode():
            for index, image in enumerate(images):
                timed = index >= start
                if index == start:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                if adapter is not None:
                    adapter.encoder_calls = 0
                if timed:
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                result = model.infer_video_depth_one(image, input_size=protocol["input_size"], device="cuda", fp32=False)
                if adapter is not None:
                    adapter.finish_frame()
                if timed:
                    torch.cuda.synchronize()
                    latency.append((time.perf_counter() - t0) * 1000)
                    if adapter is not None:
                        if adapter.encoder_calls != 1:
                            raise RuntimeError("Expected one image encoder call per evaluation frame")
                        adapter.audit[index]["encoder_calls"] = adapter.encoder_calls
                        adapter.audit[index]["cache_count_after_commit"] = len(model.frame_cache_list)
                        if len(model.frame_cache_list) != protocol["cache_capacity"] or model.frame_id_list[0] != 0:
                            raise RuntimeError("The official stream cache invariant was lost")
                if index >= pre_start:
                    if result.shape != image.shape[:2] or not np.isfinite(result).all():
                        raise RuntimeError(f"Invalid depth at sampled frame {index}")
                    predictions.append(result.astype(np.float32, copy=False))
                if index == start - 1 or index == len(images) - 1:
                    print(f"{sequence['name']} {label}: completed sampled index {index}", flush=True)
    finally:
        if adapter is not None:
            adapter.__exit__()
    measurement = {
        "mean_ms": float(np.mean(latency)),
        "p50_ms": float(np.percentile(latency, 50)),
        "p95_ms": float(np.percentile(latency, 95)),
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "latency_ms": latency,
    }
    return predictions, measurement, {} if adapter is None else adapter.audit


def load_method(path):
    spec = importlib.util.spec_from_file_location("vda_parallel_policy", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import method {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def run_sequence(factory, method, settings, protocol, sequence, archive_path, archive_hash, output, label):
    start = sequence["event_index"]
    pre = protocol["calibration_frames"]
    post = protocol["evaluation_frames"]
    finish = start + post
    if archive_hash != sequence["sha256"]:
        raise RuntimeError(f"Archive hash differs for {sequence['name']}")
    with ZipFile(archive_path) as archive:
        matches = paired_frames(archive, protocol["rgb_depth_tolerance_ms"] / 1000)
        indexed = [dict(row, pair_index=index) for index, row in enumerate(matches)]
        sample = indexed[::sequence["stride"]][:finish]
        if len(sample) != finish or sample[start]["pair_index"] != sequence["event_pair_index"]:
            raise RuntimeError("Frame selection differs from the common Bonn windows")
        if [sample[start-pre]["pair_index"], sample[start-1]["pair_index"]] != sequence["calibration_pairs"]:
            raise RuntimeError("Calibration indices do not match protocol")
        if [sample[start]["pair_index"], sample[finish-1]["pair_index"]] != sequence["evaluation_pairs"]:
            raise RuntimeError("Evaluation indices do not match protocol")
        images = [cv2.cvtColor(read_bgr(archive, pair), cv2.COLOR_BGR2RGB) for pair in sample]
        targets = [load_ground_truth(archive, pair, image.shape[:2])
                   for pair, image in zip(sample[start-pre:], images[start-pre:], strict=True)]

    baseline_model = factory()
    ref, perf_ref, _ = replay(baseline_model, images, sequence, protocol, None, "official")
    del baseline_model
    gc.collect()
    torch.cuda.empty_cache()

    method_model = factory()
    policy = method.build_policy(settings)
    test, perf_test, audit = replay(method_model, images, sequence, protocol, policy, label)
    del method_model, policy, images
    gc.collect()
    torch.cuda.empty_cache()
    for reference, changed in zip(ref[:pre], test[:pre], strict=True):
        np.testing.assert_allclose(reference, changed, atol=1e-6, rtol=0)
    replay_error = float(max(np.max(np.abs(reference - changed))
                             for reference, changed in zip(ref[:pre], test[:pre], strict=True)))
    scale_shift = shared_fit(ref[:pre], targets[:pre])
    official_scores = scores_for_window(ref[pre:], targets[pre:], ref[pre-1], targets[pre-1], scale_shift)
    method_scores = scores_for_window(test[pre:], targets[pre:], ref[pre-1], targets[pre-1], scale_shift)
    per_frame = []
    for offset, (official, variant) in enumerate(zip(official_scores, method_scores, strict=True)):
        index = start + offset
        per_frame.append({
            "sample_index": index,
            "input": sample[index],
            "official": {**official, "latency_ms": perf_ref["latency_ms"][offset]},
            "method": {**variant, "latency_ms": perf_test["latency_ms"][offset]},
            "decision": audit[index],
        })
    metrics = {}
    for key in ("absrel", "temporal_change_mae_m"):
        official = float(np.mean([row[key] for row in official_scores]))
        variant = float(np.mean([row[key] for row in method_scores]))
        metrics[key] = {"official": official, "method": variant,
                        "relative_change_percent": (variant / official - 1) * 100,
                        "previous_official": sequence["previous_official"][key]}
    for key in ("mean_ms", "p50_ms", "p95_ms", "peak_cuda_allocated_mib"):
        official, variant = perf_ref[key], perf_test[key]
        metrics[key] = {"official": official, "method": variant,
                        "relative_change_percent": (variant / official - 1) * 100}
    stem = sequence["name"]
    json_file(output / f"{stem}_frames.json", per_frame)
    np.savez_compressed(output / f"{stem}_raw.npz",
                        official=np.stack(ref[pre:]), method=np.stack(test[pre:]), shared_previous=ref[pre-1])
    changed_count = sum(row["decision"]["actual_reference_ids"][1] != row["decision"]["official_reference_ids"][1]
                        for row in per_frame)
    return {
        "sequence": stem, "archive_sha256": archive_hash, "frames": len(per_frame),
        "start_sample": start, "stride": sequence["stride"], "prefix_max_abs": replay_error,
        "shared_scale_shift": scale_shift, "second_reference_changes": changed_count,
        "encoder_calls": [row["decision"]["encoder_calls"] for row in per_frame],
        "decode_calls": [row["decision"]["decode_calls"] for row in per_frame],
        "metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--method", type=Path, required=True)
    parser.add_argument("--method-config", type=Path, required=True)
    parser.add_argument("--label", choices=("A", "B", "C"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Run this experiment on the assigned Colab CUDA GPU")
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    settings = json.loads(args.method_config.read_text(encoding="utf-8"))
    upstream = args.upstream.resolve()
    revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if revision != protocol["upstream_commit"]:
        raise ValueError("Incorrect official VDA commit")
    subprocess.run(["git", "-C", str(upstream), "diff", "--exit-code", "HEAD"], check=True)
    checkpoint = upstream / "checkpoints/video_depth_anything_vits.pth"
    weight_hash = sha256(checkpoint)
    if weight_hash != protocol["checkpoint_sha256"]:
        raise ValueError("Incorrect VDA-S checkpoint")
    sys.path.insert(0, str(upstream))
    from video_depth_anything.video_depth_stream import VideoDepthAnything

    state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)

    def create_model():
        network = VideoDepthAnything(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
        network.load_state_dict(state_dict, strict=True)
        return network.cuda().eval()

    method = load_method(args.method)
    args.output.mkdir(parents=True, exist_ok=False)
    json_file(args.output / "protocol.json", protocol)
    json_file(args.output / "method_config.json", settings)
    environment = {
        "gpu": torch.cuda.get_device_name(0), "gpu_total_mib": torch.cuda.get_device_properties(0).total_memory / 2**20,
        "torch": str(torch.__version__), "cuda": torch.version.cuda, "python": platform.python_version(),
        "numpy": np.__version__, "opencv": cv2.__version__,
        "xformers_installed": importlib.util.find_spec("xformers") is not None,
        "colab_runtime_name": settings.get("colab_runtime_name"),
    }
    json_file(args.output / "environment.json", environment)
    results = []
    for sequence in protocol["sequences"]:
        archive_path = args.data_dir / (sequence["name"] + ".zip")
        outcome = run_sequence(create_model, method, settings, protocol, sequence, archive_path,
                               sha256(archive_path), args.output, args.label)
        results.append(outcome)
        print("SEQUENCE_RESULT", json.dumps(outcome, allow_nan=False), flush=True)
    summary = {
        "status": "complete", "label": args.label, "environment": environment,
        "upstream_commit": revision, "weight_sha256": weight_hash,
        "protocol_sha256": sha256(args.protocol), "method_sha256": sha256(args.method),
        "method_config_sha256": sha256(args.method_config), "runner_sha256": sha256(Path(__file__)),
        "videos": results,
    }
    json_file(args.output / "summary.json", summary)
    print("PARALLEL_RESULT", json.dumps(summary, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
