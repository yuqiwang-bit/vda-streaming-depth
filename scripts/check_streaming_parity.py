"""Compare independent official and fixed-controller VDA-S replays frame by frame."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import traceback

import cv2
import numpy as np
import torch
import torchvision

from adaptive_memory.controller import StreamingEngine
from adaptive_memory.upstream import ROOT, load_model_factory
from experiments.parallel.common.prepare_assets import file_sha256


# The historical same-state FP16 replay used this absolute tolerance on raw inverse depth.
ABS_TOL = 1e-6


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def rgb_frames(count, video):
    if video is None:
        # A reproducible moving texture. No annotations or downloaded clips are required.
        texture = np.random.default_rng(0).integers(0, 256, (120, 160, 3), dtype=np.uint8)
        for index in range(count):
            yield np.roll(texture, shift=index, axis=1)
        return
    reader = cv2.VideoCapture(str(video))
    try:
        for index in range(count):
            ok, frame = reader.read()
            if not ok:
                raise ValueError(f"Could not decode video frame {index} of {count}")
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        reader.release()


def validate_depth(depth, rgb):
    if depth.shape != rgb.shape[:2] or depth.dtype != np.float32 or not np.isfinite(depth).all():
        raise ValueError("Expected a finite float32 raw inverse-depth map at the original RGB resolution")


def frame_identity(index, rgb, read_ids, cache_ids):
    return {"frame_index": index, "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "read_ids": list(read_ids), "cache_ids": list(cache_ids)}


def capture_official(model, frames, settings, folder):
    folder.mkdir()
    head_calls = 0

    def tensor_spec(t):
        return {"shape": list(t.shape), "dtype": str(t.dtype), "device": str(t.device)}

    def audit_head(head, args, kwargs):
        nonlocal head_calls
        received = kwargs["cached_hidden_state_list"]
        bundles = model.frame_cache_list[:2] + model.frame_cache_list[-29:]
        if not bundles:
            if received is not None:
                raise ValueError("The official first head call received history")
        else:
            if received is None or len(received) != len(bundles[0]):
                raise ValueError(f"Missing official head history at frame {head_calls}")
            for actual, layer in zip(received, zip(*bundles, strict=True), strict=True):
                if not torch.equal(actual, torch.cat(layer, dim=1)):
                    raise ValueError(f"Official head tensors disagree with selected cache IDs at frame {head_calls}")
        if head_calls < 2:
            features, patch_h, patch_w, frames_in_call = args
            layout = {"patch_grid": [patch_h, patch_w], "current_frames": frames_in_call,
                      "features": [{"patches": tensor_spec(tokens), "cls": tensor_spec(cls)} for tokens, cls in features],
                      "history": [tensor_spec(t) for t in received] if received is not None else [],
                      "position_encoders": [name for name, _ in head.named_modules() if name.endswith("pos_encoder")]}
            write_json(folder / f"head_input_{head_calls}.json", layout)
        head_calls += 1

    with (folder / "trace.jsonl").open("w", encoding="utf-8") as trace, torch.inference_mode(), (
        model.head.register_forward_pre_hook(audit_head, with_kwargs=True)
    ):
        for index, rgb in enumerate(frames):
            before = model.frame_id_list
            # Resolve IDs in the pre-head buffer. The read-only hook independently checks the actual tensors.
            read_ids = tuple(before[:2] + before[-29:])
            depth = model.infer_video_depth_one(rgb, **settings)
            validate_depth(depth, rgb)
            ids = tuple(model.frame_id_list)
            bundles = model.frame_cache_list
            if (head_calls != index + 1 or model.id != index or len(bundles) != len(ids)
                    or len({id(bundle) for bundle in bundles}) != len(set(ids))):
                raise ValueError(f"Official frame/bundle identities disagree at frame {index}")
            np.save(folder / f"{index:05d}.npy", depth, allow_pickle=False)
            row = frame_identity(index, rgb, read_ids, ids)
            trace.write(json.dumps(row) + "\n")
            if index == 0:
                write_json(folder / "state_layout.json", [tensor_spec(t) for t in bundles[-1]])


def compare_engine(engine, frames, official, folder):
    folder.mkdir()
    sum_error, max_error, pixels, compared = 0.0, 0.0, 0, 0
    with (official / "trace.jsonl").open(encoding="utf-8") as reference, (
        folder / "trace.jsonl"
    ).open("w", encoding="utf-8") as trace:
        for index, (rgb, line) in enumerate(zip(frames, reference, strict=True)):
            expected = json.loads(line)
            result = engine.step(rgb)
            depth = result.inverse_depth
            validate_depth(depth, rgb)
            np.save(folder / f"{index:05d}.npy", depth, allow_pickle=False)
            row = frame_identity(result.frame_index, rgb, result.read_ids, result.cache_ids)
            expected_depth = np.load(official / f"{index:05d}.npy", allow_pickle=False)
            validate_depth(expected_depth, rgb)
            error = np.abs(depth.astype(np.float64) - expected_depth)
            maximum = float(error.max())
            trace.write(json.dumps({**row, "scene_generation": result.scene_generation,
                                    "shot_index": result.shot_index, "max_abs": maximum,
                                    "mean_abs": float(error.mean())}, allow_nan=False) + "\n")
            if (index != result.frame_index or result.scene_generation != 0 or result.shot_index != index
                    or result.reset is not None or expected != row):
                raise ValueError(f"Input, frame identity or ordered cache IDs differ at frame {index}")
            if maximum > ABS_TOL:
                raise ValueError(f"Raw inverse depth differs at frame {index}: max_abs={maximum:g}, atol={ABS_TOL:g}")
            sum_error += float(error.sum())
            max_error = max(max_error, maximum)
            pixels += error.size
            compared += 1
    if not pixels:
        raise ValueError("The parity replay received no frames")
    return {"frames_compared": compared, "pixels_compared": pixels, "max_abs": max_error,
            "mean_abs": sum_error / pixels, "ordered_cache_ids_equal": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, default=Path("upstream"))
    parser.add_argument("--output", type=Path, required=True, help="New directory for this parity run")
    parser.add_argument("--video", type=Path, help="Optional video in source order. Default is a synthetic RGB pan.")
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--input-size", type=int, default=518)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--fp32", action="store_true", help="Use float32 without autocast. CPU always uses float32.")
    args = parser.parse_args()
    if args.frames < 43 or args.input_size < 14:
        parser.error("Parity needs at least 43 frames to evict the first distinct non-anchor, and input size >= 14")

    git = ["git", "-C", str(ROOT)]
    team_commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    team_dirty = bool(subprocess.check_output([*git, "status", "--porcelain"], text=True).strip())
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    sequence = "video" if args.video else "synthetic-pan"
    settings = {"input_size": args.input_size, "device": args.device, "fp32": args.fp32 or args.device == "cpu"}
    config = {"reference_policy": "fixed", "cut_policy": "disabled", "model": "vits_relative", **settings,
              "frames": args.frames, "sequence": sequence, "video": args.video.name if args.video else None,
              "generator": None if args.video else "numpy.default_rng(0), uint8 120x160, roll right 1 px/frame",
              "atol": ABS_TOL, "rtol": 0}
    # JSON is valid YAML. Keep the run-level config readable without another dependency.
    config_path = output / "config.yaml"
    write_json(config_path, config)
    run = {"schema_version": 1, "run_id": output.name, "experiment_id": "E0", "purpose": "baseline_parity",
           "status": "running", "sequence_id": sequence, "output_representation": "raw_relative_inverse_depth",
           "config_sha256": file_sha256(config_path), "team_commit": team_commit, "team_dirty": team_dirty,
           "python": platform.python_version(), "os": platform.platform(),
           "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
           "torch_cuda": torch.version.cuda, "numpy": np.__version__,
           "opencv": cv2.__version__, "device": args.device}
    metadata = output / "run_metadata.json"
    write_json(metadata, run)
    try:
        sources = sorted((ROOT / "adaptive_memory").glob("*.py")) + [Path(__file__).resolve()]
        run["source_sha256"] = {p.relative_to(ROOT).as_posix(): file_sha256(p) for p in sources}
        if args.device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA is unavailable to this PyTorch installation")
            run.update(gpu=torch.cuda.get_device_name(), gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory)
            if shutil.which("nvidia-smi"):
                query = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                       capture_output=True, text=True)
                if query.returncode == 0:
                    run["nvidia_drivers"] = query.stdout.splitlines()
        if args.video is not None:
            run["video_sha256"] = file_sha256(args.video)
        create_model, provenance = load_model_factory(args.upstream, args.device)
        run.update(provenance)
        root = output / sequence
        root.mkdir()
        capture_official(create_model(), rgb_frames(args.frames, args.video), settings, root / "official")
        engine = StreamingEngine(create_model(), **settings)
        run.update(compare_engine(engine, rgb_frames(args.frames, args.video), root / "official", root / "engine"))
        run["status"] = "passed"
    except BaseException as exc:
        run.update(status="failed", error=str(exc), traceback=traceback.format_exc())
        run["saved_frames"] = {name: sum(1 for _ in (output / sequence / name).glob("*.npy"))
                               for name in ("official", "engine")}
        raise
    finally:
        write_json(metadata, run)
    print(f"Compared {run['frames_compared']} frames, max_abs={run['max_abs']:g}, mean_abs={run['mean_abs']:g}")


if __name__ == "__main__":
    main()
