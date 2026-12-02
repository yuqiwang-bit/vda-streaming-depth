"""Launch the fixed A replay on its dedicated Colab runtime and preserve logs."""

import hashlib
import importlib.metadata
import json
import platform
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from method import build_policy


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    part.replace(path)


def verify_coverage(config):
    """Check the distributed support gate and its single-decode fallback on CUDA."""
    official = torch.full((4, 4), 0.65, device="cuda")
    concentrated = official.clone()
    concentrated[:2, :2] = 0.98
    distributed = official.clone()
    distributed[:2, :2] = 0.78
    distributed[0, 2:] = 0.78
    distributed[1, 2] = 0.78
    distributed[2:, :2] = 0.78

    def normalized(cosines):
        return torch.stack((cosines, (1 - cosines.square()).sqrt()), dim=-1)

    grid = torch.zeros((4, 4, 2), device="cuda")
    grid[..., 0] = 1
    policy = build_policy(config)

    def check(ids, expected):
        calls = []

        def decode(second_id=None):
            calls.append(second_id)
            return ("output", "selected_cache")

        context = SimpleNamespace(
            reference_ids=(0, 41),
            eligible_ids=ids,
            history_grids={41: normalized(official), 42: normalized(concentrated), 43: normalized(distributed)},
            grid=grid,
            decode=decode,
        )
        decoded, audit = policy.step(context)
        assert decoded == ("output", "selected_cache")
        assert audit["selected_second_id"] == expected
        assert calls == ([None] if expected == 41 else [expected])
        return audit

    narrow = check((41, 42), 41)
    mixed = check((41, 42, 43), 43)
    chosen = next(x for x in mixed["candidates"] if x["frame_id"] == 43)
    assert chosen["support_cells_by_quadrant"] == [4, 3, 4, 0]
    return {"concentrated_only": narrow, "distributed": mixed, "one_decode_per_case": True}


def main():
    root = Path(__file__).resolve().parent
    config = json.loads((root / "method_config.json").read_text(encoding="utf-8"))
    run = root / "run-v1"
    record = root / "run_manifest.json"
    if record.exists() or run.exists():
        raise RuntimeError("Run already initialized in this workspace")
    if not torch.cuda.is_available():
        raise RuntimeError("The A experiment requires its Colab GPU")
    assets = root / "assets.json"
    if not assets.is_file():
        raise FileNotFoundError("Asset preparation manifest missing")
    command = [sys.executable, "-u", str(root / "run_parallel.py"),
               "--upstream", str(root / "upstream"), "--data-dir", str(root / "data"),
               "--protocol", str(root / "protocol.json"), "--method", str(root / "method.py"),
               "--method-config", str(root / "method_config.json"), "--label", "A",
               "--output", str(run)]
    info = {
        "state": "validating", "command": shlex.join(command),
        "runtime": config["colab_runtime_name"],
        "python": platform.python_version(), "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "source_sha256": {name: digest(root / name) for name in (
            "launch_A.py", "method.py", "method_config.json", "protocol.json",
            "run_parallel.py", "run_anchor_probe.py", "run_bonn_baseline.py"
        )},
        "packages": {name: importlib.metadata.version(name)
                     for name in ("numpy", "einops", "easydict", "torchvision", "decord")},
    }
    write_json(record, info)
    try:
        smoke = verify_coverage(config)
        write_json(root / "policy_check.json", smoke)
        info["state"] = "running"
        write_json(record, info)
        subprocess.run(command, cwd=root, check=True, timeout=540)
        if not (run / "summary.json").is_file():
            raise FileNotFoundError("Completed runner did not save summary.json")
        info["state"] = "complete"
    except Exception as exc:
        info["state"] = "failed"
        info["failure"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json(record, info)


if __name__ == "__main__":
    main()
