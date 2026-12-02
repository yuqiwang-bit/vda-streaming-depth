"""Run method B with a specific Colab allocation and preserve every stage log."""

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


CUDA_PROBE = """
import json
import torch

if not torch.cuda.is_available():
    raise RuntimeError("The assigned Colab GPU is unavailable")
properties = torch.cuda.get_device_properties(0)
print(json.dumps({"device": properties.name, "memory_mib": properties.total_memory / 2**20,
                  "pytorch": str(torch.__version__), "cuda": torch.version.cuda}))
"""

SHARED_ASSET_PROBE = """
import json
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
protocol = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
upstream = root / "upstream"
revision = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
if revision != protocol["upstream_commit"]:
    raise RuntimeError("Shared VDA checkout differs from the pinned protocol")
subprocess.run(["git", "-C", str(upstream), "diff", "--exit-code", "HEAD"], check=True)
paths = [upstream / "checkpoints/video_depth_anything_vits.pth"]
paths.extend(root / "data" / (video["name"] + ".zip") for video in protocol["sequences"])
for path in paths:
    if not path.is_file():
        raise FileNotFoundError(path)
    print(path)
print("Shared assets located; the common runner verifies their SHA-256 values.")
"""


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, document):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(path)


def launch(bundle, asset_root, output, runtime_name):
    output.mkdir(parents=True, exist_ok=False)
    state_path = output / "execution.json"
    state = {
        "status": "running",
        "colab_runtime_name": runtime_name,
        "started_at_utc": utc_now(),
        "asset_root": str(asset_root),
        "stages": [],
    }
    write_json(state_path, state)
    sources = output / "source"
    results = output / "results"
    subprocess_env = {**os.environ, "GIT_OPTIONAL_LOCKS": "0"}

    def run_stage(name, arguments):
        command = [sys.executable, "-B", "-u", *map(str, arguments)]
        log = output / f"{name}.log"
        stage = {"name": name, "status": "running", "log": log.name, "argv": command}
        state["stages"].append(stage)
        write_json(state_path, state)
        print(f"B stage {name}", flush=True)
        try:
            with log.open("x", encoding="utf-8") as stream:
                stream.write(f"Colab runtime {runtime_name}\n{shlex.join(command)}\n\n")
                stream.flush()
                result = subprocess.run(command, cwd=sources, env=subprocess_env,
                                        stdout=stream, stderr=subprocess.STDOUT)
                stage["return_code"] = result.returncode
                result.check_returncode()
        except BaseException:
            stage["status"] = "failed"
            if log.is_file():
                print(log.read_text(encoding="utf-8", errors="replace")[-6000:], file=sys.stderr)
            raise
        else:
            stage["status"] = "passed"
        finally:
            write_json(state_path, state)

    try:
        sources.mkdir()
        for name in ("method.py", "protocol.json", "run_parallel.py", "run_anchor_probe.py",
                     "run_bonn_baseline.py", "verify_b.py", "prepare_assets.py", "launch_b.py"):
            shutil.copy2(bundle / name, sources / name)
        frozen = bundle / "method_config.json"
        shutil.copy2(frozen, sources / "method_config.base.json")
        settings = {**read_json(frozen), "colab_runtime_name": runtime_name}
        configuration = sources / "method_config.json"
        write_json(configuration, settings)
        protocol = sources / "protocol.json"

        run_stage("01_cuda", ["-c", CUDA_PROBE])
        run_stage("02_gate_checks", [sources / "verify_b.py", "--source-dir", sources])
        if asset_root == bundle:
            run_stage("03_assets", [
                sources / "prepare_assets.py", "--root", asset_root, "--protocol", protocol,
            ])
        else:
            run_stage("03_assets", ["-c", SHARED_ASSET_PROBE, asset_root, protocol])
        run_stage("04_evaluation", [
            sources / "run_parallel.py", "--upstream", asset_root / "upstream",
            "--data-dir", asset_root / "data", "--protocol", protocol,
            "--method", sources / "method.py", "--method-config", configuration,
            "--label", "B", "--output", results,
        ])
        run_stage("05_verification", [
            sources / "verify_b.py", "--source-dir", sources, "--run-output", results,
            "--data-dir", asset_root / "data",
        ])
        summary = read_json(results / "summary.json")
        if summary["environment"]["colab_runtime_name"] != runtime_name:
            raise RuntimeError("The measured run did not record its assigned Colab runtime")
        if read_json(results / "verification.json")["status"] != "passed":
            raise RuntimeError("B did not pass independent verification")
    except BaseException as error:
        state.update(status="failed", error=str(error))
        raise
    else:
        state.update(status="complete", summary="results/summary.json",
                     verification="results/verification.json")
        print(f"B complete: {results}", flush=True)
    finally:
        state["finished_at_utc"] = utc_now()
        write_json(state_path, state)


def main():
    bundle = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-name", required=True, help="Actual allocated Colab name: runtimes/...")
    parser.add_argument("--output", type=Path, required=True, help="A new directory for this run")
    parser.add_argument("--asset-root", type=Path, default=bundle,
                        help="Reuse pinned upstream and data from another Colab directory")
    args = parser.parse_args()
    if not re.fullmatch(r"runtimes/[^/\s]+", args.runtime_name):
        parser.error("--runtime-name must be the assigned Colab runtime resource name")
    launch(bundle, args.asset_root.resolve(), args.output.resolve(), args.runtime_name)


if __name__ == "__main__":
    main()
