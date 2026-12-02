"""Fetch the pinned VDA-S source, weight and Bonn archives on a Colab runtime."""

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(path, url, expected):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        partial = path.with_suffix(path.suffix + ".part")
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2",
                        "--connect-timeout", "25", "--max-time", "420", "--output", str(partial), url],
                       check=True)
        if file_sha256(partial) != expected:
            raise RuntimeError(f"Unexpected downloaded SHA-256 for {path.name}")
        partial.replace(path)
    if file_sha256(path) != expected:
        raise RuntimeError(f"Unexpected existing SHA-256 for {path.name}")
    print(f"Verified {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    upstream = args.root / "upstream"
    upstream.mkdir(parents=True, exist_ok=True)
    revision = protocol["upstream_commit"]
    if not (upstream / ".git").is_dir():
        subprocess.run(["git", "init", str(upstream)], check=True)
        subprocess.run(["git", "-C", str(upstream), "fetch", "--depth", "1",
                        "https://github.com/DepthAnything/Video-Depth-Anything.git", revision], check=True, timeout=150)
        subprocess.run(["git", "-C", str(upstream), "checkout", "--detach", "FETCH_HEAD"], check=True)
    actual = subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip()
    if actual != revision:
        raise RuntimeError(f"Expected the pinned VDA revision {revision}, received {actual}")
    subprocess.run(["git", "-C", str(upstream), "diff", "--exit-code", "HEAD"], check=True)
    missing = [module for module in ("einops", "easydict") if importlib.util.find_spec(module) is None]
    if missing:
        subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True, timeout=120)
    fetch(upstream / "checkpoints/video_depth_anything_vits.pth",
          protocol["checkpoint_url"], protocol["checkpoint_sha256"])
    for sequence in protocol["sequences"]:
        fetch(args.root / "data" / (sequence["name"] + ".zip"), sequence["url"], sequence["sha256"])


if __name__ == "__main__":
    main()
