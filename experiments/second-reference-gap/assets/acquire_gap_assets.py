"""Acquire the pinned VDA-S and only the two Bonn development sequences in Colab."""

import argparse
import fcntl
import hashlib
import http.client
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

PROTOCOL_SHA256 = "44177ba83d8571f2e48cd23c4a7323c81f38ca398afe7e5ebe3118fc25d3625c"
BONN_BYTES = {
    "rgbd_bonn_kidnapping_box": 618957920,
    "rgbd_bonn_person_tracking": 329482910,
}
CHUNK_BYTES = 32 * 2**20
WORKERS = 6
ATTEMPTS = 4


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    partial = path.with_suffix(path.suffix + ".tmp")
    partial.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    partial.replace(path)


def check_file(path, expected, size=None):
    return path.is_file() and (size is None or path.stat().st_size == size) and sha256(path) == expected


def prepare_upstream(root, protocol):
    path = root / "upstream"
    path.mkdir(exist_ok=True)
    revision = protocol["upstream_commit"]
    if not (path / ".git").is_dir():
        subprocess.run(["git", "init", str(path)], check=True, timeout=25)
    result = subprocess.run(["git", "-C", str(path), "rev-parse", "--verify", "HEAD"],
                            capture_output=True, text=True, timeout=20)
    if result.returncode:
        subprocess.run(["git", "-C", str(path), "fetch", "--depth", "1",
                        "https://github.com/DepthAnything/Video-Depth-Anything.git", revision],
                       check=True, timeout=150)
        subprocess.run(["git", "-C", str(path), "checkout", "--detach", "FETCH_HEAD"],
                       check=True, timeout=25)
    actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if actual != revision:
        raise RuntimeError(f"Expected VDA revision {revision}, found {actual} at the shared upstream")
    subprocess.run(["git", "-C", str(path), "diff", "--exit-code", "HEAD"], check=True)
    return path


def prepare_weight(upstream, protocol):
    weight = upstream / "checkpoints/video_depth_anything_vits.pth"
    weight.parent.mkdir(exist_ok=True)
    expected = protocol["checkpoint_sha256"]
    if not check_file(weight, expected):
        partial = weight.with_suffix(".pth.incoming")
        subprocess.run(["curl", "-fLsS", "--retry", "2", "--connect-timeout", "25", "--max-time", "420",
                        "-o", str(partial), protocol["checkpoint_url"]], check=True)
        if not check_file(partial, expected):
            raise RuntimeError("VDA-S checkpoint failed verification against its pinned SHA-256")
        partial.replace(weight)
    return {"path": str(weight), "bytes": weight.stat().st_size, "sha256": expected}


def restore_range(path, receipt, expected, length):
    if path.is_file() and receipt.is_file():
        try:
            record = json.loads(receipt.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = {}
        if (all(record.get(k) == v for k, v in expected.items())
                and record.get("bytes") == path.stat().st_size <= length
                and record.get("sha256") == sha256(path)):
            return path.stat().st_size
    if path.is_file():
        path.unlink()
    if receipt.is_file():
        receipt.unlink()
    return 0


def get_range(name, url, expected_digest, start, end, total, chunk):
    count = end - start + 1
    receipt = chunk.with_suffix(".json")
    identity = {"url": url, "expected_archive_sha256": expected_digest, "start": start,
                "end": end, "archive_bytes": total}
    saved = restore_range(chunk, receipt, identity, count)
    for attempt in range(ATTEMPTS):
        if saved == count:
            return count
        position = start + saved
        try:
            request = urllib.request.Request(url, headers={
                "Range": f"bytes={position}-{end}", "Accept-Encoding": "identity",
            })
            with urllib.request.urlopen(request, timeout=40) as response:
                expected_range = f"bytes {position}-{end}/{total}"
                actual_range = re.sub(r"\s+", " ", response.headers.get("Content-Range", "").strip())
                if response.status != 206 or actual_range != expected_range:
                    raise RuntimeError(f"Expected HTTP 206 {expected_range}; got {response.status} {actual_range!r}")
                encoding = response.headers.get("Content-Encoding", "identity").lower()
                if encoding != "identity":
                    raise RuntimeError(f"Unexpected range content encoding {encoding!r}")
                length = response.headers.get("Content-Length")
                if length is not None and int(length) != count - saved:
                    raise RuntimeError(f"Content-Length {length} differs from requested {count - saved}")

                initial = saved
                with chunk.open("ab") as output:
                    while saved < count:
                        payload = response.read(min(2**20, count - saved))
                        if not payload:
                            raise OSError("Premature EOF in an HTTP range")
                        output.write(payload)
                        saved += len(payload)
                    if length is None:
                        try:
                            if response.read(1):
                                raise RuntimeError("HTTP range contains extra bytes")
                        except (OSError, http.client.HTTPException, RuntimeError):
                            output.truncate(initial)
                            saved = initial
                            raise
            break
        except (OSError, http.client.HTTPException, ValueError, RuntimeError) as exc:
            if chunk.is_file():
                saved = chunk.stat().st_size
                write_json(receipt, {**identity, "bytes": saved, "sha256": sha256(chunk)})
            if attempt + 1 == ATTEMPTS:
                raise RuntimeError(f"{name} range {start}-{end} stopped after {ATTEMPTS} attempts: {exc}") from exc
            print(f"Retry {name} range {start}-{end}; validated progress {saved}/{count} bytes", flush=True)
            time.sleep(2 ** attempt)
    if saved != count:
        raise RuntimeError(f"{name} range {start}-{end} ended with {saved}/{count} bytes")
    write_json(receipt, {**identity, "bytes": saved, "sha256": sha256(chunk)})
    return count


def plan_archive(data, sequence, allow_prefix):
    name = sequence["name"]
    total = BONN_BYTES[name]
    path = data / f"{name}.zip"
    expected = sequence["sha256"]
    if check_file(path, expected, total):
        return {"path": path, "sequence": sequence, "total": total, "ready": True}
    parts = data / ".parts" / name
    parts.mkdir(parents=True, exist_ok=True)
    prefix = data / f"{name}.zip.part"
    prefix_size = prefix.stat().st_size if allow_prefix and prefix.is_file() else 0
    if prefix_size > total:
        prefix_size = 0
    ranges = [(start, min(total, start + CHUNK_BYTES) - 1,
               parts / f"{start:010d}.part")
              for start in range(prefix_size, total, CHUNK_BYTES)]
    return {"path": path, "sequence": sequence, "total": total, "ready": False,
            "prefix": prefix, "prefix_size": prefix_size, "ranges": ranges}


def assemble(plan):
    final = plan["path"]
    total = plan["total"]
    incoming = final.with_suffix(".zip.assembled")
    with incoming.open("wb") as destination:
        if plan["prefix_size"]:
            prefix = plan["prefix"]
            if prefix.stat().st_size != plan["prefix_size"]:
                raise RuntimeError(f"Provisional prefix changed while downloading {final.name}")
            with prefix.open("rb") as source:
                shutil.copyfileobj(source, destination, length=2**20)
        for start, end, chunk in plan["ranges"]:
            if chunk.stat().st_size != end - start + 1:
                raise RuntimeError(f"Incorrect verified range byte count for {chunk.name}")
            with chunk.open("rb") as source:
                shutil.copyfileobj(source, destination, length=2**20)
    if not check_file(incoming, plan["sequence"]["sha256"], total):
        return False
    incoming.replace(final)
    return True


def run_ranges(plans, manifest, publish):
    def completed(plan):
        sequence = plan["sequence"]
        manifest["datasets"][sequence["name"]] = {"path": str(plan["path"]), "bytes": plan["total"],
                                                 "sha256": sequence["sha256"]}
        publish()
        print(f"Verified {plan['path'].name} ({plan['total']} bytes, SHA-256 {sequence['sha256']})", flush=True)

    pending_assembly = []
    remaining = {}
    # The shorter download can finish and be published while the larger ZIP is still arriving.
    ordered = sorted(plans, key=lambda item: item["total"])
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {}
        for plan in ordered:
            name = plan["sequence"]["name"]
            if plan["ready"]:
                completed(plan)
                continue
            pending_assembly.append(plan)
            remaining[name] = len(plan["ranges"])
            print(f"Start {name}: {plan['prefix_size']} provisional bytes, {remaining[name]} ranges", flush=True)
            for start, end, chunk in plan["ranges"]:
                seq = plan["sequence"]
                future = pool.submit(get_range, name, seq["url"], seq["sha256"], start, end, plan["total"], chunk)
                futures[future] = (name, start, end)
        by_name = {p["sequence"]["name"]: p for p in pending_assembly}
        retry = []
        for future in as_completed(futures):
            name, start, end = futures[future]
            count = future.result()
            print(f"HTTP range verified {name} {start}-{end} ({count} bytes)", flush=True)
            remaining[name] -= 1
            if remaining[name] == 0:
                plan = by_name.pop(name)
                if assemble(plan):
                    completed(plan)
                elif plan["prefix_size"]:
                    retry.append(plan["sequence"])
                else:
                    raise RuntimeError(f"{name}: assembled ZIP does not match pinned SHA-256")
        for name, plan in by_name.items():
            if assemble(plan):
                completed(plan)
            else:
                retry.append(plan["sequence"])
    if retry:
        print("A provisional prefix failed whole-archive validation; reacquire the aligned ranges", flush=True)
        run_ranges([plan_archive(plans[0]["path"].parent, seq, False) for seq in retry], manifest, publish)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    args = parser.parse_args()
    if sha256(args.protocol) != PROTOCOL_SHA256:
        raise RuntimeError("Protocol bytes differ from the previous common development protocol")
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    if set(seq["name"] for seq in protocol["sequences"]) != BONN_BYTES.keys():
        raise RuntimeError("Expected the two development sequences")
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    data = root / "data"
    data.mkdir(exist_ok=True)
    manifest = {"status": "preparing", "protocol_sha256": PROTOCOL_SHA256,
                "upstream": None, "checkpoint": None, "datasets": {}}

    def publish():
        write_json(root / "asset_manifest.json", manifest)

    with (root / ".acquire.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        publish()
        try:
            upstream = prepare_upstream(root, protocol)
            manifest["upstream"] = {"path": str(upstream), "revision": protocol["upstream_commit"]}
            manifest["checkpoint"] = prepare_weight(upstream, protocol)
            publish()
            missing = [module for module in ("einops", "easydict") if importlib.util.find_spec(module) is None]
            if missing:
                subprocess.run([sys.executable, "-m", "pip", "install", *missing], check=True, timeout=120)
            run_ranges([plan_archive(data, sequence, True) for sequence in protocol["sequences"]], manifest, publish)
            manifest["status"] = "ready"
            publish()
        except Exception as exc:
            manifest["status"] = "failed"
            manifest["error"] = f"{type(exc).__name__}: {exc}"
            publish()
            raise


if __name__ == "__main__":
    main()
