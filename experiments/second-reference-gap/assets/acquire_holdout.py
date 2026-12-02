"""Acquire the two frozen Bonn held-out archives after an approved development lock.

Run in Colab with the exact frozen study_config.json and the development lock
and checksum independently verified by the experiment coordinator. The local
verification occurs before any HTTP request. The output manifest gives the
measured checksums to fixed_stream.load_holdout_window.
"""

import argparse
import fcntl
import hashlib
import http.client
import json
import math
import re
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from acquire_gap_assets import ATTEMPTS, CHUNK_BYTES, WORKERS, check_file, get_range, sha256, write_json


STUDY_SHA = "fabdd62587d64ca3e6044258adb3f90f5ce275ac9f3d040dbd0be8b7946c5046"
DIGEST = re.compile(r"[0-9a-f]{64}")


def verified_configuration(study_path, lock_path, verified_lock_sha):
    if sha256(study_path) != STUDY_SHA:
        raise ValueError("Study configuration differs from the frozen held-out plan")
    if not DIGEST.fullmatch(verified_lock_sha) or sha256(lock_path) != verified_lock_sha:
        raise ValueError("Development lock differs from the SHA-256 verified by the coordinator")
    config = json.loads(study_path.read_text(encoding="utf-8"))
    holdout = config["held_out"]
    if holdout["locked_before_evaluation"] is not True or len(holdout["sequences"]) != 2:
        raise ValueError("Expected the previously frozen two-sequence held-out plan")
    return holdout["sequences"]


def probe_archive(url):
    for attempt in range(ATTEMPTS):
        try:
            request = urllib.request.Request(url, headers={"Range": "bytes=0-0", "Accept-Encoding": "identity"})
            with urllib.request.urlopen(request, timeout=40) as response:
                content_range = re.sub(r"\s+", " ", response.headers.get("Content-Range", "").strip())
                match = re.fullmatch(r"bytes 0-0/([1-9]\d*)", content_range)
                encoding = response.headers.get("Content-Encoding", "identity").lower()
                if response.status != 206 or match is None or encoding != "identity":
                    raise RuntimeError("The official server did not return an exact identity-encoded HTTP 206 probe")
                total = int(match.group(1))
                if total < 22 or response.headers.get("Content-Length") not in (None, "1"):
                    raise RuntimeError(f"Invalid held-out ZIP size or range body length: {total}")
                if len(response.read(1)) != 1 or response.read(1):
                    raise RuntimeError("The range probe did not contain exactly one byte")
                return {"range": content_range, "bytes": total, "etag": response.headers.get("ETag"),
                        "last_modified": response.headers.get("Last-Modified")}
        except (OSError, http.client.HTTPException, ValueError, RuntimeError):
            if attempt + 1 == ATTEMPTS:
                raise
            time.sleep(2**attempt)


def frame_manifest_rows(archive, named_members, name, stream):
    expected = f"{name}/{stream}.txt"
    if expected not in named_members:
        raise ValueError(f"Missing expected frame index {expected}")
    count = 0
    for line in archive.read(expected).decode("utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 2 or not math.isfinite(float(fields[0])):
            raise ValueError(f"Invalid timestamp/path record in {expected}")
        rel = PurePosixPath(fields[1])
        member = f"{name}/{rel.as_posix()}"
        if rel.is_absolute() or ".." in rel.parts or "\\" in fields[1] or member not in named_members:
            raise ValueError(f"Frame listed by {expected} is outside its sequence or absent from the archive")
        count += 1
    if count == 0:
        raise ValueError(f"Empty frame index {expected}")
    return count


def validate_zip(path, name):
    # CRC is checked for every member; no archive member is extracted.
    with ZipFile(path) as archive:
        members = {info.filename for info in archive.infolist() if not info.is_dir()}
        rgb = frame_manifest_rows(archive, members, name, "rgb")
        depth = frame_manifest_rows(archive, members, name, "depth")
        broken = archive.testzip()
        if broken is not None:
            raise ValueError(f"CRC failed inside {name}: {broken}")
    return {"rgb_list_rows": rgb, "depth_list_rows": depth, "crc": "verified_all_members"}


def prepare_plan(sequence, holdout, verified_lock_sha):
    name = sequence["name"]
    url = sequence["url"]
    origin = probe_archive(url)
    stable_origin = bool(origin["last_modified"] or
                         (origin["etag"] and not origin["etag"].startswith("W/")))
    identity = {"source_url": url, "verified_lock_sha": verified_lock_sha, **origin}
    if not stable_origin:
        # A server without an entity validator may change while its size stays fixed.
        # Bind retained ranges to this attempt only in that case.
        identity["download_attempt_ns"] = time.time_ns()
    identifier = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    parts = holdout / ".parts" / name / identifier
    parts.mkdir(parents=True, exist_ok=True)
    size = origin["bytes"]
    ranges = [(start, min(start + CHUNK_BYTES, size) - 1, parts / f"{start:010d}.part")
              for start in range(0, size, CHUNK_BYTES)]
    return {"sequence": sequence, "origin": origin, "ranges": ranges,
            "path": holdout / "data" / f"{name}.zip"}


def materialize(plan):
    final = plan["path"]
    sequence = plan["sequence"]
    origin = plan["origin"]
    fname = sequence["name"]
    observed = probe_archive(sequence["url"])
    if observed != origin:
        raise RuntimeError(f"The official entity for {fname} changed while acquiring its ranges")
    incoming = final.with_suffix(".zip.assembled")
    with incoming.open("wb") as assembled:
        for start, end, chunk in plan["ranges"]:
            if chunk.stat().st_size != end - start + 1:
                raise RuntimeError(f"Incomplete range artifact for {fname} bytes {start}-{end}")
            with chunk.open("rb") as stream:
                shutil.copyfileobj(stream, assembled, length=2**20)
    if incoming.stat().st_size != observed["bytes"]:
        raise RuntimeError(f"Assembled {fname} does not match the measured Content-Range size")
    print(f"Checking all ZIP CRCs for {fname}", flush=True)
    validation = validate_zip(incoming, fname)
    digest = sha256(incoming)
    incoming.replace(final)
    return {"path": str(final), "url": sequence["url"], "bytes": origin["bytes"], "sha256": digest,
            "origin": origin, **validation}


def read_previous(manifest_path, verified_lock_sha):
    if not manifest_path.is_file():
        return {}
    try:
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if old.get("study_config_sha256") != STUDY_SHA or old.get("development_lock_sha256") != verified_lock_sha:
        return {}
    return old.get("datasets", {})


def fetch_archives(sequences, holdout, verified_lock_sha, manifest, publish, previous):
    work = []
    for sequence in sequences:
        name = sequence["name"]
        saved = previous.get(name, {})
        path = holdout / "data" / f"{name}.zip"
        digest = saved.get("sha256", "")
        if (saved.get("path") == str(path) and saved.get("url") == sequence["url"]
                and saved.get("crc") == "verified_all_members" and DIGEST.fullmatch(digest)
                and check_file(path, digest, saved.get("bytes"))):
            manifest["datasets"][name] = saved
            publish()
            print(f"Reused verified held-out ZIP {name}", flush=True)
            continue
        work.append(prepare_plan(sequence, holdout, verified_lock_sha))

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {}
        left = {}
        plans = {}
        for plan in sorted(work, key=lambda item: item["origin"]["bytes"]):
            name = plan["sequence"]["name"]
            left[name] = len(plan["ranges"])
            plans[name] = plan
            print(f"{name}: probed {plan['origin']['range']}; scheduling {left[name]} ranges", flush=True)
            for start, end, chunk in plan["ranges"]:
                # The official SHA is measured from the final ZIP. The part directory is
                # keyed to the approved lock and the archive identity in the range probe.
                job = pool.submit(get_range, name, plan["sequence"]["url"], None, start, end,
                                  plan["origin"]["bytes"], chunk)
                futures[job] = (name, start, end)
        for done in as_completed(futures):
            name, start, end = futures[done]
            count = done.result()
            print(f"Verified HTTP range {name} {start}-{end} ({count} bytes)", flush=True)
            left[name] -= 1
            if left[name] == 0:
                print(f"Assembling and checking {name}", flush=True)
                record = materialize(plans[name])
                manifest["datasets"][name] = record
                publish()
                print(f"Verified {name}: {record['bytes']} bytes SHA-256 {record['sha256']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--study-config", required=True, type=Path)
    parser.add_argument("--development-lock", required=True, type=Path)
    parser.add_argument("--development-lock-sha256", required=True,
                        help="SHA-256 independently verified by the coordinator after development is locked")
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to(Path("/content")):
        parser.error("Use a task directory under /content in Colab")
    verified_lock_sha = args.development_lock_sha256.lower()
    sequences = verified_configuration(args.study_config, args.development_lock, verified_lock_sha)

    holdout = root / "holdout"
    data = holdout / "data"
    data.mkdir(parents=True, exist_ok=True)
    manifest_path = holdout / "holdout_asset_manifest.json"
    manifest = {"status": "preparing", "study_config_sha256": STUDY_SHA,
                "development_lock_sha256": verified_lock_sha, "data_dir": str(data), "datasets": {}}

    def publish():
        write_json(manifest_path, manifest)

    with (holdout / ".acquire.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        previous = read_previous(manifest_path, verified_lock_sha)
        publish()
        try:
            fetch_archives(sequences, holdout, verified_lock_sha, manifest, publish, previous)
            manifest["status"] = "ready"
            publish()
        except Exception as exc:
            manifest["status"] = "failed"
            manifest["error"] = f"{type(exc).__name__}: {exc}"
            publish()
            raise


if __name__ == "__main__":
    main()
