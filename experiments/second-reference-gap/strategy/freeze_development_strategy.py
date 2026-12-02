"""Freeze the qualified development strategy before acquiring held-out frames."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys


STUDY_SHA256 = "fabdd62587d64ca3e6044258adb3f90f5ce275ac9f3d040dbd0be8b7946c5046"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runner-dir", type=Path, required=True)
    parser.add_argument("--dev-dir", type=Path, required=True)
    parser.add_argument("--study-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--motion-evidence", type=Path)
    parser.add_argument("--motion-source", type=Path)
    args = parser.parse_args()

    runner = args.runner_dir.resolve()
    sys.path.insert(0, str(runner))
    from run_fixed_holdout import ROUTE_FIXED, ROUTE_MOTION, qualify_motion, validate_dev
    from run_fixed_dev import PROTOCOL_DIGEST, verified_json

    study = verified_json(args.study_config, STUDY_SHA256)
    protocol = verified_json(runner / "protocol.json", PROTOCOL_DIGEST)
    development = validate_dev(args.dev_dir, protocol)
    decision = development["decision"]
    route = decision["route"]
    motion = None
    if route == ROUTE_MOTION:
        motion = qualify_motion(args.motion_evidence, args.motion_source, development, protocol)
    elif route != ROUTE_FIXED:
        raise ValueError(f"The development decision is {route}; no held-out candidate qualified")

    lock = {
        "kind": "vda_second_reference_strategy",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "study_config_sha256": STUDY_SHA256,
        "development_records_sha256": development["records"],
        "development_route": route,
        "fixed_control_gap": decision["selected_fixed_k"],
        "motion": motion,
        "held_out_windows": study["held_out"],
        "provenance": development["provenance"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(lock, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"DEV_STRATEGY_LOCK {args.output}", flush=True)


if __name__ == "__main__":
    main()
