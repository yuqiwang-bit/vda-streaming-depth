# Compact cache at fixed k=35

This optional evaluation follows the development quality decision. It reads the verified development output and checks whether the route permits a compact-cache comparison. Supply `--motion-dev-evidence` for a path that required a motion experiment or `--heldout-run` when the selected method advanced to held-out evaluation. The completed study stopped at the development stage. [Decision and results](../RESULTS.md)

```bash
python -u run_compact_35.py \
  --dev-dir /content/vda-fixed-dev/run \
  --runtime-name runtimes/ACTUAL_NAME \
  --asset-root /content/verified-vda-assets \
  --output /content/vda-compact/run
```

A `--heldout-run` directory must include `lock.json`, `summary.json`, and the two completed video subdirectories. Motion evidence follows the [held-out runner's format](../heldout/HELDOUT.md).

Both branches use the same development frames, the same official prefix, and the same single-decode concatenation with `t−35`. The full cache retains 42 records. At intervention, the compact cache keeps the first frame plus the 35 most recent frames. After each commit it drops the oldest non-first frame.

Run two timing replays and two verification replays per window. Verification saves raw inverse depth and checks sample indices, paired inputs, read IDs, encode and decode counts, and the SHA-256, shape, and dtype of every newly written cache tensor. Storage is deduplicated by GPU device and storage address. Report steady-state and warmup-inclusive peak PyTorch allocation with synchronized end-to-end mean, P50, and P95 latency. The intervention clipping time is included and reported separately. Load the model and decode the source videos before timing.

`summary.json` gives the verification, resident cache bytes, and performance results for both windows. Each window has a separate timing record, a layer audit, and raw predictions for both cache capacities. [Published summary](../results/compact/summary.json)
