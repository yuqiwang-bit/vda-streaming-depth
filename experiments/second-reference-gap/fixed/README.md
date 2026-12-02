# Fixed-interval evaluation in frozen VDA-S

Run this from the `fixed` directory on a Colab CUDA runtime. The shared asset directory must contain a verified upstream checkout, the VDA-S checkpoint, and the `rgbd_bonn_kidnapping_box.zip` and `rgbd_bonn_person_tracking.zip` archives under `data/`. Use the original Method B prediction ZIP or its two `*_raw.npz` files.

```bash
python -u run_fixed_dev.py \
  --runtime-name runtimes/ACTUAL_NAME \
  --asset-root /content/verified-vda-assets \
  --archive-b-zip /content/B-b_002-predictions.zip \
  --output /content/vda-fixed-dev/run
```

Pass `--archive-b-root /content/previous-B/results` to use the extracted NPZ files. The repository includes B's frozen configuration, per-frame official and B reference records, and prediction hashes. The runner checks the archive, data, and pinned upstream source. Choose a fresh output directory.

## Equivalence gate

Replay the official branch twice, the original B branch twice, and fixed 41 and fixed 35 once each on the same GPU. The archived proposal table is used during B's replay. The fixed branch reads the first frame, sample index `t−k`, and the 29 most recent frames from its live cache. It concatenates entries by layer and decodes once to obtain the next state. Each branch replays the entire official prefix to start from the same state and to keep saved GPU snapshots outside the memory measurement. The input transforms, interpolation, and cache updates follow the pinned implementation. [Upstream streaming source](https://github.com/DepthAnything/Video-Depth-Anything/blob/4f5ae23172ba60fd7bc11ef671cca678842c7072/video_depth_anything/video_depth_stream.py)

`gate.json` records framewise differences between the repeated official or B runs, between each fixed branch and its corresponding native replays, and against the saved predictions. It also checks the reference IDs. If same-device repetition is exact, the fixed branch must match exactly. For cross-instance archive checks, bound the permitted framewise error by the larger difference between a native replay and the archive. Both comparisons must pass before the sweep starts.

## Outputs

- `metrics.csv` and `summary.json` contain both errors and resource measurements for the official branch, B, and all 12 fixed intervals.
- `same_card_timing.json` records mean, P50, and P95 latency and peak PyTorch allocation for the official branch, B, fixed 35, and the top-ranked fixed control.
- `decision.json` records which intervals passed each window, the ranking, and the development route.
- The two `*_by_interval.png` plots show relative changes against the official replay.
- Each video directory contains the shared pre-intervention prediction, frame records, raw inverse-depth predictions, and a verification report from predictions and ground-truth PNGs. The temporal metric includes the intervention boundary.

## Reuse for held-out evaluation

`fixed_stream.load_holdout_window(data_dir, name, expected_sha256, protocol)` reads the two predeclared holdout sequences. It uses every third paired frame and evaluates from sample 60 for up to 120 frames. Replay each branch with `replay_stream`, fit the shared calibration with `fit_official_prefix`, and pass `official.prefix[-1]` and the shared coefficients to `evaluate`. The direct path accepts either an integer interval or a causal `select_interval(index, rgb)` policy. The development entry point reads the two frozen development clips.

[Completed sweep and verification](../RESULTS.md)
