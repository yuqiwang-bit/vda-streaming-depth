# Held-out evaluation of the second-reference interval

Run this on Colab using the completed development run's `run_config.json`, `gate.json`, `summary.json`, `decision.json`, and each window's `verification.json`. The lock checks the `k=41` and `k=35` equivalence tests, all 480 fixed-interval frame evaluations, and the recalculation from saved predictions. A development decision to stop interval expansion prevents creation of a holdout lock. The completed study took that route. [Development decision](../results/fixed/decision.json)

The asset manifest maps the two predefined Bonn names to archive SHA-256 hashes. Use the sequence name followed by `.zip` for each filename.

```json
{
  "rgbd_bonn_balloon": "<64-character lowercase SHA-256>",
  "rgbd_bonn_placing_nonobstructing_box": "<64-character lowercase SHA-256>"
}
```

Generate a lock from the development results and the asset manifest. The evaluator checks both again before reading the held-out video data. Choose new paths for the lock and the evaluation output.

```bash
python -u run_fixed_holdout.py lock \
  --dev-dir /content/vda-fixed-dev/run \
  --asset-manifest /content/holdout_assets_sha256.json \
  --output /content/vda-holdout/lock.json

python -u run_fixed_holdout.py evaluate \
  --dev-dir /content/vda-fixed-dev/run \
  --lock /content/vda-holdout/lock.json \
  --runtime-name runtimes/ACTUAL_NAME \
  --asset-root /content/verified-vda-assets \
  --data-dir /content/verified-holdout-data \
  --output /content/vda-holdout/run
```

Start at sampled frame 60 and evaluate 120 frames or to the end of the clip. Fit a scale and shift to the first 30 official frames for use by every branch. Merge fixed controls that have the same `k` and record the mapping from experimental roles to actual replays. Save frame counts, AbsRel, adjacent-frame depth-change MAE, changes against each control, per-frame reference IDs and call counts, latency, and peak allocation. Recompute both errors from the saved predictions and the ground-truth PNGs.

## Motion policy interface

Freeze a motion policy only when the development route is `test_motion` and the policy passes in both development windows. In that case, add `--motion-source /path/to/selector.py --motion-evidence /path/to/motion_dev.json` to both commands. The source provides `build_motion_selector(config)`, creating a fresh `select_interval(sample_index, current_rgb)` per sequence. The selector can update its history on prefix frames and its return values there are ignored. Evaluated frames must return an interval from 30 through 41.

The evidence contains `status` set to `complete`, `development_summary_sha256`, `motion_source_sha256`, `config`, and two `videos` in protocol order. Each video contains `sequence`, `frames`, `metrics.absrel`, and `metrics.temporal_change_mae_m`. The runner rechecks the gate using the verified official baseline and records the configuration and source hash in the lock.

The offline control right-rotates the selected interval schedule by `floor(actual frame count / 2)`. Check that it preserves the usage count for every interval and replay it independently. When the schedules match, record that the window cannot isolate the effect of timing.
