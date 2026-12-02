# Scale-and-shift diagnosis for Method B

Fit `official ≈ scale × B + shift` separately for each clip on intervention frames 1–5. Use all predicted pixels and require a positive slope. Apply the same parameters to the following 15 frames.

All branches reuse the original calibration from 30 pre-intervention official frames and ground truth. Compute AbsRel and depth-change MAE per frame and average equally over the 15 evaluation frames. For depth-change MAE, require valid ground truth in both frames. For the first evaluated transition, use frame five from the corresponding branch. Apply the same correction to that predecessor in the adjusted branch. Recompute the original 20-frame metrics with the common pre-intervention predecessor to verify the archive.

## Reproduce on Colab

Set `BASE` to this directory in Colab. Set `B_ZIP` to the verified prediction archive, `BONN_DIR` to the directory with the two Bonn ZIP files, and `RUNTIME_NAME` to the active Colab runtime.

~~~bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
python -u "$BASE/diagnose_scale.py" \
  --archive "$B_ZIP" \
  --b-results "$BASE/b-results" \
  --protocol "$BASE/protocol.json" \
  --data-dir "$BONN_DIR" \
  --config "$BASE/scale_config.json" \
  --runtime-name "$RUNTIME_NAME" \
  --output "$BASE/run" > "$BASE/run.log" 2>&1
~~~

The run writes `summary.json`, `verification.json`, a 30-row `per_frame.csv`, and two figures. The spatial residual is the B or adjusted B prediction minus the official inverse depth, in model output units. All four panels use a symmetric scale set by the 99th percentile of absolute residuals. The summary reports signed means and absolute errors on a 4×4 grid per clip. Positive `abs_gap_reduction_percent` indicates that the metric is closer to the official value. Use the original metric and signed difference to assess quality.

The official-to-official control should yield the identity and zero prediction difference on the final 15 frames and predecessor. The known-transform control first scales official predictions by 1.35 and adds 0.20. Recover the inverse transform on the first five frames and check the remaining predictions and both metrics. Residuals may include spatial differences and time-varying scale or shift.

[Diagnosis results](RESULTS.md)
