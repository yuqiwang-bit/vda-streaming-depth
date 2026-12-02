# Single long-reference replacement in VDA-S

This diagnostic measures how depth and temporal error change over the 20 frames after replacing a mismatched long-term reference. We used two labeled Bonn RGB-D development clips. Model inference, feature screening, evaluation, and plotting ran in Colab.

## Controls and event selection

- The official branch uses the upstream streaming code and relative-depth weights. The replacement branch starts from the same cache snapshot and promotes a recently evicted reference. Cache length, order, and the other reference IDs stay fixed.
- `protocol.json` locks the selection criteria before error is measured. Pool each frame's DINO features into a 4×4 grid and take the median of the per-cell cosine similarities. Scan the RGB features in temporal order for the first eligible event. Try sampling strides 3, 2, and 1 in that order.
- The median similarity to the three latest frames must be at least 0.72 and at least 0.10 above the long reference. The candidate must reach 0.55 and exceed the long reference by at least 0.07. Require eligible candidates on two consecutive frames.
- Reproduce the first official evaluation frame from the shared snapshot before intervening. Fit a common inverse-depth scale and shift on the 30 preceding frames. Report AbsRel and pixelwise adjacent-frame depth-change MAE for the next 20 frames, including the intervention boundary in the temporal metric.
- A larger four-group experiment requires at least a 2% decrease in one error metric and at most a 2% increase in the other on each clip. Report the observed changes regardless of the threshold. Recent references still match the current frame at both selected events.

## Reproduce on Colab

Place `run_anchor_probe.py`, `run_bonn_baseline.py`, and `protocol.json` together in Colab. Reuse the upstream source and weights prepared for the baseline, set `--upstream` to that checkout, and use a fresh output directory. The second sequence's provenance is documented in [sources.json](results/sources.json).

```bash
VDA_BASE=/content/vda-baseline-20261128
VDA_PROBE=/content/vda-anchor-probe-20261128
python -u "$VDA_PROBE/run_anchor_probe.py" \
  --upstream "$VDA_BASE/Video-Depth-Anything" \
  --protocol "$VDA_PROBE/protocol.json" \
  --output "$VDA_PROBE/results-replay" \
  "$VDA_BASE/data/rgbd_bonn_kidnapping_box.zip" \
  "$VDA_BASE/data/rgbd_bonn_person_tracking.zip"
```

[Results and interpretation](RESULTS.md) · [Verification](results/verification.json) · [VDA streaming cache source](https://github.com/DepthAnything/Video-Depth-Anything/blob/4f5ae23172ba60fd7bc11ef671cca678842c7072/video_depth_anything/video_depth_stream.py) · [Bonn RGB-D Dynamic Dataset](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/index.html)
