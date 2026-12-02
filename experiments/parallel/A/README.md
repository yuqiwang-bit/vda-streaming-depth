# A. Spatial coverage for reference selection

Both 20-frame Bonn windows ran on a Tesla T4 in `runtimes/vda-dec01-a`. The official and A branches were replayed separately with a shared pre-intervention inverse-depth scale and shift per clip. Their official baseline errors match the prior diagnostic exactly.

| Bonn sequence | Second references replaced | AbsRel ↓ | Depth-change MAE ↓ (m) | Mean latency (ms) | P50 (ms) | P95 (ms) | Peak PyTorch allocation (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| kidnapping_box | 8/20 | 0.06023616 → 0.06021471 (−0.036%) | 0.05603423 → 0.05607943 (+0.081%) | 86.13 → 84.96 | 87.59 → 83.56 | 92.61 → 88.46 | 963.90 → 1226.48 |
| person_tracking | 2/20 | 0.08694361 → 0.08701242 (+0.079%) | 0.05028172 → 0.05025245 (−0.058%) | 88.88 → 91.77 | 89.26 → 91.89 | 96.78 → 94.14 | 980.74 → 1238.44 |

Both quality metrics changed by less than 0.1% in each window. The 2% threshold was not met. When A replaces the second reference, the implementation retains the official concatenated cache tensor and allocates an alternative one. Peak allocation rose by about 26–27%. Latency measurements cover the two 20-frame windows.

For each candidate, compare current and historical DINO descriptors at matching locations on a 4×4 grid. A cell supports the candidate when similarity reaches 0.55 and exceeds the official second reference by 0.025. A candidate needs at least two supporting cells in each of three quadrants and a lower median similarity advantage of at least 0.005. Rank by supporting quadrants, supporting cells, and lower median advantage, then prefer the earlier frame. Decode once per frame.

CUDA checks passed for rejecting a strong match confined to one quadrant and selecting a candidate with broad coverage. The verification recomputes metrics and aggregate latency from raw depth. It checks window endpoints, the first and 29 recent references, second-reference eligibility, frame order, and the official prefix.

## Reproduce on Colab

Run from the `code` directory in a Colab GPU runtime. Set `colab_runtime_name` in the method configuration to the current runtime when repeating the experiment.

```bash
VDA_RUN=/content/vda-parallel-A-replay
python prepare_assets.py --root "$VDA_RUN" --protocol protocol.json
python -u run_parallel.py \
  --upstream "$VDA_RUN/upstream" --data-dir "$VDA_RUN/data" \
  --protocol protocol.json --method method.py --method-config method_config.json \
  --label A --output "$VDA_RUN/run-v1"
```

[Summary and frame records](results/) · [Verification](verification.json) · [Upstream VDA cache](https://github.com/DepthAnything/Video-Depth-Anything/blob/4f5ae23172ba60fd7bc11ef671cca678842c7072/video_depth_anything/video_depth_stream.py) · [Bonn RGB-D Dynamic Dataset](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/index.html)
