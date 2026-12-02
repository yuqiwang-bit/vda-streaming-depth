# Official VDA-S streaming baseline

Completed on a Colab Tesla T4 on November 28, 2026. Colab handled inference, data processing, and numerical evaluation.

The official `run_streaming.py` produced a 60-frame depth video for `davis_rollercoaster.mp4`. The quantitative baseline used frozen VDA-S relative-depth weights on `rgbd_bonn_kidnapping_box`. All 110 samples, timestamp-paired at zero-based indices 30–139, were predicted and evaluated.

| Metric | Observed value |
| --- | ---: |
| AbsRel ↓ | 0.061881 |
| δ₁ ↑ | 99.53% |
| RMSE ↓ | 0.1914 m |
| Adjacent-frame depth-change MAE ↓ | 0.0311 m |
| Per-frame inference P50 / P95 | 80.1 / 89.2 ms |
| Peak PyTorch allocation during inference | 971.9 MiB |

These measurements describe one short Bonn clip. AbsRel, δ₁, and RMSE use the pinned upstream evaluator with one inverse-depth scale and shift for the entire clip. Adjacent-frame depth-change MAE compares predicted and ground-truth pixelwise depth changes in meters. Pose-reprojected TAE measures a different quantity. Timing covers preprocessing, inference, and the CPU return within `infer_video_depth_one`. It excludes the first 10 frames, data decoding, export, and evaluation. Peak memory was read before evaluation.

## Reproduce on Colab

Use a Colab GPU runtime and its CUDA builds of PyTorch and torchvision. The tested versions are in [colab_environment.json](results/colab_environment.json). Place `run_bonn_baseline.py` in `VDA_ROOT`.

```bash
VDA_ROOT=/content/vda-baseline
mkdir -p "$VDA_ROOT/upstream/checkpoints" "$VDA_ROOT/data"
git init "$VDA_ROOT/upstream"
git -C "$VDA_ROOT/upstream" fetch --depth 1 https://github.com/DepthAnything/Video-Depth-Anything.git 4f5ae23172ba60fd7bc11ef671cca678842c7072
git -C "$VDA_ROOT/upstream" checkout --detach FETCH_HEAD
python -m pip install decord==0.6.0 easydict einops

curl -fL --retry 2 -o "$VDA_ROOT/upstream/checkpoints/video_depth_anything_vits.pth" https://huggingface.co/depth-anything/Video-Depth-Anything-Small/resolve/main/video_depth_anything_vits.pth
curl -fL --retry 2 -o "$VDA_ROOT/data/rgbd_bonn_kidnapping_box.zip" https://www.ipb.uni-bonn.de/html/projects/rgbd_dynamic2019/rgbd_bonn_kidnapping_box.zip

python "$VDA_ROOT/run_bonn_baseline.py" \
  --upstream "$VDA_ROOT/upstream" \
  --archive "$VDA_ROOT/data/rgbd_bonn_kidnapping_box.zip" \
  --output "$VDA_ROOT/runs/bonn-vda-s" \
  --start 30 --frames 110 --input-size 518
```

Use a fresh output directory. `raw_inverse_depth/` stores the original float32 predictions. `frames.json` records RGB and depth timestamps, pairing errors, metrics, and latency. `metrics.json` records weight and data hashes and aggregate metrics. The pairing tolerance was 20 ms and the largest observed gap was 16.67 ms.

To reproduce the official example with the same weights, run the following.

```bash
cd "$VDA_ROOT/upstream"
python run_streaming.py --encoder vits --input_video assets/example_videos/davis_rollercoaster.mp4 --output_dir "$VDA_ROOT/official-demo" --max_len 60 --input_size 518
```

[Aggregate metrics](results/bonn_metrics.json) · [Per-frame measurements](results/bonn_frames.json) · [Model setup](results/setup.json) · [Data provenance](results/bonn_data_source.json)

[Video Depth Anything source](https://github.com/DepthAnything/Video-Depth-Anything/tree/4f5ae23172ba60fd7bc11ef671cca678842c7072) · [Bonn RGB-D Dynamic Dataset](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/index.html)
