# VDA-S 官方流式基线

2026-11-28 在 Colab Tesla T4 上完成。此项目的模型推理、数据处理和数值评测使用 Colab。

官方 `run_streaming.py` 对 `davis_rollercoaster.mp4` 生成了 60 帧深度视频。量化基线使用冻结的 VDA-S 相对深度权重，在 Bonn RGB-D 的 `rgbd_bonn_kidnapping_box` 中取第 30–139 个按时间戳配对的样本（从 0 开始）。110 帧全部完成预测与评测。

| 指标 | 本次结果 |
| --- | ---: |
| AbsRel ↓ | 0.061881 |
| δ₁ ↑ | 99.53% |
| RMSE ↓ | 0.1914 m |
| 相邻帧深度变化 MAE ↓ | 0.0311 m |
| 每帧推理 P50 / P95 | 80.1 / 89.2 ms |
| 推理阶段 PyTorch 峰值显存分配 | 971.9 MiB |

这次是单个 Bonn 短片的流式工程基线。AbsRel、δ₁、RMSE 直接调用固定版本上游评测函数，使用整段共享的逆深度尺度与偏移。相邻帧变化 MAE 比较预测和真实深度的像素变化，单位为米，和依赖位姿重投影的 TAE 是两个指标。时间统计排除前 10 帧和数据解码、导出、评测，涵盖 `infer_video_depth_one` 内的预处理、前向以及 CPU 返回。显存统计在评测前读取。

## 复跑

在 Colab GPU 运行时执行。沿用 Colab 自带的 CUDA 版 Torch 与 torchvision；本次通过的版本见 `results/colab_environment.json`。把 `run_bonn_baseline.py` 放在下方的 `VDA_ROOT` 后即可运行。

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

运行输出目录应为新目录。`raw_inverse_depth/` 保存原始 float32 预测，`frames.json` 记录 RGB 与深度的时间戳、匹配误差、逐帧指标和延迟，`metrics.json` 包含权重与数据哈希及汇总指标。本次匹配容差为 20 ms，观测最大帧对时间差为 16.67 ms。

用同一权重复跑原版视频示例的命令如下。

```bash
cd "$VDA_ROOT/upstream"
python run_streaming.py --encoder vits --input_video assets/example_videos/davis_rollercoaster.mp4 --output_dir "$VDA_ROOT/official-demo" --max_len 60 --input_size 518
```

## 已保存的材料

- `results/bonn_metrics.json` 与 `results/bonn_frames.json`：汇总和逐帧记录。
- `results/setup.json`、`results/bonn_data_source.json`、`results/colab_environment.json` 记录源码、权重、数据与运行环境。

来源为 [Video Depth Anything 官方仓库](https://github.com/DepthAnything/Video-Depth-Anything/tree/4f5ae23172ba60fd7bc11ef671cca678842c7072) 和 [Bonn RGB-D 数据集](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/index.html)。
