# 冻结 VDA-S 固定间隔评测

在 Colab CUDA 上运行。将源码包解到独立目录。共同资产目录包含已校验的 `upstream/`、VDA-S 权重和 `data/rgbd_bonn_kidnapping_box.zip`、`data/rgbd_bonn_person_tracking.zip`。用上一轮 B 结果目录里的两份 `*_raw.npz` 或原始预测归档作为比对输入。

```bash
python -u run_fixed_dev.py \
  --runtime-name runtimes/ACTUAL_NAME \
  --asset-root /content/verified-vda-assets \
  --archive-b-zip /content/B-b_002-predictions.zip \
  --output /content/vda-fixed-dev/run
```

用 `--archive-b-root /content/previous-B/results` 可直接读取已保存的 NPZ。B 的冻结配置、官方和 B 的逐帧参考记录、预测文件散列都随源码包提供。评测脚本检查归档、数据和冻结上游的散列。输出目录必须新建。

## 等价核对

两段分别在同一块 GPU 上回放官方两次、原 B 两次、固定 41 和固定 35 各一次。原 B 的提案读取保留在原 B 的回放路径。固定分支从实际缓存选取首帧、当前采样索引减 k、最近 29 帧，并用一次按层拼接和一次解码得到写回状态。分支各自完整重跑共同官方前缀，从而保留相同初始状态，也避免显存测量包含额外保存的 GPU 快照。固定路径沿用冻结版本的输入变换、插值和写回规则。[上游流式实现](https://github.com/DepthAnything/Video-Depth-Anything/blob/4f5ae23172ba60fd7bc11ef671cca678842c7072/video_depth_anything/video_depth_stream.py)

`gate.json` 给出同卡原始方法的两次逐帧最大差、固定和两次原始回放的差值、与旧归档的差值以及参考 ID 是否一致。同卡重复的最大差为零时，固定路径也必须逐帧完全一致。跨实例的归档比对以两次同卡原始回放各自与归档的差为逐帧上界。任何一项未过，评测停在等价核对。

## 结果文件

- `metrics.csv` 与 `summary.json` 保存每段官方、B 和 12 个固定间隔的两项误差与资源开销。
- `same_card_timing.json` 保存官方、B、固定 35 与开发集选出的固定策略的平均、P50、P95 延迟和 PyTorch 峰值分配。
- `decision.json` 保存各段达标 k、四级排序结果及下一路线。
- 两张 `*_by_interval.png` 显示误差相对官方的变化。
- 每段子目录保存官方标定的上一帧预测、长续跑的逐帧记录、原始逆深度和从保存预测与 PNG 真值重算的核验。时序误差含干预边界。

## 留出复用

新评测入口可调用 `fixed_stream.load_holdout_window(data_dir, name, expected_sha256, protocol)`，只接受两个冻结的留出名称。每 3 对帧取 1，采样帧 60 开始，评 120 帧或到片末。用 `replay_stream` 运行各分支，用 `fit_official_prefix` 拟合当前视频的官方共同标定，再把 `official.prefix[-1]` 与同一组系数传给 `evaluate`。直接分支可接收一个固定整数间隔，或接收只读取当前 RGB 和自身状态的 `select_interval(index, rgb)`。开发集入口只打开冻结协议的两段开发数据。

