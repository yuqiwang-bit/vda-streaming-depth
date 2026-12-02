# A 的空间覆盖选择

在独立 Colab 运行时 `runtimes/vda-dec01-a` 的 Tesla T4 上，两段各完成 20 帧。官方与 A 分开回放，共享各视频干预前的逆深度尺度和偏移。两段的官方误差和既有诊断完全一致。

| Bonn 序列 | 更换第二参考 | AbsRel ↓ | 深度变化 MAE（m）↓ | 平均延迟（ms） | P50（ms） | P95（ms） | 峰值 PyTorch 分配（MiB） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| kidnapping_box | 8/20 | 0.06023616 → 0.06021471（−0.036%） | 0.05603423 → 0.05607943（+0.081%） | 86.13 → 84.96 | 87.59 → 83.56 | 92.61 → 88.46 | 963.90 → 1226.48 |
| person_tracking | 2/20 | 0.08694361 → 0.08701242（+0.079%） | 0.05028172 → 0.05025245（−0.058%） | 88.88 → 91.77 | 89.26 → 91.89 | 96.78 → 94.14 | 980.74 → 1238.44 |

两段质量变化均小于 0.1%，未达到固定的 2% 门槛。替换第二参考时，当前实现同时保留官方拼接张量并分配替代拼接张量，实测峰值分配增加约 26–27%。时延描述这两组各 20 帧的观测。

每个候选的当前与历史 DINO 描述子按对应位置计算 4×4 网格余弦相似度。一个单元同时达到 0.55 相似度，并比官方第二参考高 0.025，才算支持。达到至少三个象限，每个象限至少两个支持单元，且整图优势的下中位数至少 0.005，才会考虑更换。按支持象限数、支持单元数、优势下中位数依次排序，最后同分取较早帧。每帧只解码一次。

单象限强匹配回退、广覆盖候选被选中两项 CUDA 检查通过。`verification.json` 从原始深度重算指标与聚合延迟，确认两段首尾样本、首次参考与 29 个近期引用、第二参考资格、帧序和官方前缀。

在 Colab GPU 中进入解包后的 `code` 目录，再执行以下命令。方法配置中的 `colab_runtime_name` 记录本次实测运行时。换一个独立运行时复跑时可同步更新此元数据字段。

```bash
VDA_RUN=/content/vda-parallel-A-replay
python prepare_assets.py --root "$VDA_RUN" --protocol protocol.json
python -u run_parallel.py \
  --upstream "$VDA_RUN/upstream" --data-dir "$VDA_RUN/data" \
  --protocol protocol.json --method method.py --method-config method_config.json \
  --label A --output "$VDA_RUN/run-v1"
```

本次评测的[汇总与逐帧记录](results/)及[核验](verification.json)可直接查看。

来源见 [VDA 官方缓存实现](https://github.com/DepthAnything/Video-Depth-Anything/blob/4f5ae23172ba60fd7bc11ef671cca678842c7072/video_depth_anything/video_depth_stream.py) 和 [Bonn RGB-D 数据集](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/index.html)。
