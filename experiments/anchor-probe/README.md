# VDA-S 单一长期参考替换诊断

本实验用两段有真实深度标注的 Bonn RGB-D 开发视频，测量替换明显失配的长期参考后，随后 20 帧的深度误差和时序误差怎样变化。全部模型推理、特征筛选、标注评测与绘图在 Colab 运行。

## 对照与筛选

- 官方组使用原样的 VDA-S 流式代码和相对深度权重。替换组从同一帧前的缓存状态开始，把刚淘汰的较早参考移入长期参考位。其余帧 ID、时序和缓存槽数保持一致。
- `protocol.json` 在计算误差前固定规则。当前帧和历史帧的 DINO 特征池化为 4×4 网格，取逐格余弦相似度的中位数。使用 RGB 特征按时间顺序寻找第一个满足条件的事件。若当前步长没有事件，按 3、2、1 的既定顺序扫描同一源视频。
- 当前帧与最近三帧的相似度中位数至少 0.72，且比长期参考高至少 0.10。待提升参考的相似度至少 0.55，且比长期参考高至少 0.07。连续两帧存在合格候选时，才选作诊断点。
- 每个事件先从快照回放官方组的首个评测帧，核对预测，再做替换。两组共用替换前 30 帧拟合的一组逆深度尺度和偏移，在随后 20 帧计算 AbsRel 和像素级相邻深度变化 MAE。变化误差包含替换边界本身，单位为米。
- 进入完整四组实验的工作判据为两段视频均至少一个误差降低 2%，且另一误差上升不超过 2%。这个阈值用于决定下一步工作，数值差异仍按原样报告。短期参考在筛选点仍与当前帧匹配，本实验测的是长期参考替换的作用。

## 在 Colab 复跑

将本目录的 `run_anchor_probe.py`、`run_bonn_baseline.py`、`protocol.json` 放到 Colab 同一目录，使用前一阶段已准备的 VDA 仓库及权重。第二段数据来源见 `results/sources.json`。复跑时将 `--output` 指向一个新目录。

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

汇总、逐帧曲线、筛选记录与源码和数据哈希保存在 `results`。原始逆深度用于复核窄窗口的成对差异。

[VDA 官方流式缓存](https://github.com/DepthAnything/Video-Depth-Anything/blob/4f5ae23172ba60fd7bc11ef671cca678842c7072/video_depth_anything/video_depth_stream.py) · [Bonn RGB-D 数据集](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/index.html)
