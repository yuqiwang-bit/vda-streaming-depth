# VDA 流式视频深度实验

我们用冻结的 Video Depth Anything Small（VDA-S）研究流式深度估计中的第二长期参考帧。当前实验比较 `t−k`（`k=30…41`），保持每帧一次编码、一次解码，评估深度误差、相邻帧深度变化误差、延迟与显存。

## 从哪里开始

| 实验 | 入口 | 当前证据 |
| --- | --- | --- |
| 官方流式基线 | [Bonn 基线复跑](experiments/baseline/README.md) | [汇总指标](experiments/baseline/results/bonn_metrics.json) |
| 单一长期参考替换 | [参考帧诊断复跑](experiments/anchor-probe/README.md) | [两段诊断结果](experiments/anchor-probe/RESULTS.md) |
| A/B/C 三路对照 | [复跑说明与结果](experiments/parallel/RESULTS.md) | B 在人物跟踪窗口的 AbsRel 下降 2.45%，三条路线均未通过两段联合门槛 |
| 第二参考间隔 | [Colab 入口](experiments/second-reference-gap/README.md) · [冻结方案](experiments/second-reference-gap/GOAL.md) | [尺度诊断已完成](experiments/second-reference-gap/scale/RESULTS.md)。截至 2026-12-02 的本地记录，固定间隔等价核验与扫描仍待完成 |

## 协作

接受 GitHub 邀请后，可在 Issues 记录问题与结果，从 `main` 创建分支并提交 Pull Request。实验 PR 中附上改动的配置、运行命令、涉及的视频窗口及指标或核验产物。改动冻结协议时，请在 PR 中说明对既有结果可比性的影响。

[B 组预测复现附件](https://github.com/yuqiwang-bit/vda-streaming-depth/releases/tag/reproduction-assets-2026-12-02)供已获得仓库访问权的成员下载。复跑入口从原始来源获取并校验模型权重和 Bonn 数据。优先把新增汇总指标和核验 JSON 放入仓库，大体积预测使用 Release 附件。

原始模型、数据及文献见 [Video Depth Anything](https://github.com/DepthAnything/Video-Depth-Anything/tree/4f5ae23172ba60fd7bc11ef671cca678842c7072)、[Bonn RGB-D Dynamic Dataset](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/index.html)与[项目参考文献](references/vda_streaming_memory.bib)。
