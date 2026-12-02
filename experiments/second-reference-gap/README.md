# 第二参考间隔的 Colab 复跑

[冻结实验目标](GOAL.md)与[配置](study_config.json)记录了开发窗口、评估判据和留出组。完整开发运行先复算 B 组归档的尺度诊断，再在同一 Colab GPU 上检查固定 41 与官方、固定 35 与归档 B 的等价性。通过核验后扫描 12 个固定间隔。

## 准备代码与附件

1. 在 GitHub 仓库用 **Code → Download ZIP** 下载主分支代码。从[私有 Release](https://github.com/yuqiwang-bit/vda-streaming-depth/releases/tag/reproduction-assets-2026-12-02)下载 `B-b_002-predictions.zip`。
2. 在 Colab 选择 GPU 运行时，把两个 ZIP 上传到 Colab 的 `/content/` 目录。预留空间用于两段 Bonn 数据、源码和模型权重。
3. 在 Colab 的 Bash 单元运行以下命令。把 `runtimes/ASSIGNED_ID` 替换为本次运行时标识。它会写入实验元数据。

~~~bash
%%bash
set -euo pipefail
cd /content
unzip -q vda-streaming-depth-main.zip
cd vda-streaming-depth-main/experiments/second-reference-gap

ASSETS=/content/vda-gap-assets
python -u assets/acquire_gap_assets.py --root "$ASSETS" --protocol common/protocol.json
mkdir -p "$ASSETS/prior"
cp /content/B-b_002-predictions.zip "$ASSETS/prior/"
sha256sum --check <<'SHA256'
ca5fcb193315a67470bec6307cc5760d42a334c2ccef6bc68d4c2b682ea5bb09  /content/vda-gap-assets/prior/B-b_002-predictions.zip
SHA256

bash run_development.sh runtimes/ASSIGNED_ID "$ASSETS" /content/vda-gap-dev-run
~~~

也可使用已认证的 GitHub 客户端克隆仓库。将工作目录设为仓库中的 `experiments/second-reference-gap`，然后从上方的 `ASSETS` 一行开始执行。每次运行使用新的输出目录。

## 查看结果

- [尺度诊断](scale/RESULTS.md)记录固定尺度与偏移校正后的实测结果。单独复跑见[尺度诊断入口](scale/README.md)。
- [固定间隔入口](fixed/README.md)说明等价检查、扫参、逐帧核验和计时输出。
- [策略锁定](strategy/freeze_development_strategy.py)读取通过核验的开发结果。若判据允许，再按[留出复核](heldout/HELDOUT.md)获取和校验留出素材。
- [紧凑缓存对照](compact/README.md)按冻结方案在质量路线未达到保留条件时运行。
