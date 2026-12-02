# VDA-S C 区域门控

门控使用归一化 DINO 4×4 网格，在相同空间位置计算当前帧和官方第二参考的余弦相似度。分数从 0.50 到 0.90 线性映射为 0.10 到 1.00，区间外截断。先在 4×4 网格上取每个权重的自然对数，再用双线性插值将对数偏置缩放到各时序层的真实空间尺寸。全一权重因此会生成零偏置。

在上游时序注意力的 softmax 前，只给时间 key 1 加 log(weight)。门控降低不可靠区域的第二参考相对贡献。模型仍走原版编码、解码和缓存提交路径。单帧作用域内向原版注意力后端传入偏置，作用域退出后恢复方法和 hook。

## Colab 复跑

将本目录中的复跑文件复制到 C 的独立 Colab GPU 工作目录。将 `VDA_C_RUNTIME` 设为分配返回的实际资源名 `runtimes/<id>`，在该目录执行。

```bash
set -o pipefail
python -u prepare_assets.py --root . --protocol protocol.json 2>&1 | tee prepare.log
python -u run_c_pipeline.py --output c-run --runtime-name "$VDA_C_RUNTIME" 2>&1 | tee c-run.log
```

`verify_c.py` 用解析概率核对第二 key 偏置和各空间位置的门控，并在真实 Bonn 帧上验证全一权重、非均匀门控及异常退出后的恢复。入口将分配的运行时名写入 `c-run/method_config.json`，并核对它已进入 `c-run/results/summary.json`。`prepare.log` 和 `c-run.log` 捕获资产准备与入口的标准输出及错误。`c-run/verification.log`、`c-run/benchmark.log` 记录子命令和完整输出，`c-run/audit_c.json` 记录原始预测与 Bonn 真值的逐帧复算核对。

[固定上游时序注意力](https://github.com/DepthAnything/Video-Depth-Anything/blob/4f5ae23172ba60fd7bc11ef671cca678842c7072/video_depth_anything/motion_module/motion_module.py#L220-L291)
