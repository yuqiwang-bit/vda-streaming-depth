# B 同帧双解码

逐帧从共同协议读取已固定的第二参考提议，复用当前帧的图像编码，把官方二号参考和候选分别解码一次。

在原始相对逆深度图上每隔 8 像素取样，拟合 `候选 = a × 官方 + b`。接受条件为 `1/1.05 ≤ a ≤ 1.05`，且 `|b| / median(|官方|) ≤ 0.03`。官方图的标准差相对中位数低于 0.001、官方中位数低于 1e-6 或拟合非有限时沿用官方分支。

拟合单位为上游模型未对齐的相对逆深度。候选通过时只提交候选解码的缓存，拒绝时只提交官方解码的缓存。逐帧记录候选、选择、拟合系数和原因。门槛在观察开发结果前固定。

## 复跑

将本目录放在 B 的独立 Colab GPU 运行时 `/content/vda-parallel-b`。把 `--runtime-name` 设为 Colab 分配请求实际返回的 `name`，输出目录采用新路径。

```bash
cd /content/vda-parallel-b
python -u launch_b.py --runtime-name runtimes/ASSIGNED_ID --output runs/b_001
```

如果沿用同一 Colab 运行时内另一目录的固定源码与素材，传入 `--asset-root /content/vda-parallel-A`。此时素材阶段只读该目录，执行记录与结果都写入 B 的输出目录。

每次启动会把运行时名称写进本次的 `source/method_config.json`，并保存冻结配置和源码快照。`execution.json` 与编号日志记录 CUDA 检查、判据验证、素材校验、共同评测及独立核对的状态。失败时可以直接找到对应日志。

`results/summary.json` 给出两段官方与 B 的 AbsRel、相邻深度变化 MAE、同步推理延迟与峰值显存。逐帧 JSON 保留双解码、判据值和选择。`results/verification.json` 记录提议表、参考帧与调用次数的核对，还记录用保存的逆深度 NPZ、共享标定和原始 Bonn PNG 真值重算的逐帧误差差异。
