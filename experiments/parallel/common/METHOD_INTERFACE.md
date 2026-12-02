# VDA-S 二号参考共同评测

三路在独立 Colab GPU 运行时运行。每路在同一设备分别回放官方与本方法。

- `protocol.json` 固定两个 Bonn 窗口、源码与权重 SHA、精度以及评测口径。从配对索引 168 或 339 开始干预，评测随后 20 个采样帧，官方前 30 个采样帧提供共享尺度和偏移。
- 官方第一参考和最近 29 帧的参与方式固定，存储容量为 42。候选取 `eligible_ids` 中的较早帧。B 的 `b_proposals` 在开跑前已逐帧写入，取采样索引 t−35。
- 汇报 AbsRel、相邻深度变化 MAE、逐帧延迟与 PyTorch 峰值分配。延迟含特征、评分、选择、全部解码和 CPU 返回。开发门槛为两段分别至少一项误差下降 ≥2%，另一项上升 ≤2%。

## 方法接口

`method.py` 定义 `build_policy(config)`，返回每条视频新建一次的 policy。`uses_grid` 为布尔值。`step(ctx)` 返回 `(decoded, audit)`，`decoded` 是 `ctx.decode()` 的 `(depth, new_cache)`。`audit` 是 JSON 对象，至少包含 `selected_second_id`。只有返回的解码状态会进入下一帧。

`ctx` 有 `model`（上游流式模型）、`sequence`（Bonn 名）、`frame_index`（零起采样索引）、`input_shape`（B,T,C,H,W）、`grid`（uses_grid 时为归一化 CUDA float32 4×4×D）、`history_grids`（frame id → 网格）、`reference_ids`（首帧、官方二号、29 近帧）、`eligible_ids`（较早帧，含官方二号）、`proposed_second_id`（固定 B 提议）。`ctx.decode(second_id=None)` 复用已编码图像，显式 ID 只替换第二读取位。C 可以在 `ctx.decode()` 周围安装并移除注意力 hook，作用于官方第二参考 key。`config` 从 `--method-config` 指定的 JSON 加载。

复跑包包含方法源码、方法配置、公共协议、环境和执行日志。
