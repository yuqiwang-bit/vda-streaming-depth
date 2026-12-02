# 共享复跑资源

`acquire_gap_assets.py` 按[冻结协议](../common/protocol.json)获取并校验上游源码、VDA-S 权重和两个 Bonn 开发视频。下载会校验 HTTP 区间与散列，已有的有效区间可在重试时复用。

B 组的两份预测 NPZ 以单独 ZIP 提供。按[复跑入口](../README.md)下载、校验并将原样归档放在资源目录的 `prior/` 下。用于核验的归档指标、配置和散列已在仓库的 [archive_b_metadata](../fixed/archive_b_metadata/) 中。
