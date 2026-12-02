# 固定间隔的留出验证

此入口在 Colab 运行。使用完整开发运行导出的 `run_config.json`、`gate.json`、`summary.json`、`decision.json` 与两段各自的 `verification.json`。开发集的 k=41 和 k=35 等价核对、两段 480 个固定策略帧次及已保存预测的指标复核都需要通过。若开发结论为停止扩大固定间隔实验，入口拒绝生成留出锁。

素材清单是两个预定 Bonn 视频名到归档 SHA-256 的 JSON 对象。文件名沿用视频名加 `.zip`。

```json
{
  "rgbd_bonn_balloon": "<64-character lowercase SHA-256>",
  "rgbd_bonn_placing_nonobstructing_box": "<64-character lowercase SHA-256>"
}
```

生成锁时读取开发结果和素材散列清单。随后运行再次核对锁和开发结果，才打开留出素材。锁和输出都使用新路径。

```bash
python -u run_fixed_holdout.py lock \
  --dev-dir /content/vda-fixed-dev/run \
  --asset-manifest /content/holdout_assets_sha256.json \
  --output /content/vda-holdout/lock.json

python -u run_fixed_holdout.py evaluate \
  --dev-dir /content/vda-fixed-dev/run \
  --lock /content/vda-holdout/lock.json \
  --runtime-name runtimes/ACTUAL_NAME \
  --asset-root /content/verified-vda-assets \
  --data-dir /content/verified-holdout-data \
  --output /content/vda-holdout/run
```

每段从采样帧 60 开始，评估 120 帧或至片末。官方前 30 帧拟合一次尺度与偏移，所有分支共用。相同 k 的固定对照合并，角色与实际回放对应关系写入结果。结果保存实际帧数、AbsRel、相邻深度变化 MAE、相对每条对照的变化、逐帧参考 ID、编解码次数、延迟与峰值显存。从保存的原始预测与 PNG 真值重算两项误差。

## 条件运动策略接口

只有开发路线为 `test_motion` 且运动策略分别通过两个开发窗，才允许冻结运动策略。此时在两条命令都加 `--motion-source /path/to/selector.py --motion-evidence /path/to/motion_dev.json`。源文件提供 `build_motion_selector(config)`，每段新建一个 `select_interval(sample_index, current_rgb)`。函数在前缀处理时可更新历史，前缀返回值被忽略。评测时返回实际 k，需在 30–41。

运动开发证据包含 `status`（`complete`）、`development_summary_sha256`、`motion_source_sha256`、`config` 与两个按原协议排序的 `videos`。每段包含 `sequence`、`frames`、`metrics.absrel` 和 `metrics.temporal_change_mae_m`。入口与通过核验的官方基线重算开发门槛，配置与源文件散列随锁记录。

离线对照将实际选出的 k 右循环移位 `floor(实际帧数 / 2)`，核对每种 k 的次数并独立回放。原排程与移位排程相同的视频标记为无法辨别选时贡献。

