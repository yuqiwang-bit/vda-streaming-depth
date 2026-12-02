# VDA B 的尺度与偏移诊断

每段用干预后的第 1–5 帧拟合一次 `official ≈ scale × B + shift`。拟合使用全部预测像素，斜率须为正。后 15 帧始终使用这组参数。

所有分支沿用归档 B 中由干预前 30 帧官方逆深度与真值拟合的共同标定。每帧计算 AbsRel 和深度变化 MAE，再对 15 帧等权平均。时序误差用相邻两帧真值都有效的像素。第一个评测帧的前驱是同一分支的第 5 帧，校正分支的前驱也用同一组参数。整段 20 帧的原始分支复算沿用共同干预前驱，用于核对归档指标。

## Colab 复跑

在 Colab 解包源码到独立目录并令 `BASE` 指向该目录。令 `B_ZIP`、`BONN_DIR` 指向已校验的归档和两段 Bonn ZIP 所在目录。令 `RUNTIME_NAME` 指向当前 Colab 运行时资源名。

~~~bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
python -u "$BASE/diagnose_scale.py" \
  --archive "$B_ZIP" \
  --b-results "$BASE/b-results" \
  --protocol "$BASE/protocol.json" \
  --data-dir "$BONN_DIR" \
  --config "$BASE/scale_config.json" \
  --runtime-name "$RUNTIME_NAME" \
  --output "$BASE/run" > "$BASE/run.log" 2>&1
~~~

`run` 输出 `summary.json`、`verification.json`、30 行 `per_frame.csv` 和两张图。空间残差为 B 或校正 B 减官方逆深度，单位沿用模型输出。四幅残差图共享对称色标，范围取图中绝对残差的 P99。汇总额外包含每视频 4 × 4 网格的有符号均值和绝对误差。给出的 `abs_gap_reduction_percent` 按两种 B 结果到官方指标的绝对差距计算。正值表示差距缩小，误差质量可由原始指标和有符号差距判断。

官方对自身应恢复恒等映射，后 15 帧与前驱的最大预测差为零。已知仿射检验对官方预测先乘 1.35 再加 0.20，用前 5 帧恢复逆变换，校验剩余帧的预测和两项指标。校正后的残差可以同时包含像素位置差异和随时间改变的尺度或偏移。
