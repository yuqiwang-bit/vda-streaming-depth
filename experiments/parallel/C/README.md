# C. Spatial attention gating in VDA-S

Compare normalized DINO descriptors at matching locations in 4×4 grids for the current frame and the official second reference. Map similarity values from 0.50 to 0.90 linearly to weights from 0.10 to 1.00 and clip outside that range. Take the logarithm on the 4×4 grid, then bilinearly resize the bias to the spatial dimensions of each temporal layer. All-one weights give zero bias.

Add `log(weight)` only to temporal key 1 before the attention softmax. The bias reduces the relative contribution of the second reference in regions with weak matches. The original encoding, decoding, and cache-commit path is preserved. The attention hook runs for one frame and restores the original methods and hooks when it exits.

## Reproduce on Colab

Copy these files into C's Colab GPU working directory. Set `VDA_C_RUNTIME` to the actual Colab resource name `runtimes/<id>`.

```bash
set -o pipefail
python -u prepare_assets.py --root . --protocol protocol.json 2>&1 | tee prepare.log
python -u run_c_pipeline.py --output c-run --runtime-name "$VDA_C_RUNTIME" 2>&1 | tee c-run.log
```

`verify_c.py` tests the bias against analytical probabilities and checks location-specific gating. On real Bonn frames it checks all-one weights, nonuniform weights, and hook restoration after an exception. The launcher records the runtime in the run configuration and checks it in the summary. The run logs capture asset preparation, the benchmark, and verification. `c-run/audit_c.json` records the frame-by-frame recalculation from saved predictions and Bonn ground truth.

[Benchmark results](RESULTS.md) · [Pinned upstream temporal attention](https://github.com/DepthAnything/Video-Depth-Anything/blob/4f5ae23172ba60fd7bc11ef671cca678842c7072/video_depth_anything/motion_module/motion_module.py#L220-L291)
