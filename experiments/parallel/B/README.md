# B. Two decodes per frame

Read the predetermined second-reference proposal from the shared protocol on each frame. Encode the current image once, then decode once with the official second reference and once with the candidate.

Sample the unaligned relative inverse-depth maps every eight pixels and fit `candidate = a × official + b`. Accept the candidate when `1/1.05 ≤ a ≤ 1.05` and `|b| / median(|official|) ≤ 0.03`. Use the official branch when the official standard deviation relative to its median is below `0.001`, the official median is below `1e-6`, or the fit is non-finite.

Commit the cache from the selected decode. Log the proposal, selection, fit coefficients, and reason for each frame. The acceptance thresholds were fixed before observing the development results.

## Reproduce on Colab

Place these files in `/content/vda-parallel-b`. Set `--runtime-name` to the runtime name returned by Colab and choose a fresh output directory.

```bash
cd /content/vda-parallel-b
python -u launch_b.py --runtime-name runtimes/ASSIGNED_ID --output runs/b_001
```

Pass `--asset-root /content/vda-parallel-A` to reuse the previously verified model and data in a shared runtime. The assets are read in place and the execution records and results go to B's output directory.

The launcher records the runtime in `source/method_config.json` and snapshots the source and settings. `execution.json` and the stage logs record the CUDA checks, gate checks, asset verification, benchmark, and independent checks.

[Results](RESULTS.md) · [Summary metrics](results/summary.json) · [Independent verification](results/verification.json)
