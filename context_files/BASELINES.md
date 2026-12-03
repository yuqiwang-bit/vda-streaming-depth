# Baselines and experiment modes

The runnable quantitative reference is [run_bonn_baseline.py](../experiments/baseline/run_bonn_baseline.py). Use the [root-level reproduction commands](ENVIRONMENT.md) for frozen relative VDA-S at input size 518. The saved 110-frame Bonn run covers paired indices 30–139. It reports AbsRel 0.061881, δ1 0.995267 and adjacent-frame depth-change MAE 0.031094 m. [Saved aggregate](../experiments/baseline/results/bonn_metrics.json) · [Frame records](../experiments/baseline/results/bonn_frames.json)

| Team mode | Reference policy | Cut policy | Implementation and verification |
| --- | --- | --- | --- |
| E0 | Fixed | Disabled | Official reference and shared replay available on A's branch. CPU cache tests pass. Pretrained GPU parity is pending. |
| E1 | Local | Disabled | Planned. The [first-anchor probe](../experiments/anchor-probe/README.md) is a single-event prototype. |
| E2 | Fixed per shot | Automatic | Planned. |
| E3 | Local | Automatic | Planned combined mode. Reset has priority over replacement. |
| E4 | Periodic | Disabled | Planned timing control. |
| E5 | Global | Disabled | Planned descriptor control. |
| E6 | Fixed per shot | Oracle | Controller accepts same-frame reset requests. B's oracle policy and pretrained fresh-shot diagnostic are pending. |

A records real invocations here as modes become available. E0 parity compares raw arrays, frame count/order and cache IDs from untouched upstream and the shared engine on identical inputs through warm-up and eviction. Record precision, device, tolerance, maximum/mean difference and both revisions. C repeats the check on the evaluation GPU before comparing methods.

## E0 parity replay

Run from the team root after preparing the pinned checkout and weights. The default input is a deterministic synthetic RGB pan. It needs no dataset. For a replay on real footage, supply `--video` with a clip of at least 48 frames. Each invocation needs a fresh output directory. [Setup](ENVIRONMENT.md)

```bash
python -m scripts.check_streaming_parity --upstream upstream --output outputs/e0-parity-001
python -m scripts.check_streaming_parity --upstream upstream --video upstream/assets/example_videos/davis_rollercoaster.mp4 --output outputs/e0-parity-video-001
```

The diagnostic uses frozen relative VDA-S, nominal input size 518, CUDA autocast and 48 frames by default. It runs the untouched and controller streams successively with fresh models. On the untouched replay, a read-only head hook compares every supplied history tensor against the concatenation of the expected slots. It records the patch grid, token and CLS shapes, prior-state shapes, positional-encoder paths, tensor dtypes and device. The comparison also requires identical RGB hashes, frame count/order, ordered read and resident IDs, finite float32 maps at source resolution, and maximum absolute difference ≤ `1e-6` at zero relative tolerance. This tolerance comes from the archived same-state FP16 replay. A/C investigate a failure before changing it.

The run root contains `config.yaml` and `run_metadata.json`. A passing run records frame and pixel counts and maximum and pixel-weighted mean absolute error. Under the sequence folder, `official/` and `engine/` contain raw NPY files and ordered JSONL traces. The official folder also holds `head_input_0.json`, `head_input_1.json` and `state_layout.json`. A failed run exits nonzero and retains the error and available artifacts. This diagnostic includes tensor auditing and disk writes. C measures scientific accuracy and timing in separate runs.

On December 4 A's CPU fixture replay compared 48 frames with zero maximum and mean absolute difference. Separate 120-frame tests matched the pre-frame IDs of the historical GPU snapshots at 56 and 113. The local CUDA preflight found a CPU-only PyTorch build. The CPU pretrained preflight found no prepared official checkout. C's pretrained parity result is still open. [Session log](../development/member_A/sessions/2026-12-04_A_001.md)

The original baseline fits one inverse-depth scale and shift across its whole clip. The [earlier parallel study](../experiments/parallel/RESULTS.md) fits on 30 pre-intervention official frames and shares that fit across branches. Keep these results labeled by protocol. Adjacent-frame depth-change MAE uses pixelwise changes in meters. Pose-reprojected TAE requires a separate validated implementation and camera geometry. Optional E7 and other extensions are described in PROJECT_CONTEXT.md §6.
