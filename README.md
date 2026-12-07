# Streaming Video Depth Anything

This project studies training-free cache updates in a frozen Video Depth Anything Small (VDA-S) model. We measure depth accuracy, temporal depth-change error, latency, and GPU memory under shared evaluation protocols.

## Latest results through VDA-010

The three-frame probe and the first-frame ablation both kept A28 on all four independent hard-cut directions and tied it at **0.00 J**. The three-frame probe added **5.19 ms/frame** of mean work relative to A28. On four natural streams with forced decision boundaries, each delayed probe made one harmful switch. [VDA-010 results](experiments/vda-010/RESULTS.md)

| Goal | Verified finding |
| --- | --- |
| [VDA-001](experiments/vda-001/RESULTS.md) | The cut-triggered reset matched fresh-stream outputs in the first six frames of one unlabeled constructed cut. |
| [VDA-002](experiments/second-reference-gap/RESULTS.md) | The fixed-interval sweep of 480 frame evaluations found no interval passing both development windows. Fixed-35 compaction matched all 40 evaluated predictions and reduced resident cache bytes by 14.29%. |
| [VDA-003](experiments/vda-003/RESULTS.md) | Fixed-35 compaction matched all 206 held-out frames. Layerwise packing preserved the official path and lowered the steady peak by 21.52% and 21.08% in the two windows. |
| [VDA-004](experiments/vda-004/RESULTS.md) | Full reset worsened first-20-frame errors on both labeled constructed cuts. Combining reset with layerwise packing reduced its full-stream peak by 20.49% with exact parity. |
| [VDA-005](experiments/vda-005/RESULTS.md) | Per-frame scale-and-shift fitting reduced much of the reset gap. Single-reference retention missed the two-direction online quality gate. |
| [VDA-006](experiments/vda-006/RESULTS.md) | The development rule selected K=20 from a complete K=0–31 sweep. Its development gain failed to replicate on the independent pair. |
| [VDA-007](experiments/vda-007/RESULTS.md) | The development locks were H=28 for natural updates and K=7 at H=20 for post-reset retention. The latter increased both errors on the two independent cuts relative to same-budget natural updates. |
| [VDA-008](experiments/vda-008/RESULTS.md) | Compared 54 candidates with all four main measurements on development cuts. The locked A31, A08, and A18 points show the measured quality and cost tradeoffs on new footage. |
| [VDA-009](experiments/vda-009/RESULTS.md) | Changing the prefix changed the best action for three of four targets. The locked first-frame probe kept A28 on both held-out cuts. |
| [VDA-010](experiments/vda-010/RESULTS.md) | Observing three frames did not improve J over A28 or the first-frame ablation on four independent hard-cut directions. |

## Earlier Bonn benchmarks

[Official streaming baseline](experiments/baseline/README.md) · [Single long-reference replacement](experiments/anchor-probe/RESULTS.md) · [A/B/C method comparison](experiments/parallel/RESULTS.md) · [VDA-002 Colab reproduction](experiments/second-reference-gap/README.md)

## Contributing

Use English in project documentation, issues, and pull requests. Open an issue to discuss a result or proposed experiment. To submit changes, fork this repository, create a branch from `main`, and open a pull request. For experiment changes, include the configuration, run command, video windows, and metrics or verification artifacts. Explain any changes to the frozen protocol that affect comparisons with earlier runs.

The VDA-002 reproduction scripts verify the model checkpoint and Bonn data against their recorded hashes. Keep summary metrics and verification JSON in Git and use release assets for large prediction files. [Method B reproduction archive](https://github.com/yuqiwang-bit/vda-streaming-depth/releases/tag/reproduction-assets-2026-12-02)

[Video Depth Anything source](https://github.com/DepthAnything/Video-Depth-Anything/tree/4f5ae23172ba60fd7bc11ef671cca678842c7072) · [Bonn RGB-D Dynamic Dataset](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/index.html) · [Bibliography](references/vda_streaming_memory.bib)
