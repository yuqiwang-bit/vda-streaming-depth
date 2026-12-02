# Streaming Video Depth Anything

This project studies training-free cache updates in a frozen Video Depth Anything Small (VDA-S) model. We compare depth accuracy, temporal depth-change error, latency, and GPU memory under a shared evaluation protocol.

## Latest results

The completed second-reference study verified 480 frame-level evaluations across 12 fixed intervals and two Bonn RGB-D development windows. The `kidnapping_box` window missed the quality threshold for every interval, so the adaptive quality study ended at the development stage.

At `k=35`, a compact cache reduced resident cache storage from **373,180,416 to 319,868,928 bytes (14.29%)**. All 40 evaluated predictions, reference IDs, and 320 written-layer fingerprints matched the full cache exactly. Steady-state latency moved in opposite directions across the two windows. [Results and evidence](experiments/second-reference-gap/RESULTS.md) · [Colab reproduction](experiments/second-reference-gap/README.md)

| Experiment | Documentation |
| --- | --- |
| Official streaming baseline | [Reproduction and metrics](experiments/baseline/README.md) |
| Single long-reference replacement | [Method](experiments/anchor-probe/README.md) · [Results](experiments/anchor-probe/RESULTS.md) |
| A/B/C method comparison | [Results and reproduction](experiments/parallel/RESULTS.md) |
| Fixed second-reference intervals and compact cache | [Frozen plan](experiments/second-reference-gap/GOAL.md) · [Completed results](experiments/second-reference-gap/RESULTS.md) |

## Contributing

Use English in project documentation, issues, and pull requests. Open an issue to discuss a result or proposed experiment. To submit changes, fork this repository, create a branch from `main`, and open a pull request. For experiment changes, include the configuration, run command, video windows, and metrics or verification artifacts. Explain any changes to the frozen protocol that affect comparisons with earlier runs.

The reproduction scripts verify the model checkpoint and Bonn data against their recorded hashes. Keep summary metrics and verification JSON in Git and use release assets for large prediction files. [Method B reproduction archive](https://github.com/yuqiwang-bit/vda-streaming-depth/releases/tag/reproduction-assets-2026-12-02)

[Video Depth Anything source](https://github.com/DepthAnything/Video-Depth-Anything/tree/4f5ae23172ba60fd7bc11ef671cca678842c7072) · [Bonn RGB-D Dynamic Dataset](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/index.html) · [Bibliography](references/vda_streaming_memory.bib)
