# Adaptive Memory for Training-Free Streaming Video Depth

We study how a frozen Video Depth Anything Small model should update its memory as a camera moves or a video cuts to a new shot. The official streaming baseline and earlier Bonn experiments are available today. The shared controller and four main comparison modes are planned work.

## Start here

Read [AGENTS.md](AGENTS.md) and [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md). The [project status](development/STATUS.md) gives the integration branch, milestone dependencies and current verification status. Develop from the revision containing this scaffold once it is shared.

| Member | First task |
| --- | --- |
| [A · shared engine and reference selection](development/member_A/HANDOFF.md) | Trace the pinned baseline, establish parity criteria and publish the callable policy interface. |
| [B · hard cuts and reconstruction](development/member_B/HANDOFF.md) | Agree on the reset boundary with A and design the known-cut versus fresh-shot check. |
| [C · evaluation and integration](development/member_C/HANDOFF.md) | Ask the human about the testing GPU and wait. Then verify the environment and define the split, metrics and output reader. |

Run the saved-baseline checks from the repository root with `python -m unittest discover -s tests -v`. For GPU reproduction, follow the [environment and commands](context_files/ENVIRONMENT.md). See [baseline definitions](context_files/BASELINES.md) for the distinction between the official control and the new E0 parity target.

The [interface contract](development/INTERFACE_CONTRACT.md) assigns code paths and describes the order of operations for A and B. The [decision record](development/DECISIONS.md) explains how this checkout differs from the original workshop layout.

## Previous experiments

The A/B/C labels under `experiments/parallel/` identify earlier second-reference methods. Keep those paths for reproduction. Current member folders and responsibilities are listed above.

The completed second-reference study verified 480 frame-level evaluations across 12 fixed intervals and two Bonn RGB-D development windows. The `kidnapping_box` window missed the quality threshold for every interval, so the adaptive quality study ended at the development stage.

At `k=35`, a compact cache reduced resident cache storage from **373,180,416 to 319,868,928 bytes (14.29%)**. All 40 evaluated predictions, reference IDs, and 320 written-layer fingerprints matched the full cache exactly. Steady-state latency moved in opposite directions across the two windows. [Results and evidence](experiments/second-reference-gap/RESULTS.md) · [Colab reproduction](experiments/second-reference-gap/README.md)

| Experiment | Documentation |
| --- | --- |
| Official streaming baseline | [Reproduction and metrics](experiments/baseline/README.md) |
| Single long-reference replacement | [Method](experiments/anchor-probe/README.md) · [Results](experiments/anchor-probe/RESULTS.md) |
| A/B/C method comparison | [Results and reproduction](experiments/parallel/RESULTS.md) |
| Fixed second-reference intervals and compact cache | [Frozen plan](experiments/second-reference-gap/GOAL.md) · [Completed results](experiments/second-reference-gap/RESULTS.md) |

## Contributing

Use English in project documentation, issues, and pull requests. Start member branches from the shared scaffold revision listed in the project status once available. Coordinate changes to shared interfaces with the affected owners. For experiment changes, include the configuration, run command, video windows, and metrics or verification artifacts. Explain any changes to the frozen protocol that affect comparisons with earlier runs.

The reproduction scripts verify the model checkpoint and Bonn data against their recorded hashes. Keep summary metrics and verification JSON in Git and use release assets for large prediction files. [Method B reproduction archive](https://github.com/yuqiwang-bit/vda-streaming-depth/releases/tag/reproduction-assets-2026-12-02)

[Video Depth Anything source](https://github.com/DepthAnything/Video-Depth-Anything/tree/4f5ae23172ba60fd7bc11ef671cca678842c7072) · [Bonn RGB-D Dynamic Dataset](https://www.ipb.uni-bonn.de/data/rgbd-dynamic-dataset/index.html) · [Bibliography](references/vda_streaming_memory.bib)
