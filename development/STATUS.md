# Project status

**December 3, 2026 · repository setup.** Local integration branch `vda-streaming-depth-ABCready`. The inspected team base was `2d1c33e02d4e69c25b6cd4c7d5ce1e6483dbc5dc`. At setup this branch and local `origin/main` pointed to that base. The onboarding files were added in the working tree. Record the shared scaffold SHA here when it is published.

| Area | Evidence available | Next acceptance check |
| --- | --- | --- |
| Official baseline | [Pinned setup and historical GPU run](../context_files/ENVIRONMENT.md), 110 per-frame records and aggregate metrics. | A traces startup, cache IDs and eviction on the pinned revision and captures a fresh reference for parity. |
| A · M1/M2 | Shared folders and a [draft integration contract](INTERFACE_CONTRACT.md). Historical probe demonstrates a single first-anchor intervention. | A documents actual tensor shapes and callable interfaces with B/C review, then demonstrates fixed + disabled parity on raw predictions and cache IDs. |
| B · B1 | Reset responsibilities and the zero-based cut convention are defined. | Design the oracle/fresh-shot check with A. Integrate after the controller exposes its reset operation. |
| C · C0 | Historical Colab T4 record. Human C's testing environment is pending. | Ask and wait first. Then verify that environment and write `context_files/DATASET_MANIFEST.md`, a machine-readable manifest and `development/EXPERIMENT_PROTOCOL.md`. |
| Integrated experiments · M3–M5 | Proposed modes and controls in [BASELINES.md](../context_files/BASELINES.md). | Oracle reset pilot, four-mode integration and final GPU comparisons remain pending. |

The baseline JSON tests check saved evidence on CPU. A fresh official run, refactored parity, hard-cut behavior and final evaluator validation are separate checks. See [architecture decisions](DECISIONS.md) for upstream, path and output conventions. See PROJECT_CONTEXT.md §§9–10 for milestones and session templates.

## Setup verification

On December 3, 2026, `python -B -m unittest discover -s tests -v` passed both saved-baseline checks with Python 3.12.5. The asset preparer and official baseline runner each accepted `--help` from the team root. An exact-case path check resolved the local links across 11 onboarding documents and all eight indexed academic, paper and lecture PDFs. Git ignore checks covered the local data, upstream, reproduction and new output directories. Setup verification used local records and CLI help. GPU execution remains pending for the new team workflow.
