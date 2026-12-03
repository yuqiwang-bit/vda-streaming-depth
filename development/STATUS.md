# Project status

**December 4, 2026 · Member A.** The published scaffold is `932c9862ecc5a5129399b5b30ce3c48b25e81b10` on `vda-streaming-depth-ABCready`, following team base `2d1c33e`. The controller and parity runner described below are working-tree changes on `vda-streaming-depth-A`. [A's session and test evidence](member_A/sessions/2026-12-04_A_001.md)

| Area | Evidence available | Next acceptance check |
| --- | --- | --- |
| Official baseline | [Historical GPU run and setup](../context_files/ENVIRONMENT.md), 110 frame records and two archived official pre-intervention cache snapshots. | Capture fresh pretrained raw arrays, encoder/head layouts and ordered IDs on C's evaluation backend. |
| A · M1/M2 | [Contract 0.2](INTERFACE_CONTRACT.md) and fixed + disabled controller implemented locally. CPU checks reproduce both archived cache-ID snapshots and exercise descriptors and a same-frame reset. | B/C review the interface. C runs [E0 parity](../context_files/BASELINES.md). A investigates discrepancies before enabling adaptive anchors. |
| B · B1 | Callable `CutPolicy.decide` boundary and read-only same-shot descriptors are available on A's branch. | B verifies its own oracle requests against fresh-shot predictions and reviews the reset contract. |
| C · C0 | The human expects C to provide testing. The current evaluation environment, data manifest and protocol are unconfirmed in this checkout. | C confirms the environment with the human, runs E0, then records split and protocol. The parity diagnostic needs no labeled data. |
| Integrated experiments · M3–M5 | Proposed modes and controls in [BASELINES.md](../context_files/BASELINES.md). | Oracle reset pilot, four-mode integration and final GPU comparisons remain pending. |

The CPU suite covers saved evidence, metadata, actual tensor ordering with a small fixture head, descriptor scoring and injected resets. Pretrained GPU parity, B's own cut policies and the evaluation pipeline have separate acceptance checks. [Architecture decisions](DECISIONS.md) · [Member A handoff](member_A/HANDOFF.md)

## Setup verification

On December 3, 2026, `python -B -m unittest discover -s tests -v` passed both saved-baseline checks with Python 3.12.5. The asset preparer and official baseline runner each accepted `--help` from the team root. An exact-case path check resolved the local links across 11 onboarding documents and all eight indexed academic, paper and lecture PDFs. Git ignore checks covered the local data, upstream, reproduction and new output directories. Setup verification used local records and CLI help. GPU execution remains pending for the new team workflow.
