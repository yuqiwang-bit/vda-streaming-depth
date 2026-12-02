# Shared interface contract

**Draft 0.1 · December 3, 2026.** This is the working agreement for implementing the first shared engine. Callable Python signatures, tensor details and the output schema are pending their owners' verification and review. The existing official runner is available through [BASELINES.md](../context_files/BASELINES.md).

| Path | Owner | Boundary |
| --- | --- | --- |
| `adaptive_memory/` | A, with B owning hard-cut detection and cache reconstruction logic | A owns feature extraction, descriptors, reference policy, configuration, telemetry instrumentation and the sole controller that commits cache changes. B supplies decisions and reconstruction behavior through that controller. |
| `configs/` | A owns schema, B owns detector settings, C freezes experiment settings | Two independent selections: reference policy and cut policy. Unsupported modes must fail explicitly. |
| `scripts/` | A for inference, C for experiments | Separate entry points so C can run the same engine for every mode. |
| `evaluation/` | C | Data/GT, metrics, profiles and readers. Automatic inference takes no GT, future frames or annotated cut positions. |
| `tests/` | Each component owner, C for integration | Shared saved-baseline checks already run on CPU. A owns raw-output parity, B owns reset/fresh-shot cases, C owns reader and integrated mode checks. |

## Frame lifecycle

1. A accepts one RGB frame with a zero-based global index, encodes it once, and exposes any required descriptor plus a read-only view of pre-update memory. Fixed + disabled bypasses scoring.
2. B inspects recent **unique** same-shot history and returns a reset request or retain decision. In oracle mode the annotated index denotes the first processed frame of the new shot.
3. If B requests a reset, A's controller applies B's reconstruction before predicting this frame, cancels pending replacement, clears old-shot state and seeds fresh-shot memory. The global frame index continues. Otherwise A may replace the persistent **first** anchor with an eligible historical state. The second reference and recent scheduling follow the official policy.
4. The controller emits one raw inverse-depth map per input and records applied events with global frame and scene generation. C can evaluate depth and read event records independently of the policy implementation.

## Implementation handoff

- **A → B/C.** Trace real encoder and temporal-state shapes, dtype/device, slot order, aliases, eviction, global versus shot index, and the fresh-first-frame path at the pinned commit. Publish callable signatures, supported config values, event fields and numerical parity tolerance.
- **B → A/C.** Specify reset request/effective frame, history invalidation and event evidence. Check that a reset produces the same outputs as starting fresh on that shot and leaves no old-shot references.
- **C → A/B.** After the environment gate, define run/sequence IDs, masks, metric units, alignment, reader and schema checks. The target layout is `outputs/<run_id>/<sequence_id>/` with config and run metadata at the run root. PROJECT_CONTEXT.md §8 specifies the logical artifacts.

A versions this contract when an API becomes callable. Changes in ordering, identity, config or output schema require review by the affected members and an entry in [DECISIONS.md](DECISIONS.md).
