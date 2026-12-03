# Shared interface contract

**Version 0.2 · December 4, 2026.** Member A's branch implements the fixed-reference controller, descriptor functions, and same-frame reset request below. CPU fixture checks pass. B/C review and evaluation-GPU parity remain open. Version 0.1 was a design draft. [Decisions D05–D06](DECISIONS.md) · [Baseline comparison command](../context_files/BASELINES.md)

| Path | Owner | Boundary |
| --- | --- | --- |
| `adaptive_memory/` | A, with B owning hard-cut detection and cache reconstruction logic | A owns feature extraction, descriptors, reference policy, configuration, telemetry instrumentation and the sole controller that commits cache changes. B supplies decisions and reconstruction behavior through that controller. |
| `configs/` | A owns schema, B owns detector settings, C freezes experiment settings | Two independent selections: reference policy and cut policy. Unsupported modes must fail explicitly. |
| `scripts/` | A for inference, C for experiments | Separate entry points so C can run the same engine for every mode. |
| `evaluation/` | C | Data/GT, metrics, profiles and readers. Automatic inference takes no GT, future frames or annotated cut positions. |
| `tests/` | Each component owner, C for integration | Shared saved-baseline checks already run on CPU. A owns raw-output parity, B owns reset/fresh-shot cases, C owns reader and integrated mode checks. |

## Frame lifecycle

Version 0.2 implements the fixed reference and injected reset. The replacement steps describe the intended E1/E3 integration.

1. A accepts one RGB frame with a zero-based global index, encodes it once, and exposes any required descriptor plus a read-only view of pre-update memory. Fixed + disabled bypasses scoring.
2. B inspects recent **unique** same-shot history and returns a reset request or retain decision. In oracle mode the annotated index denotes the first processed frame of the new shot.
3. If B requests a reset, A's controller applies B's reconstruction before predicting this frame, cancels pending replacement, clears old-shot state and seeds fresh-shot memory. The global frame index continues. Otherwise A may replace the persistent **first** anchor with an eligible historical state. The second reference and recent scheduling follow the official policy.
4. The controller emits one raw inverse-depth map per input and records applied events with global frame and scene generation. C can evaluate depth and read event records independently of the policy implementation.

## Callable interface

| Call | Contract |
| --- | --- |
| `adaptive_memory.upstream.load_model_factory(upstream, device)` | Returns `(create_model, provenance)` after checking the official Git revision, tracked source and relative VDA-S checkpoint hash. Each `create_model()` gives a fresh frozen model on the selected device in evaluation mode. |
| `StreamingEngine(model, *, input_size=518, device="cuda", fp32=False, cut_policy=None)` from `adaptive_memory.controller` | One instance per sequence. The fixed first reference is implemented. With `cut_policy=None`, scoring is bypassed. B may inject a policy object. Named oracle, automatic and adaptive reference modes await their implementations. |
| `engine.step(rgb) -> FrameResult` | Accepts one RGB uint8 NumPy array `[H,W,3]`. Geometry stays constant within a sequence, including across cuts. Runs one encoder and one temporal head. Returns finite float32 `inverse_depth[H,W]` on CPU, zero-based `frame_index`, `scene_generation`, `shot_index`, ordered pre-head `read_ids`, post-commit `cache_ids` and optional applied `reset`. Invalid input or an inference error leaves the stream at its previous successful frame. |
| `engine.history() -> History` | Contains `scene_generation`, global `shot_start`, and an oldest-first tuple of distinct committed `HistoryFrame(frame_index, descriptor)` entries. Frame zero of a shot has one unique entry after it commits. Policies treat descriptor tensors as read-only. |
| `CutPolicy.decide(frame_index, current, history)` | B supplies `requires_descriptor: bool`. Setting it enables descriptors from the first frame. Decisions see the current descriptor and prior same-shot history before the head. Return `None` or `ResetRequest(reason, evidence={...})` with a nonempty reason and JSON-compatible evidence. Frame zero initializes without calling the policy. Keep decisions retry-safe and derive shot-relative state from the supplied history. |
| `describe_patches(patches, patch_h, patch_w) -> FrameDescriptor` from `adaptive_memory.descriptors` | VDA-S block 11, `features[-1][0]`, contains row-major patches `[1,patch_h*patch_w,C]`. CLS is supplied separately by VDA. Pool to 4×4 regions, normalize each in float32 on the encoder device with epsilon `1e-12`. The global descriptor averages all original patches before normalization. |
| `local_similarity(left, right)`, `global_similarity(left, right)` | Both return a scalar tensor on the descriptor device. Local uses the midpoint of sorted regional dot products 8 and 9 (one-based). Global uses the dot product of the pooled vectors. Zero vectors score zero. |

## Cache and temporal positions

Each cache entry binds its global identity and optional descriptor to the entire head-state bundle. The first head call receives no history. The controller seeds 32 logical positions with one bundle by reference. Later heads receive the first two positions followed by the last 29. Each layer's states concatenate on axis 1 from `[spatial sites,1,channels]` to `[spatial sites,31,channels]`. The encoder's output and the current frame supply the remaining position. Positional encoding stays inside VDA's temporal head. Global IDs never enter its tensor operations.

The buffer grows to 42 slots after shot-local frame 10. From frame 11 each append drops the old slot at index 1. The last repeated zero disappears at frame 41. Frame 42 evicts ID 1. At global frame 100 of an uncut stream the head reads `(0,59,71,…,99)`. A reset instead sends the already encoded current frame to a fresh head, seeds 32 references to its new bundle, increments the generation and keeps its global index. Old descriptors leave the controller with their entries. A failed reset prediction commits no change.

These scheduling rules passed 120 fixture frames and matched archived official pre-frame buffers at frames 56 and 113. The historical VDA-S audit recorded eight state writes per frame. Exact layer sizes, dtype/device and positional-encoder paths on C's backend are pending. The [parity runner](../scripts/check_streaming_parity.py) records them and checks the actual tensors passed into the official head against the ordered buffer during replay.

## Integration handoff

- **B** can implement the oracle request and fresh-shot equivalence test against the callable hook. Use the first processed index of the new shot. Review the hook with A before integrating the detector. Detector thresholds, persistent candidate invalidation and combined precedence require subsequent B/A integration.
- **C** can use `FrameResult` immediately for reader development. The parity diagnostic saves run-level config/metadata, two raw arrays per processed frame and ordered traces. C owns the final scientific artifact schema, source-ID/timestamp mapping, cut labels and evaluation split.
- **A** will connect candidate selection and the E1/E4/E5 modes after the fixed-controller check. The current reset hook has been exercised with injected test requests.

A versions this contract when an API becomes callable. Changes in ordering, identity, config or output schema require review by the affected members and an entry in [DECISIONS.md](DECISIONS.md).
