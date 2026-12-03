# Member A handoff

**Updated December 4, 2026, 01:30 UTC+08:00.** Work is local and uncommitted on `vda-streaming-depth-A`, based on the published scaffold `932c9862ecc5a5129399b5b30ce3c48b25e81b10`. The reference revision is `4f5ae23172ba60fd7bc11ef671cca678842c7072`. [Session log](sessions/2026-12-04_A_001.md) · [Decisions D05–D06](../DECISIONS.md)

| Milestone | Status and remaining evidence |
| --- | --- |
| A1–A2 · setup and reference | A's CPU environment is recorded. The asset pins agree with saved GPU evidence. The official checkout, weights and a CUDA-enabled PyTorch build were absent here. The new runner will capture a fresh official reference on C's machine. |
| A3–A4 · contract and controller | Contract 0.2 and fixed + disabled are implemented. Synthetic tensor, ID, raw-output and error-path tests pass. The real checkpoint comparison and B/C review remain open. |
| A5–A7 · policies and integration | Local/global descriptor primitives and the same-frame reset hook are implemented. Candidate selection, periodic/global/local policy triggers, calibrated parameters and B's named modes remain pending. |

## Use the current engine

From the team root with the [prepared upstream checkout and weights](../../context_files/ENVIRONMENT.md):

```python
from pathlib import Path
from adaptive_memory.upstream import load_model_factory
from adaptive_memory.controller import StreamingEngine

create_model, provenance = load_model_factory(Path("upstream"), "cuda")
engine = StreamingEngine(create_model())   # fixed reference, cuts disabled, input size 518, CUDA autocast
# For each RGB uint8 H×W×3 frame in one constant-resolution sequence:
# result = engine.step(rgb)
# raw_inverse_depth = result.inverse_depth  # CPU float32 H×W at the input resolution
```

The first head call receives no history. The next calls read two historical and 29 recent positions. There are at most 42 logical entries. The output carries `frame_index`, `scene_generation`, `shot_index`, `read_ids`, `cache_ids` and the applied `reset`. The [controller](../../adaptive_memory/controller.py) stages a frame so a failed inference can be retried. Input resolution changes raise an error before encoding.

**For B.** Supply `cut_policy` with `requires_descriptor` and `decide(frame_index, current, history)`. The callback sees distinct prior same-shot entries, ordered oldest first. Return `None` or `ResetRequest(reason, evidence)`. A request at frame t starts the new shot on t and omits old history from the head. The next callback sees only the new generation's committed descriptors. ID-only oracle requests can set `requires_descriptor=False`. The [descriptor module](../../adaptive_memory/descriptors.py) provides `local_similarity` and `global_similarity`. The regional array is `[16,C]` and the global vector `[C]`, both float32 on the encoder device. Review the [full contract](../INTERFACE_CONTRACT.md) before integration.

**For C.** The human expects C to own evaluation. Current hardware, checkpoint access and data split remain unconfirmed on this branch. The E0 check generates a 48-frame pan unless `--video` is supplied. Use a fresh output path on the prepared machine.

```bash
python -B -m unittest discover -s tests -v
python -m scripts.check_streaming_parity --upstream upstream --output outputs/e0-parity-001
```

## Verification and next actions

Eleven CPU tests passed. A 120-frame fixture verified head tensor order, one encode/decode per frame and bounded storage. Its pre-frame IDs matched the saved official Bonn buffers at 56 and 113. A separate 48-frame fixture produced maximum and mean raw differences of zero. Injected consecutive resets matched fresh-shot fixture predictions. Deliberate tensor reordering and raw-depth perturbation both failed their respective checks.

1. **C + A** run the [pretrained parity comparison](../../context_files/BASELINES.md) on this code. Inspect `run_metadata.json` for 48 compared frames, identical ordered IDs and max absolute error ≤ `1e-6`. Inspect the official head-input and state-layout files for actual shapes, precision and positional encoders. A investigates the first differing input, state or output if the gate fails.
2. **B** tests a real oracle policy against independent fresh-shot inference using the callable hook. C owns processed cut annotations and the evaluation protocol.
3. **A** connects bounded reference selection after the E0 gate. Finalize eligible IDs, treatment of duplicates, persistence, margin, cooldown and periodic interval. C calibrates on development sequences before the held-out comparison. Neither accuracy nor GPU overhead has been measured for this controller.
