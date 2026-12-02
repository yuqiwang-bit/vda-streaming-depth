# Shared second-reference evaluation in VDA-S

For each method, replay the official implementation and the method on the same Colab GPU.

- `protocol.json` pins two Bonn windows, the source revision, the checkpoint hash, the precision, and the evaluation rules. Intervention starts at RGB-D pair index 168 or 339. Evaluate the next 20 sampled frames and fit a shared scale and shift using the 30 official samples immediately before intervention.
- Keep the first reference and the 29 most recent frames fixed, with a cache capacity of 42. Older candidates come from `eligible_ids`. B's predetermined `b_proposals` select sample index `t−35` on each frame.
- Report AbsRel, adjacent-frame depth-change MAE, per-frame latency, and PyTorch peak allocation. Latency includes feature extraction, scoring, selection, decoding, and the CPU return. Each window must improve at least one error metric by 2% with at most a 2% increase in the other.

## Method interface

`method.py` defines `build_policy(config)`, which constructs a fresh policy for each video. `uses_grid` is a Boolean. `step(ctx)` returns `(decoded, audit)`, where `decoded` is the `(depth, new_cache)` result of `ctx.decode()`. The `audit` JSON object includes `selected_second_id`. The returned cache is committed for the next frame.

`ctx` exposes `model` (the upstream streaming model), `sequence` (the Bonn sequence name), `frame_index` (the zero-based sample index), `input_shape` (B,T,C,H,W), `grid` (a normalized CUDA float32 4×4×D grid when requested), `history_grids` (frame IDs mapped to grids), `reference_ids` (the first frame, the official second reference, and the 29 recent frames), `eligible_ids` (older IDs including the official second reference), and `proposed_second_id` (B's fixed proposal). `ctx.decode(second_id=None)` reuses the encoded image. An explicit ID replaces the second read slot. C can install and remove an attention hook around `ctx.decode()` to alter the official second reference key. Pass the configuration JSON with `--method-config`.

A rerun records the method source, configuration, shared protocol, environment, and execution logs.
