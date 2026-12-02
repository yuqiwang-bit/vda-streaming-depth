"""Validate C's second-key mask and unit-weight replay on a Colab CUDA runtime."""

import argparse
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import cv2
import torch

from method import SECOND_REFERENCE_INDEX, _make_bias, region_weights, temporal_second_gate
from run_anchor_probe import read_bgr
from run_bonn_baseline import paired_frames, sha256


def verify_attention_math(CrossAttention):
    """An isolated value on the second key exposes the effective probability."""
    layer = CrossAttention(query_dim=16, dim_head=8, heads=2).cuda().eval()
    weights = torch.tensor([1.0, 0.5, 0.1, 0.75], device="cuda")
    sites = weights.numel()
    query = torch.zeros((sites * layer.heads, 1, 8), device="cuda", dtype=torch.float16)
    key = torch.zeros((query.shape[0], 32, 8), device="cuda", dtype=query.dtype)
    value = torch.zeros_like(key)
    value[:, SECOND_REFERENCE_INDEX] = 1

    native = _make_bias(weights.log(), query, key, layer.heads, uses_xformers=False)
    other_indices = [index for index in range(32) if index != SECOND_REFERENCE_INDEX]
    assert torch.count_nonzero(native[..., other_indices]).item() == 0
    torch.testing.assert_close(
        native[:, 0, SECOND_REFERENCE_INDEX], weights.log().half().repeat_interleave(layer.heads),
        atol=0, rtol=0,
    )
    efficient = _make_bias(
        weights.log(), query.reshape(sites, layer.heads, 1, 8).transpose(1, 2),
        key.reshape(sites, layer.heads, 32, 8).transpose(1, 2), layer.heads, uses_xformers=True,
    )
    torch.testing.assert_close(efficient.reshape_as(native), native, atol=0, rtol=0)

    unit = _make_bias(weights.new_zeros(sites), query, key, layer.heads, uses_xformers=False)
    torch.testing.assert_close(layer._attention(query, key, value, unit),
                               layer._attention(query, key, value), atol=0, rtol=0)
    gated = layer._attention(query, key, value, native)
    expected = (weights / (31 + weights))[:, None, None].expand_as(gated)
    torch.testing.assert_close(gated.float(), expected, atol=3e-5, rtol=0)
    return {"backend_mask_layouts_match": True, "unit_attention_max_abs": 0,
            "second_value_probability_max_abs": float((gated.float() - expected).abs().max().item())}


def verify_spatial_mapping(config):
    current = torch.zeros((4, 4, 2), device="cuda")
    current[..., 0] = 1
    reference = current.clone()
    reference[0, 0] = current.new_tensor([0.0, 1.0])
    weights = region_weights(current, reference, config["similarity_low"],
                             config["similarity_high"], config["weight_floor"])
    torch.testing.assert_close(weights[0, 0], weights.new_tensor(config["weight_floor"]), atol=1e-7, rtol=0)
    torch.testing.assert_close(weights[0, 1:], torch.ones_like(weights[0, 1:]), atol=0, rtol=0)
    torch.testing.assert_close(weights[1:], torch.ones_like(weights[1:]), atol=0, rtol=0)
    return {"spatial_grid_floor": float(weights.min().item()), "spatial_grid_max": float(weights.max().item())}


def override_state(model):
    fields = ("_attention", "_memory_efficient_attention_xformers")
    return [(block, tuple(vars(block).get(name) for name in fields))
            for module in model.head.motion_modules
            for transformer in module.temporal_transformer.transformer_blocks
            for block in transformer.attention_blocks]


def verify_real_decode(model, images, input_size, probe_index):
    """Reuse one real image encoding and one cache for official, unit and spatial decodes."""
    original = model.forward_depth
    checks = {}

    class ExpectedError(Exception):
        pass

    def verify(features, shape, cached_hidden_state_list=None):
        cache = cached_hidden_state_list
        official = original(features, shape, cached_hidden_state_list=cache)
        if model.id != probe_index:
            return official

        baseline_overrides = override_state(model)
        baseline_ids = tuple(model.frame_id_list)
        with temporal_second_gate(model, torch.ones((4, 4), device="cuda")) as calls:
            unit = original(features, shape, cached_hidden_state_list=cache)
        expected_calls = sum(len(t.attention_blocks)
                             for motion in model.head.motion_modules
                             for t in motion.temporal_transformer.transformer_blocks)
        assert sum(calls.values()) == expected_calls
        # A pinned torch backend can allow minor FP16 kernel rounding after adding a mask.
        atol = 0 if not calls["xformers"] else 1e-3
        rtol = 0 if not calls["xformers"] else 1e-3
        torch.testing.assert_close(unit[0], official[0], atol=atol, rtol=rtol)
        for original_cache, unit_cache in zip(official[1], unit[1], strict=True):
            torch.testing.assert_close(unit_cache, original_cache, atol=atol, rtol=rtol)
        assert override_state(model) == baseline_overrides

        weights = torch.ones((4, 4), device="cuda")
        weights[-2:, :2] = 0.1
        with temporal_second_gate(model, weights) as spatial_calls:
            changed = original(features, shape, cached_hidden_state_list=cache)
        signal = float((changed[0] - official[0]).abs().max().item())
        assert signal > 0 and sum(spatial_calls.values()) == expected_calls
        assert override_state(model) == baseline_overrides and tuple(model.frame_id_list) == baseline_ids

        try:
            with temporal_second_gate(model, weights):
                raise ExpectedError
        except ExpectedError:
            pass
        assert override_state(model) == baseline_overrides
        for motion in model.head.motion_modules:
            assert not motion.temporal_transformer._forward_pre_hooks
        checks.update({
            "official_second_id": baseline_ids[1],
            "cached_frame_ids": baseline_ids,
            "unit_attention_calls": calls,
            "unit_depth_max_abs": float((unit[0] - official[0]).abs().max().item()),
            "unit_cache_max_abs": max(float((a - b).abs().max().item())
                                      for a, b in zip(unit[1], official[1], strict=True)),
            "spatial_attention_calls": spatial_calls,
            "spatial_depth_max_abs": signal,
            "hook_restored_after_success_and_exception": True,
            "cache_ids_preserved": True,
        })
        return official

    model.forward_depth = verify
    try:
        with torch.inference_mode():
            for image in images:
                model.infer_video_depth_one(image, input_size=input_size, device="cuda", fp32=False)
    finally:
        del model.forward_depth
    if not checks:
        raise RuntimeError("Real parity check did not reach its designated frame")
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--method-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("Verification must use the independent Colab GPU")
    protocol = json.loads(args.protocol.read_text())
    config = json.loads(args.method_config.read_text())
    sys.path.insert(0, str(args.upstream.resolve()))
    from video_depth_anything.motion_module.attention import CrossAttention
    from video_depth_anything.video_depth_stream import VideoDepthAnything

    with torch.inference_mode():
        math_checks = verify_attention_math(CrossAttention)
        grid_checks = verify_spatial_mapping(config)

    sequence = protocol["sequences"][0]
    event = sequence["event_index"]
    archive_path = args.data_dir / (sequence["name"] + ".zip")
    if sha256(archive_path) != sequence["sha256"]:
        raise RuntimeError("Incorrect parity-check Bonn data")
    with ZipFile(archive_path) as archive:
        pairs = paired_frames(archive, protocol["rgb_depth_tolerance_ms"] / 1000)
        sample = pairs[::sequence["stride"]][:event + 1]
        if ((len(sample) != event + 1)
                or sample[-1]["rgb_member"] != pairs[sequence["event_pair_index"]]["rgb_member"]):
            raise RuntimeError("Parity clip does not match the specified event")
        images = [cv2.cvtColor(read_bgr(archive, pair), cv2.COLOR_BGR2RGB) for pair in sample]

    checkpoint = args.upstream / "checkpoints/video_depth_anything_vits.pth"
    if sha256(checkpoint) != protocol["checkpoint_sha256"]:
        raise RuntimeError("Incorrect VDA-S checkpoint")
    model = VideoDepthAnything(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    model = model.cuda().eval()
    real_checks = verify_real_decode(model, images, protocol["input_size"], event)
    checks = {"status": "passed", "gpu": torch.cuda.get_device_name(0),
              "sequence": sequence["name"], "sample_index": event,
              **math_checks, **grid_checks, **real_checks}
    args.output.write_text(json.dumps(checks, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("C_PARITY", json.dumps(checks, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
