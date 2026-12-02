"""C: region-dependent odds for the existing second temporal reference."""

from contextlib import ExitStack, contextmanager

import torch
import torch.nn.functional as F


SECOND_REFERENCE_INDEX = 1
STREAM_KEYS = 32
_MISSING = object()


def region_weights(current_grid, reference_grid, similarity_low, similarity_high, weight_floor):
    """Map cosine similarity at corresponding DINO grid cells to [floor, 1]."""
    if current_grid.shape != reference_grid.shape or current_grid.ndim != 3:
        raise ValueError("Expected matching H×W×D feature grids")
    similarity = (current_grid.float() * reference_grid.float()).sum(dim=-1)
    fraction = ((similarity - similarity_low) / (similarity_high - similarity_low)).clamp(0, 1)
    return weight_floor + (1 - weight_floor) * fraction


def _restore_attribute(module, name, old):
    if old is _MISSING:
        delattr(module, name)
    else:
        setattr(module, name, old)


def _replace_attribute(stack, module, name, value):
    old = vars(module).get(name, _MISSING)
    setattr(module, name, value)
    stack.callback(_restore_attribute, module, name, old)


def _make_bias(log_weights, query, key, heads, uses_xformers):
    """Match upstream's per-site temporal batches and isolate key index 1."""
    if query.shape[1] != 1 or key.shape[1] != STREAM_KEYS:
        raise RuntimeError("Expected one query frame attending over 31 cached frames and itself")
    sites = log_weights.numel()
    expected_rows = sites if uses_xformers else sites * heads
    if query.shape[0] != expected_rows:
        raise RuntimeError(f"Spatial map has {sites} cells but attention has {query.shape[0]} rows")

    log_weights = log_weights.to(device=query.device, dtype=query.dtype)
    if uses_xformers:
        bias = query.new_zeros((sites, 1, 1, STREAM_KEYS))
        bias[:, 0, 0, SECOND_REFERENCE_INDEX] = log_weights
        return bias.expand(sites, heads, 1, STREAM_KEYS)

    bias = query.new_zeros((expected_rows, 1, STREAM_KEYS))
    bias[:, 0, SECOND_REFERENCE_INDEX] = log_weights.repeat_interleave(heads)
    return bias


def _capture_spatial_dimensions(state, log_grid):
    def pre_hook(_module, inputs):
        feature = inputs[0]
        batch, _channels, frames, height, width = feature.shape
        if batch != 1 or frames != 1:
            raise RuntimeError("The region gate applies to single-image streaming decode")
        scaled = F.interpolate(
            log_grid[None, None], size=(height, width), mode="bilinear", align_corners=False,
        )
        state["log_weights"] = scaled.reshape(-1)
    return pre_hook


def _gated_attention(original, attention, state, calls, backend):
    uses_xformers = backend == "xformers"

    def with_gate(query, key, value, attention_mask=None):
        if attention_mask is not None:
            raise RuntimeError("Unexpected upstream temporal mask")
        bias = _make_bias(state["log_weights"], query, key, attention.heads, uses_xformers)
        calls[backend] += 1
        return original(query, key, value, bias)

    return with_gate


@contextmanager
def temporal_second_gate(model, weights):
    """Extend the backend call's additive mask only for the scoped decode."""
    calls = {"native": 0, "xformers": 0}
    log_grid = weights.log()
    with ExitStack() as stack:
        for motion in model.head.motion_modules:
            transformer = motion.temporal_transformer
            state = {}
            hook = transformer.register_forward_pre_hook(_capture_spatial_dimensions(state, log_grid))
            stack.callback(hook.remove)
            for block in transformer.transformer_blocks:
                for attention in block.attention_blocks:
                    for backend, name in (("native", "_attention"), ("xformers", "_memory_efficient_attention_xformers")):
                        original = getattr(attention, name)
                        gated = _gated_attention(original, attention, state, calls, backend)
                        _replace_attribute(stack, attention, name, gated)
        yield calls


class RegionGate:
    uses_grid = True

    def __init__(self, config):
        self.similarity_low = float(config["similarity_low"])
        self.similarity_high = float(config["similarity_high"])
        self.weight_floor = float(config["weight_floor"])
        if not -1 <= self.similarity_low < self.similarity_high <= 1:
            raise ValueError("Cosine mapping thresholds must be strictly increasing inside [-1, 1]")
        if not 0 < self.weight_floor <= 1:
            raise ValueError("Weight floor must be in (0, 1]")

    def step(self, ctx):
        second_id = ctx.reference_ids[SECOND_REFERENCE_INDEX]
        weights = region_weights(
            ctx.grid, ctx.history_grids[second_id],
            self.similarity_low, self.similarity_high, self.weight_floor,
        )
        with temporal_second_gate(ctx.model, weights) as calls:
            decoded = ctx.decode()
        if not sum(calls.values()):
            raise RuntimeError("No temporal attention called the region gate")

        weights_list = weights.cpu().tolist()
        flat = [weight for row in weights_list for weight in row]
        audit = {
            "selected_second_id": second_id,
            "gated_key_index": SECOND_REFERENCE_INDEX,
            "attention_calls": calls,
            "region_weights": weights_list,
            "weight_min": min(flat),
            "weight_max": max(flat),
            "downweighted_region_count": sum(weight < 1.0 for weight in flat),
        }
        return decoded, audit


def build_policy(config):
    return RegionGate(config)
