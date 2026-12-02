"""Accept a fixed second-reference proposal when same-frame inverse depth agrees."""

import math

import torch


class SameFrameGate:
    uses_grid = False

    def __init__(self, config):
        self.sample_stride = int(config["sample_stride"])
        self.scale_factor_limit = float(config["scale_factor_limit"])
        self.shift_fraction_limit = float(config["shift_fraction_limit"])
        self.relative_spread_floor = float(config["relative_spread_floor"])
        self.reference_median_floor = float(config["reference_median_floor"])
        if self.sample_stride < 1:
            raise ValueError("sample_stride must be at least 1")
        if not math.isfinite(self.scale_factor_limit) or self.scale_factor_limit <= 1:
            raise ValueError("scale_factor_limit must exceed 1")
        for name in ("shift_fraction_limit", "relative_spread_floor", "reference_median_floor"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

    def assess(self, official, proposed):
        if official.shape != proposed.shape or official.ndim < 2:
            raise ValueError("Expected two aligned inverse-depth maps")
        stride = self.sample_stride
        x = official[..., ::stride, ::stride].float().flatten()
        y = proposed[..., ::stride, ::stride].float().flatten()
        if x.numel() < 2:
            return False, {"reason": "too_few_samples", "sample_count": int(x.numel())}

        x_mean = x.mean()
        y_mean = y.mean()
        centered = x - x_mean
        variance = centered.square().mean()
        covariance = (centered * (y - y_mean)).mean()
        scale = covariance / variance.clamp_min(torch.finfo(x.dtype).tiny)
        shift = y_mean - scale * x_mean
        median = x.abs().median()
        magnitude = median.clamp_min(self.reference_median_floor)
        residual = (y - (scale * x + shift)).square().mean().sqrt()
        values = torch.stack((scale, shift, shift / magnitude, variance.sqrt() / magnitude,
                              residual / magnitude, median)).cpu().tolist()
        scale, shift, shift_fraction, relative_spread, residual_fraction, median = values
        stats = {
            "sample_count": int(x.numel()),
            "affine_scale": scale,
            "affine_shift_inverse_depth": shift,
            "affine_shift_fraction_of_official_median": shift_fraction,
            "official_spread_fraction": relative_spread,
            "affine_residual_rmse_fraction": residual_fraction,
            "official_median_abs_inverse_depth": median,
        }
        if not all(math.isfinite(value) for value in values):
            stats.update({key: None for key, value in stats.items() if not math.isfinite(value)})
            return False, {"reason": "nonfinite_fit", **stats}
        if median < self.reference_median_floor or relative_spread < self.relative_spread_floor:
            return False, {"reason": "insufficient_official_dynamic_range", **stats}

        scale_safe = 1 / self.scale_factor_limit <= scale <= self.scale_factor_limit
        shift_safe = abs(shift_fraction) <= self.shift_fraction_limit
        if not scale_safe and not shift_safe:
            reason = "scale_and_shift_outside_limits"
        elif not scale_safe:
            reason = "scale_outside_limit"
        elif not shift_safe:
            reason = "shift_outside_limit"
        else:
            reason = "within_scale_and_shift_limits"
        return scale_safe and shift_safe, {"reason": reason, **stats}

    def step(self, ctx):
        official_second = int(ctx.reference_ids[1])
        if ctx.proposed_second_id is None:
            raise ValueError(f"Missing fixed B proposal at frame {ctx.frame_index}")
        proposed_second = int(ctx.proposed_second_id)
        if proposed_second == official_second or proposed_second not in ctx.eligible_ids:
            raise ValueError(f"Invalid fixed B proposal {proposed_second} at frame {ctx.frame_index}")

        official = ctx.decode()
        proposed = ctx.decode(proposed_second)
        accepted, statistics = self.assess(official[0], proposed[0])
        chosen = proposed if accepted else official
        audit = {
            "selected_second_id": proposed_second if accepted else official_second,
            "official_second_id": official_second,
            "proposed_second_id": proposed_second,
            "accepted": accepted,
            **statistics,
        }
        return chosen, audit


def build_policy(config):
    return SameFrameGate(config)
