# Fixed scale and shift in archived Method B predictions

A scale and shift fitted on the first five intervention frames increased the inverse-depth residual MAE over the next 15 frames in both clips. In `person_tracking` the AbsRel improvement against the official branch persisted after correction, changing from 4.13% to 4.58%. The fitted affine mapping does not explain that window's gain.

## Depth errors over the last 15 frames

| Sequence | Metric | Official | B | Adjusted B | B vs. official | Adjusted B vs. official |
|---|---|---:|---:|---:|---:|---:|
| `kidnapping_box` | AbsRel | 0.059823 | 0.059680 | 0.059760 | −0.240% | −0.105% |
| `kidnapping_box` | Depth-change MAE (m) | 0.048982 | 0.049071 | 0.049082 | +0.181% | +0.204% |
| `person_tracking` | AbsRel | 0.071358 | 0.068411 | 0.068090 | −4.130% | −4.579% |
| `person_tracking` | Depth-change MAE (m) | 0.044500 | 0.044166 | 0.044188 | −0.749% | −0.700% |

Each fit uses only the two inverse-depth prediction arrays for that clip. All branches share the archived metric-depth calibration from the 30 pre-intervention official frames. The first temporal comparison uses frame five as the predecessor, with the same correction applied in adjusted B. Depth-change MAE uses pixels with valid ground truth in both adjacent frames and weights the 15 evaluated frames equally. [Per-frame metrics](results-2026-12-02/per_frame.csv) · [Metric differences](results-2026-12-02/heldout_metrics.png)

## Inverse-depth residuals

| Sequence | Fitted scale | Fitted shift | RMSE, first 5 frames, B → adjusted B | MAE, last 15 frames, B → adjusted B | RMSE, last 15 frames, B → adjusted B |
|---|---:|---:|---:|---:|---:|
| `kidnapping_box` | 0.99904815 | +0.00371453 | 0.007616 → 0.007530 | 0.004384 → 0.004465 | 0.005737 → 0.005972 |
| `person_tracking` | 1.00130296 | −0.00398553 | 0.016162 → 0.015795 | 0.034715 → 0.036765 | 0.038859 → 0.041308 |

Residuals are measured against official inverse depth in model output units. The spatial plots use sample indices 68 and 125, with a common color scale across all four panels. For adjusted B in `person_tracking`, the standard deviation of per-frame residual means over time is 0.02820, and the mean within-frame spatial standard deviation is 0.00834. The residuals may contain spatial structure and time-varying scale or shift. [Spatial residuals](results-2026-12-02/spatial_residuals.png) · [Spatial grid statistics](results-2026-12-02/summary.json)

## Verification

Recomputing the original official and B metrics across both 20-frame windows reproduced every saved value. The identity control recovered scale 1 and shift 0, with zero change in inverse depth or either metric. The known affine control recovered the transform in both clips, with maximum reconstruction error of about `1.78 × 10⁻¹⁴` over the final frames and their predecessor.

Fitting, metric computation, controls, and plotting ran on Colab CPU. Process 8245 exited successfully on December 1, 2026, at 17:28:23 UTC. [Detailed checks](results-2026-12-02/verification.json) · [Reproduction](README.md)
