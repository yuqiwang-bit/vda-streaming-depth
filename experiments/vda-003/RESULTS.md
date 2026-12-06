# VDA-003. Held-out compact-cache validation

The completed run `VDA-003/run02` used one Colab NVIDIA L4. The held-out Bonn windows contained 86 scored frames in `balloon` and 120 in `placing_nonobstructing_box`. The benchmark used an official prefix through sample 59 and one per-sequence calibration from samples 30–59. Temporal error includes the continuous transition from sample 59 to 60.

The official Bonn indexes list two absent depth PNGs for Balloon and three for Placing. Restricting the indexes to present PNGs preserved the selected timestamp pairs and sampled windows. Independent Colab rescoring reproduced the quality scores. [Independent verification](evidence/verification.json)

## Fixed-35 compaction

The fixed-35 caches with 42 and 36 records matched all 206 inverse-depth predictions, reference IDs, and 1,648 newly written layer states. Resident cache bytes fell from 373,180,416 to 319,868,928 (14.29%). Relative to the official age-41 branch, the fixed-35 branch stayed within the 2% quality tolerance on both metrics in both windows.

| Window | Fixed-35 AbsRel change vs official | Fixed-35 depth-change MAE change vs official | Fixed-35 steady peak, 42 → 36 records (MiB) |
| --- | ---: | ---: | ---: |
| Balloon | −0.67% | −0.19% | 981.43 → 924.48 |
| Placing box | +0.88% | +0.41% | 981.43 → 927.76 |

## Layerwise packing

At the official age of 41, materializing each attention layer's history only when used also preserved all 206 maps, selected references, and 1,648 newly written states. Resident cache storage stayed at 373,180,416 bytes. The steady PyTorch allocated peak dropped from 981.43 to 770.26 MiB in Balloon (21.52%) and to 774.57 MiB in Placing (21.08%).

The results cover the two labeled, contiguous Bonn windows and the frozen model, calibration, and inputs described in the run. [Quality and timing CSV](evidence/metrics.csv) · [Frozen configuration](evidence/holdout_config.json) · [Archive recovery verification](evidence/recovery_receipt.json)
