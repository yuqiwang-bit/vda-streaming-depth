# VDA-007. History budget and old/new allocation

The study varied the history read budget `H` during natural updates (family A), and the number `K` of pre-cut positions during a post-reset transition at fixed budget (family B). The frozen VDA-S evaluation ran on one Tesla T4. A31 matched the official branch on 720 frames. B31 at `K=0, 1, 20` matched the same-device VDA-006 references on 1,440 frames, including ordered reference IDs and eight layer writes.

## Development selections

| Family | Frozen choice | Mean development AbsRel change | Mean development depth-change MAE change | Reference |
| --- | --- | ---: | ---: | --- |
| A, four cut directions | H=28 | +1.61% | +0.23% | A31 |
| A, two natural streams | H=28 | +1.81% | +0.05% | A31 |
| B, four cut directions | H=20 and K=7 | −2.53% | +1.63% | H=20 full reset |

A28 met the mean criterion across the development groups. Its worst individual AbsRel increase was 12.65%. B's depth optimum subject to the temporal constraint was `K=8`. The rule selected `K=7` as the smaller near-optimal choice. At fixed `K=20`, increasing `H` from 20 to 31 lowered temporal MAE in all four directions, while the depth response remained direction-dependent.

## Independent footage and resource scope

The held-out recordings were `rgbd_bonn_crowd3` and `rgbd_bonn_moving_nonobstructing_box2`. On both constructed cut directions, the locked B policy increased both errors relative to same-budget natural update A20. On the natural `crowd3` stream, A28 increased AbsRel by 2.56% relative to A31. The development threshold applies to group means.

There were 96 independent same-device timing replays on the four development cuts. The resource table separates whole-stream costs from the target history segment. H denotes positions read, with the current frame counted separately.

[Development A means](evidence/a_means.csv) · [Development B means](evidence/b_means.csv) · [Frozen selections](evidence/recommendations_lock.json) · [Held-out cuts](evidence/holdout_hard_quality.csv) · [Held-out natural streams](evidence/holdout_natural_quality.csv) · [Resource measurements](evidence/resources.csv) · [Verification](evidence/verification.json)
