# VDA-001. Scene-cut reset demonstration

The unlabeled demonstration used frozen Video Depth Anything Small on CPU in FP32, with input size 224 and sampling at 6 fps. It joined 18 samples from an OpenCV walkway clip to 17 samples from the upstream roller-coaster clip. The cut threshold was 0.22. Periodic reset was set to every 24 frames.

The detector reset the cache at the constructed cut, frame 19. The periodic reset occurred at frame 25. The cut-triggered branch matched the same model's fresh official streaming predictions over the first six frames of the new shot.

| Policy | First target frame MAE | First six target frames MAE |
| --- | ---: | ---: |
| Official stream | 0.773776 | 0.621472 |
| Periodic reset | 0.773776 | 0.621472 |
| Cut-triggered reset | 0 | 0 |

MAE is measured in relative inverse-depth model units against the fresh stream. This is an agreement test on one constructed cut. The labeled scene-cut accuracy evaluation begins in [VDA-004](../vda-004/RESULTS.md).

[Run parameters and source provenance](evidence/summary.json)
