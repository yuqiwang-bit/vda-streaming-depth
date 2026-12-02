# Frozen study plan for the second reference in streaming VDA-S

Test whether changing the age of the second long-term reference improves a frozen Video Depth Anything Small model with one encode and one decode per frame. Analyze Method B before deciding whether motion adaptation merits a test. Run preprocessing, inference, metric recalculation, diagnostics, and plotting in Colab. The original schedule calls for locked results on December 10, a submission-ready draft on December 14, and submission on December 15. [Completed study results](RESULTS.md)

## 1. Verify fixed intervals

Reuse the [previous comparison](../parallel/RESULTS.md) and its [shared protocol](common/protocol.json). Pin the same upstream revision, checkpoint, input size 518, FP16, and RGB-D pairing. Use `rgbd_bonn_kidnapping_box` and `rgbd_bonn_person_tracking` and intervene at zero-based sampled frames 56 and 113, respectively. Sample every third RGB-D pair and evaluate 20 frames per window. Fit one scale and shift per clip from the previous 30 official inverse-depth predictions and ground truth. Share it across branches.

Keep the first frame and the latest 29 frames fixed. Use sample index `t−k` for the second reference. Start each interval from the same official prefix and replay the full window, committing each branch's own cache on every frame. First check that fixed 41 matches official and fixed 35 matches archived B in both raw inverse depth and selected reference IDs. For cross-instance archive checks, replay official and B repeatedly on the same GPU and record numerical drift and maximum deviation. If differences exceed the specified bounds, inspect cache writes, decode calls, and the numerical environment before interpreting metrics.

Test every integer `k` from 30 through 41 for 480 evaluated frames across the two windows, excluding warmup and verification. Report AbsRel and adjacent-frame depth-change MAE in meters per clip and interval, with relative changes against the official branch. Include the intervention boundary and use pixels with valid ground truth in both adjacent frames. Record reference IDs and encode and decode counts per frame. Compare the official branch, B, fixed 35, and the final fixed comparator on the same GPU. Measure synchronized end-to-end mean, P50, and P95 latency and PyTorch peak allocation, including decisions, concatenation, decoding, synchronization, and the output return.

Use the frozen `b_proposals` table for replaying B. Fixed and adaptive branches should select IDs from the live cache and assemble the input to one decode directly.

## 2. Choose a development route

A trajectory qualifies on a clip if at least one error falls by 2% relative to the official branch and the other rises by at most 2%. To pass the development gate it must qualify on both clips. Rank fixed intervals by the number of qualifying windows, the lowest worst-window relative AbsRel change, proximity to 35, and then smaller interval.

- If an interval passes both windows, lock it and evaluate it on independent clips.
- If each window has qualifying intervals and their sets are disjoint, test one causal motion rule. Use sparse tracking and a robust affine fit on adjacent RGB thumbnails to estimate shared 2D motion across regions. Normalize by image diagonal. Select the eligible interval whose accumulated displacement is closest to the target. Set the target to 35 times the median valid single-step displacement in the two RGB prefixes. Fall back to 35 when the estimate lacks spatially distributed support. Break ties by proximity to 35 and then smaller interval. Set tracking parameters and validity thresholds on development prefixes. Read only the current and past RGB frames and decode once. Require the same development gate before holdout.
- If any window has zero qualifying intervals, stop interval expansion for this study and analyze the results. The test bounds each constant-interval trajectory, leaving dynamic switching within a window open. A scene-cut reset needs an independent control with actual cuts.

## 3. Diagnose scale and shift

In Colab, fit a positive scale and an offset from B's archived inverse depth to the official archive using the first five intervention frames per clip. Freeze both values and compare metric gaps and spatial residuals over the next 15 frames. Check the official branch against itself and test recovery of a known affine transform. Keep the shared calibration fit on the 30 pre-intervention frames for the primary metrics. The experiment quantifies what a single scale and shift can explain. Residuals can still include time-varying scale.

## 4. Held-out evaluation and report

Predeclare `rgbd_bonn_balloon` and `rgbd_bonn_placing_nonobstructing_box`. Start at sample 60 and evaluate 120 frames or to the end of the video. Report the actual frame count. Fit the shared calibration on the first 30 official frames and run the holdout after locking the strategy. Compare the official branch, fixed 35, and the top-ranked fixed development comparator, merging duplicate configurations.

For a motion policy, add a control that right-rotates its chosen interval schedule by half the window, rounded down. Preserve the usage count of every interval and replay the shifted schedule independently. Mark any clip with identical schedules as unable to distinguish timing effects. Apply the 2% criterion per clip against the official branch, the strongest fixed comparator, and the shifted control. Retain motion timing only if the policy passes against both the strongest fixed comparator and the shifted control. These two held-out windows would provide preliminary verification within one dataset.

If the quality benefit fails to replicate and time permits, test an equivalent compact cache at fixed 35. After the same official prefix, keep the first and the latest 35 frames. Compare against a 42-record cache using the same direct concatenation and single decode. Check predictions, read IDs, and newly written layer states per frame. Measure resident bytes, steady-state and warmup-inclusive peak allocation, and end-to-end latency. Reducing 42 records to 36 removes 14.3% of the steady-state cache records. Report measured total memory and latency.

Deliver a reproducible Colab entry point, frozen settings, per-frame selections and prediction verification, per-video metrics, interval curves, scale diagnostic figures, and the continuation decision. The original plan schedules the sweep and diagnosis for December 2–4, any qualifying holdout for December 5–9, locked tables on December 10, and report preparation on December 11–14.
