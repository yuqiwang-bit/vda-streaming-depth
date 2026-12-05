
"""Training-free hard-cut detection using VDA frame descriptors."""

from statistics import median

from .controller import History, ResetRequest
from .descriptors import (
    FrameDescriptor,
    local_similarity,
    global_similarity,
)


class HardCutDetector:
    """
    Detects abrupt scene changes by comparing the current frame
    with recent frames from the existing scene.

    Thresholds are initial experimental values, not calibrated results.
    """

    requires_descriptor = True

    def __init__(
        self,
        local_threshold: float = 0.55,
        global_threshold: float = 0.65,
        history_window: int = 3,
    ):
        if not -1.0 <= local_threshold <= 1.0:
            raise ValueError("local_threshold must be between -1 and 1")

        if not -1.0 <= global_threshold <= 1.0:
            raise ValueError("global_threshold must be between -1 and 1")

        if history_window < 1:
            raise ValueError("history_window must be at least 1")

        self.local_threshold = local_threshold
        self.global_threshold = global_threshold
        self.history_window = history_window

    def decide(
        self,
        frame_index: int,
        current: FrameDescriptor | None,
        history: History,
    ) -> ResetRequest | None:

        if current is None:
            return None

        # Use only recent frames with valid descriptors.
        previous_frames = [
            frame
            for frame in history.frames
            if frame.frame_index < frame_index
            and frame.descriptor is not None
        ]

        previous_frames = previous_frames[-self.history_window:]

        if not previous_frames:
            return None

        # Compare the current frame with recent same-shot history.
        local_scores = [
            local_similarity(current, frame.descriptor).item()
            for frame in previous_frames
        ]

        global_scores = [
            global_similarity(current, frame.descriptor).item()
            for frame in previous_frames
        ]

        local_score = median(local_scores)
        global_score = median(global_scores)

        # Require both regional and global evidence of a scene change.
        is_hard_cut = (
            local_score < self.local_threshold
            and global_score < self.global_threshold
        )

        if not is_hard_cut:
            return None

        return ResetRequest(
            reason="automatic_hard_cut",
            evidence={
                "frame_index": frame_index,
                "local_similarity": local_score,
                "global_similarity": global_score,
                "compared_frames": [
                    frame.frame_index for frame in previous_frames
                ],
            },
        )
