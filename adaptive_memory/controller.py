
"""One-frame controller for the fixed first reference and a before-head reset."""

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import torch
import torch.nn.functional as F

from .descriptors import FrameDescriptor, describe_patches
from .upstream import make_transform


WINDOW_LENGTH = 32
RECENT_FRAMES = WINDOW_LENGTH - 3
CACHE_CAPACITY = 42


@dataclass(frozen=True)
class HistoryFrame:
    frame_index: int
    descriptor: FrameDescriptor | None


@dataclass(frozen=True)
class History:
    scene_generation: int
    shot_start: int
    frames: tuple[HistoryFrame, ...]


@dataclass(frozen=True)
class ResetRequest:
    reason: str
    evidence: dict = field(default_factory=dict)


class CutPolicy(Protocol):
    requires_descriptor: bool

    def decide(
        self,
        frame_index: int,
        current: FrameDescriptor | None,
        history: History,
    ) -> ResetRequest | None:
        """Read-only decision for this frame."""


@dataclass(frozen=True, eq=False)
class _CacheEntry:
    frame: HistoryFrame
    states: tuple[torch.Tensor, ...]


@dataclass(frozen=True, eq=False)
class FrameResult:
    frame_index: int
    scene_generation: int
    shot_index: int
    inverse_depth: np.ndarray
    read_ids: tuple[int, ...]
    cache_ids: tuple[int, ...]
    reset: ResetRequest | None


class StreamingEngine:
    """Use one instance per sequence with an eval-mode VDA model."""

    def __init__(
        self,
        model,
        *,
        input_size: int = 518,
        device: str = "cuda",
        fp32: bool = False,
        cut_policy: CutPolicy | None = None,
    ):
        if input_size < 14:
            raise ValueError("input_size must be at least one VDA patch (14 pixels)")

        if model.training:
            raise ValueError("Streaming inference requires model.eval()")

        self._model = model
        self._input_size = input_size
        self._device = torch.device(device)
        self._fp32 = fp32
        self._cut_policy = cut_policy

        self._cache: tuple[_CacheEntry, ...] = ()
        self._transform = None
        self._shape = None

        self._next_frame = 0
        self._generation = 0
        self._shot_start = 0

    def history(self) -> History:
        """Expose unique committed frames, oldest first."""

        frames = {
            entry.frame.frame_index: entry.frame
            for entry in self._cache
        }

        return History(
            self._generation,
            self._shot_start,
            tuple(frames.values()),
        )

    @torch.inference_mode()
    def step(self, rgb: np.ndarray) -> FrameResult:

        if (
            not isinstance(rgb, np.ndarray)
            or rgb.dtype != np.uint8
            or rgb.ndim != 3
            or rgb.shape[2] != 3
            or min(rgb.shape[:2]) == 0
        ):
            raise ValueError(
                "Expected uint8 RGB with shape [H, W, 3] and nonempty dimensions"
            )

        shape = rgb.shape[:2]

        if self._shape is not None and shape != self._shape:
            raise ValueError("Frame resolution changed within a stream")

        transform = (
            self._transform
            if self._transform is not None
            else make_transform(*shape, self._input_size)
        )

        pixels = transform(
            {"image": rgb.astype(np.float32) / 255.0}
        )["image"]

        image = torch.from_numpy(pixels)[None, None].to(self._device)

        with torch.autocast(
            self._device.type,
            enabled=not self._fp32,
        ):
            features = self._model.forward_features(image)

        # Build the descriptor for the current frame.
        current = None

        if (
            self._cut_policy is not None
            and self._cut_policy.requires_descriptor
        ):


            current = describe_patches(
    features[-1],
    image.shape[-2] // 14,
    image.shape[-1] // 14,
)

        index = self._next_frame
        reset = None

        # Ask the cut policy whether the current frame starts a new scene.
        if self._cache and self._cut_policy is not None:
            reset = self._cut_policy.decide(
                index,
                current,
                self.history(),
            )

            if reset is not None and (
                not isinstance(reset, ResetRequest)
                or not isinstance(reset.reason, str)
                or not reset.reason.strip()
            ):
                raise ValueError(
                    "A cut policy must return None or a ResetRequest with a reason"
                )

        # A reset discards the old temporal context before prediction.
        previous = self._cache if reset is None else ()

        selected = previous[:2] + previous[-RECENT_FRAMES:]

        context = None

        if selected:
            context = [
                torch.cat(layer, dim=1)
                for layer in zip(
                    *(entry.states for entry in selected),
                    strict=True,
                )
            ]

        with torch.autocast(
            self._device.type,
            enabled=not self._fp32,
        ):
            depth, states = self._model.forward_depth(
                features,
                image.shape,
                cached_hidden_state_list=context,
            )

        if depth.ndim != 4 or depth.shape[:2] != (1, 1):
            raise ValueError(
                "Expected depth for one batch and one current frame"
            )

        depth = F.interpolate(
            depth.to(image.dtype),
            size=shape,
            mode="bilinear",
            align_corners=True,
        )

        raw = depth[0, 0].cpu().numpy()

        if not np.isfinite(raw).all():
            raise ValueError("VDA returned non-finite inverse depth")

        states = tuple(states)

        if not states or any(
            tensor.ndim != 3 or tensor.shape[1] != 1
            for tensor in states
        ):
            raise ValueError(
                "Each new temporal state must have shape "
                "[spatial sites, 1, channels]"
            )

        # Commit only after a successful prediction.
        entry = _CacheEntry(
            HistoryFrame(index, current),
            states,
        )

        if not previous:
            self._cache = (entry,) * WINDOW_LENGTH

        elif len(previous) == CACHE_CAPACITY:
            self._cache = previous[:1] + previous[2:] + (entry,)

        else:
            self._cache = previous + (entry,)

        if reset is not None:
            self._generation += 1
            self._shot_start = index

        self._next_frame += 1
        self._shape = shape
        self._transform = transform

        return FrameResult(
            index,
            self._generation,
            index - self._shot_start,
            raw,
            tuple(e.frame.frame_index for e in selected),
            tuple(e.frame.frame_index for e in self._cache),
            reset,
        )
