"""Matching descriptors from the last DINO patch output already used by VDA."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True, eq=False)
class FrameDescriptor:
    regional: torch.Tensor       # [16, C], row-major cells
    global_vector: torch.Tensor  # [C]


def describe_patches(patches: torch.Tensor, patch_h: int, patch_w: int) -> FrameDescriptor:
    """Pool [1, H*W, C] patches in float32 on the encoder device. Excludes CLS."""
    if (patch_h < 1 or patch_w < 1 or patches.ndim != 3
            or patches.shape[:2] != (1, patch_h * patch_w) or patches.shape[2] < 1):
        raise ValueError("Expected one row-major patch lattice with shape [1, H*W, C]")
    lattice = patches[0].to(torch.float32).reshape(patch_h, patch_w, -1).permute(2, 0, 1)
    cells = F.adaptive_avg_pool2d(lattice, (4, 4)).flatten(1).T
    return FrameDescriptor(
        F.normalize(cells, dim=-1, eps=1e-12),
        F.normalize(lattice.mean(dim=(1, 2)), dim=0, eps=1e-12),
    )


def local_similarity(left: FrameDescriptor, right: FrameDescriptor) -> torch.Tensor:
    """Cosines at corresponding cells, using the midpoint median for 16 scores."""
    ordered = (left.regional * right.regional).sum(dim=-1).sort().values
    return (ordered[7] + ordered[8]) * 0.5


def global_similarity(left: FrameDescriptor, right: FrameDescriptor) -> torch.Tensor:
    return torch.dot(left.global_vector, right.global_vector)
