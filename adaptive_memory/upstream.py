"""Load the official relative VDA-S and use its own image transforms."""

import json
from pathlib import Path
import subprocess
import sys

import cv2
import torch
from torchvision.transforms import Compose

from experiments.parallel.common.prepare_assets import file_sha256


ROOT = Path(__file__).resolve().parents[1]
ASSET_PROTOCOL = ROOT / "experiments/parallel/common/protocol.json"


def make_transform(height: int, width: int, input_size: int):
    from video_depth_anything.util.transform import NormalizeImage, PrepareForNet, Resize

    ratio = max(height, width) / min(height, width)
    if ratio > 1.78:
        input_size = round(int(input_size * 1.777 / ratio) / 14) * 14
    if input_size < 1:
        raise ValueError("Aspect ratio and input size produce an empty VDA patch grid")
    return Compose([
        Resize(width=input_size, height=input_size, resize_target=False, keep_aspect_ratio=True,
               ensure_multiple_of=14, resize_method="lower_bound", image_interpolation_method=cv2.INTER_CUBIC),
        NormalizeImage(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        PrepareForNet(),
    ])


def load_model_factory(upstream: Path, device: str):
    """Verify the checkout and weights once. Each factory call starts a fresh model."""
    upstream = Path(upstream).resolve()
    if not (upstream / ".git").exists():
        raise FileNotFoundError(f"Missing official Git checkout at {upstream}")
    protocol = json.loads(ASSET_PROTOCOL.read_text(encoding="utf-8"))
    git = ["git", "-C", str(upstream)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    if revision != protocol["upstream_commit"]:
        raise ValueError(f"Expected official revision {protocol['upstream_commit']}, found {revision}")
    subprocess.run([*git, "diff", "--quiet", "HEAD", "--"], check=True)
    weight = upstream / "checkpoints/video_depth_anything_vits.pth"
    digest = file_sha256(weight)
    if digest != protocol["checkpoint_sha256"]:
        raise ValueError(f"Unexpected SHA-256 for {weight.name}: {digest}")

    sys.path.insert(0, str(upstream))
    from video_depth_anything import video_depth_stream

    if Path(video_depth_stream.__file__).resolve() != upstream / "video_depth_anything/video_depth_stream.py":
        raise RuntimeError("A different VDA checkout is already imported in this Python process")
    weights = torch.load(weight, map_location="cpu", weights_only=True)

    def create():
        model = video_depth_stream.VideoDepthAnything(encoder="vits", features=64, out_channels=[48, 96, 192, 384])
        model.load_state_dict(weights, strict=True)
        return model.requires_grad_(False).to(device).eval()

    return create, {"upstream_commit": revision, "checkpoint": weight.name, "checkpoint_sha256": digest}
