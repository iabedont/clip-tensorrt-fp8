"""
Safe model loading and SHA-256 artifact integrity verification utilities.
"""

import hashlib
from pathlib import Path
from typing import Optional, Union

import torch
import torch.nn as nn
from rich.console import Console

console = Console()


class CLIPVisionWrapper(nn.Module):
    """Wraps CLIPVisionModelWithProjection to return only image_embeds [B, D]."""

    def __init__(self, vision_model: nn.Module):
        super().__init__()
        self.vision_model = vision_model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.vision_model(pixel_values=pixel_values).image_embeds


def load_clip_vision_model(
    model_name: str = "openai/clip-vit-large-patch14",
    revision: Optional[str] = None,
    dtype: torch.dtype = torch.float16,
    device: str = "cuda",
) -> CLIPVisionWrapper:
    """Safely loads CLIPVisionModelWithProjection without executing remote code."""
    from transformers import CLIPVisionModelWithProjection

    kwargs = {
        "revision": revision,
        "trust_remote_code": False,
    }
    try:
        vision_model = CLIPVisionModelWithProjection.from_pretrained(
            model_name, dtype=dtype, **kwargs
        )
    except TypeError:
        vision_model = CLIPVisionModelWithProjection.from_pretrained(
            model_name, torch_dtype=dtype, **kwargs
        )

    wrapper = CLIPVisionWrapper(vision_model).eval().to(device)
    return wrapper


def compute_sha256(file_path: Union[str, Path], chunk_size: int = 1024 * 1024) -> str:
    """Computes streaming SHA-256 digest of a file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found for SHA-256 computation: {path}")

    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def write_sha256_sidecar(file_path: Union[str, Path]) -> Path:
    """Writes a '<file>.sha256' sidecar file and returns its path."""
    path = Path(file_path)
    digest = compute_sha256(path)
    sidecar = Path(f"{path}.sha256")
    sidecar.write_text(f"{digest}  {path.name}\n", encoding="utf-8")
    return sidecar


def verify_sha256_sidecar(file_path: Union[str, Path]) -> bool:
    """
    Verifies a file against its '<file>.sha256' sidecar if present.

    Returns True if verified, False if no sidecar exists.
    Raises ValueError on digest mismatch.
    """
    path = Path(file_path)
    sidecar = Path(f"{path}.sha256")
    if not sidecar.exists():
        return False

    expected_line = sidecar.read_text(encoding="utf-8").strip()
    if not expected_line:
        raise ValueError(f"Empty SHA-256 sidecar file: {sidecar}")

    expected_digest = expected_line.split()[0].lower()
    actual_digest = compute_sha256(path).lower()
    if actual_digest != expected_digest:
        raise ValueError(
            f"SHA-256 integrity check failed for {path}: "
            f"expected {expected_digest}, got {actual_digest}"
        )
    return True
