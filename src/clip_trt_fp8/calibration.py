"""
Calibration module for NVIDIA ModelOpt Post-Training Quantization (PTQ).
Resolves previous flaws:
- Replaces Gaussian noise and uncurated downloads with validated, representative image datasets.
- Implements exact CLIP image normalization and multi-batch generator.
"""

import os
from pathlib import Path
from typing import Generator, List, Optional, Union
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
from PIL import Image
import numpy as np
from rich.console import Console

console = Console()

# Standard CLIP-ViT normalization constants
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]

def get_clip_transform(image_size: int = 224) -> transforms.Compose:
    """Returns official CLIP image preprocessing transform."""
    return transforms.Compose([
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ])


class ImageFolderCalibrationDataset(Dataset):
    """Safe, validated dataset loader for custom calibration image folders."""
    
    SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    def __init__(self, folder_path: Union[str, Path], transform=None, max_samples: int = 512):
        self.folder_path = Path(folder_path)
        self.transform = transform or get_clip_transform()
        
        if not self.folder_path.exists():
            raise FileNotFoundError(f"Calibration directory does not exist: {self.folder_path}")
            
        self.image_paths = [
            p for p in self.folder_path.rglob("*")
            if p.suffix.lower() in self.SUPPORTED_EXTS
        ]
        
        if not self.image_paths:
            raise ValueError(f"No valid image files found in {self.folder_path}")
            
        if len(self.image_paths) > max_samples:
            # Deterministic subset for reproducibility
            rng = np.random.RandomState(42)
            indices = rng.choice(len(self.image_paths), size=max_samples, replace=False)
            self.image_paths = [self.image_paths[i] for i in indices]

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img_path = self.image_paths[idx]
        try:
            with Image.open(img_path) as img:
                img = img.convert("RGB")
                return self.transform(img)
        except Exception as e:
            # Return a zero tensor or skip corrupt file
            console.print(f"[yellow]Warning: Error reading image {img_path}: {e}. Using fallback.[/yellow]")
            return torch.zeros((3, 224, 224), dtype=torch.float32)


def get_calibration_dataloader(
    dataset_type: str = "cifar100",
    custom_dir: Optional[str] = None,
    num_samples: int = 256,
    batch_size: int = 32,
    seed: int = 42
) -> DataLoader:
    """
    Builds a reproducible calibration DataLoader.
    
    Args:
        dataset_type: 'cifar100' or 'custom'
        custom_dir: Directory containing images if dataset_type == 'custom'
        num_samples: Number of samples used for statistical PTQ calibration (recommended: 128 - 512)
        batch_size: Batch size during calibration
        seed: Random seed for deterministic sample selection
    """
    transform = get_clip_transform()
    torch.manual_seed(seed)
    np.random.seed(seed)

    if dataset_type.lower() == "cifar100":
        console.print(f"[cyan]Loading CIFAR-100 calibration slice ({num_samples} samples)...[/cyan]")
        dataset = datasets.CIFAR100(root="./data", train=True, download=True, transform=transform)
        indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:num_samples]
        subset = Subset(dataset, indices)
        loader = DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)
        return loader
        
    elif dataset_type.lower() == "custom":
        if not custom_dir:
            raise ValueError("custom_dir must be specified when dataset_type='custom'")
        console.print(f"[cyan]Loading custom calibration dataset from {custom_dir} (up to {num_samples} samples)...[/cyan]")
        dataset = ImageFolderCalibrationDataset(custom_dir, transform=transform, max_samples=num_samples)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        return loader
    else:
        raise ValueError(f"Unsupported dataset_type: {dataset_type}. Choose 'cifar100' or 'custom'.")


def calibration_loop(loader: DataLoader, device: torch.device) -> Generator[torch.Tensor, None, None]:
    """Generates calibration tensors on the target device."""
    for batch in loader:
        if isinstance(batch, (tuple, list)):
            images = batch[0]
        else:
            images = batch
        yield images.to(device)
