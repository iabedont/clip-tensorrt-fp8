"""
Calibration and evaluation dataset loaders for NVIDIA ModelOpt PTQ and CLIP evaluation.
"""

from pathlib import Path
from typing import Dict, Generator, List, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image
from rich.console import Console
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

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

    def __init__(
        self,
        folder_path: Union[str, Path],
        transform=None,
        max_samples: int = 512,
        image_size: int = 224,
        seed: int = 42,
    ):
        self.folder_path = Path(folder_path)
        self.image_size = image_size
        self.transform = transform or get_clip_transform(image_size)

        if not self.folder_path.exists():
            raise FileNotFoundError(f"Calibration directory does not exist: {self.folder_path}")

        self.image_paths = sorted(
            p for p in self.folder_path.rglob("*")
            if p.is_file() and p.suffix.lower() in self.SUPPORTED_EXTS
        )

        if not self.image_paths:
            raise ValueError(f"No valid image files found in {self.folder_path}")

        if len(self.image_paths) > max_samples:
            rng = np.random.RandomState(seed)
            indices = rng.choice(len(self.image_paths), size=max_samples, replace=False)
            self.image_paths = [self.image_paths[i] for i in sorted(indices)]

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img_path = self.image_paths[idx]
        try:
            with Image.open(img_path) as img:
                img = img.convert("RGB")
                return self.transform(img)
        except Exception as e:
            console.print(f"[yellow]Warning: Error reading image {img_path}: {e}. Using fallback.[/yellow]")
            return torch.zeros((3, self.image_size, self.image_size), dtype=torch.float32)


def get_calibration_dataloader(
    dataset_type: str = "cifar100",
    custom_dir: Optional[str] = None,
    num_samples: int = 256,
    batch_size: int = 32,
    seed: int = 42,
    data_dir: str = "./data",
    image_size: int = 224,
) -> DataLoader:
    """
    Builds a reproducible calibration DataLoader from real representative images.
    """
    transform = get_clip_transform(image_size=image_size)
    torch.manual_seed(seed)
    np.random.seed(seed)

    if dataset_type.lower() == "cifar100":
        console.print(f"[cyan]Loading CIFAR-100 calibration slice ({num_samples} samples)...[/cyan]")
        dataset = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=transform)
        indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:num_samples]
        subset = Subset(dataset, indices.tolist())
        return DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0)

    if dataset_type.lower() == "custom":
        if not custom_dir:
            raise ValueError("custom_dir must be specified when dataset_type='custom'")
        console.print(
            f"[cyan]Loading custom calibration dataset from {custom_dir} (up to {num_samples} samples)...[/cyan]"
        )
        dataset = ImageFolderCalibrationDataset(
            custom_dir,
            transform=transform,
            max_samples=num_samples,
            image_size=image_size,
            seed=seed,
        )
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    raise ValueError(f"Unsupported dataset_type: {dataset_type}. Choose 'cifar100' or 'custom'.")


def calibration_loop(loader: DataLoader, device: torch.device) -> Generator[torch.Tensor, None, None]:
    """Generates calibration tensors on the target device."""
    for batch in loader:
        images = batch[0] if isinstance(batch, (tuple, list)) else batch
        yield images.to(device)


def get_calibration_numpy(
    loader: DataLoader,
    dtype: np.dtype = np.float16,
    input_name: str = "pixel_values",
) -> Dict[str, np.ndarray]:
    """Collects preprocessed calibration batches into a numpy dict for ModelOpt ONNX PTQ."""
    batches: List[np.ndarray] = []
    for batch in loader:
        images = batch[0] if isinstance(batch, (tuple, list)) else batch
        batches.append(images.detach().cpu().numpy().astype(dtype))
    if not batches:
        raise ValueError("Calibration dataloader yielded zero batches.")
    return {input_name: np.concatenate(batches, axis=0)}


def get_cifar100_test_dataloader(
    data_dir: str = "./data",
    batch_size: int = 32,
    image_size: int = 224,
    max_samples: Optional[int] = None,
    seed: int = 42,
) -> Tuple[DataLoader, List[str]]:
    """Returns deterministic CIFAR-100 test DataLoader and class names."""
    transform = get_clip_transform(image_size=image_size)
    dataset = datasets.CIFAR100(root=data_dir, train=False, download=True, transform=transform)
    classes = list(dataset.classes)

    eval_dataset: Dataset = dataset
    if max_samples is not None and max_samples < len(dataset):
        indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[:max_samples]
        eval_dataset = Subset(dataset, indices.tolist())

    loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    return loader, classes


try:
    from onnxruntime.quantization.calibrate import CalibrationDataReader as _ORTCalibrationDataReader
except ImportError:
    _ORTCalibrationDataReader = object


class BatchedCalibrationDataReader(_ORTCalibrationDataReader):
    """Batched CalibrationDataReader wrapping a PyTorch DataLoader for ModelOpt ONNX PTQ."""

    def __init__(
        self,
        loader: DataLoader,
        dtype: np.dtype = np.float16,
        input_name: str = "pixel_values",
    ):
        self.loader = loader
        self.dtype = dtype
        self.input_name = input_name
        self._iterator = iter(self.loader)
        self._first_batch: Optional[Dict[str, np.ndarray]] = None

    def _to_input_dict(self, batch) -> Dict[str, np.ndarray]:
        images = batch[0] if isinstance(batch, (tuple, list)) else batch
        return {self.input_name: images.detach().cpu().numpy().astype(self.dtype)}

    def get_first(self) -> Dict[str, np.ndarray]:
        """Returns the first calibration batch without advancing the iterator."""
        if self._first_batch is None:
            first_batch = next(iter(self.loader))
            self._first_batch = self._to_input_dict(first_batch)
        return self._first_batch

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        try:
            batch = next(self._iterator)
        except StopIteration:
            return None
        out = self._to_input_dict(batch)
        if self._first_batch is None:
            self._first_batch = out
        return out

    def rewind(self) -> None:
        self._iterator = iter(self.loader)
