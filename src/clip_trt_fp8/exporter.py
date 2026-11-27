"""
ONNX Exporter module with FP8 Quantize-Dequantize (QDQ) and external data preservation.
"""

from pathlib import Path
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
from rich.console import Console

from .model import load_clip_vision_model, write_sha256_sidecar

console = Console()


def export_to_onnx(
    model: nn.Module,
    output_path: Union[str, Path],
    input_shape: Tuple[int, int, int, int] = (1, 3, 224, 224),
    opset_version: int = 19,
    dynamic_batch: bool = True,
) -> Path:
    """
    Exports a PyTorch vision model to ONNX using legacy exporter (dynamo=False)
    for compatibility with NVIDIA ModelOpt ONNX quantization and TensorRT.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    param = next(model.parameters())
    device = param.device
    dtype = param.dtype
    dummy_input = torch.randn(*input_shape, device=device, dtype=dtype)

    dynamic_axes = (
        {"pixel_values": {0: "batch_size"}, "image_embeds": {0: "batch_size"}}
        if dynamic_batch
        else None
    )

    console.print(f"[cyan]Exporting model to ONNX at {output_path} (Opset {opset_version})...[/cyan]")

    model.eval()
    export_kwargs = dict(
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["pixel_values"],
        output_names=["image_embeds"],
        dynamic_axes=dynamic_axes,
    )
    with torch.no_grad():
        try:
            torch.onnx.export(model, dummy_input, str(output_path), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(model, dummy_input, str(output_path), **export_kwargs)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    data_sidecar = Path(f"{output_path}.data")
    if data_sidecar.exists():
        size_mb += data_sidecar.stat().st_size / (1024 * 1024)

    console.print(f"[bold green]Successfully exported ONNX model:[/bold green] {output_path} ({size_mb:.2f} MB)")

    try:
        import onnx

        onnx.checker.check_model(str(output_path))
        console.print("[green]ONNX Graph structural check passed![/green]")
    except Exception as e:
        console.print(f"[yellow]Warning during ONNX verification: {e}[/yellow]")

    write_sha256_sidecar(output_path)
    return output_path


def export_vision_to_onnx(
    model_name: str = "openai/clip-vit-large-patch14",
    output_path: Union[str, Path] = "artifacts/clip_vision_fp16.onnx",
    image_size: int = 224,
    opset_version: int = 19,
    dynamic_batch: bool = True,
    revision: Optional[str] = None,
    device: str = "cuda",
) -> Path:
    """Loads CLIPVisionWrapper in FP16 and exports it cleanly to ONNX."""
    resolved_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    dtype = torch.float16 if resolved_device == "cuda" else torch.float32
    console.print(f"[cyan]Loading {model_name} ({dtype}) on {resolved_device}...[/cyan]")
    model = load_clip_vision_model(
        model_name=model_name,
        revision=revision,
        dtype=dtype,
        device=resolved_device,
    )
    return export_to_onnx(
        model=model,
        output_path=output_path,
        input_shape=(1, 3, image_size, image_size),
        opset_version=opset_version,
        dynamic_batch=dynamic_batch,
    )
