"""
FP8 Quantization engine using NVIDIA Model Optimizer (ModelOpt).
Supports both PyTorch and ONNX QDQ post-training quantization flows.
"""

from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn
from rich.console import Console

from .model import verify_sha256_sidecar, write_sha256_sidecar

console = Console()


def check_cuda_fp8_support() -> bool:
    """Verifies whether the current GPU supports native FP8 hardware acceleration."""
    if not torch.cuda.is_available():
        console.print("[red]CUDA is not available. An NVIDIA GPU is required.[/red]")
        return False

    device_name = torch.cuda.get_device_name(0)
    cap_major, cap_minor = torch.cuda.get_device_capability(0)
    compute_cap = cap_major + cap_minor / 10.0

    console.print(f"[green]Detected GPU:[/green] {device_name} (Compute Capability: {compute_cap:.1f})")

    if compute_cap >= 8.9:
        console.print("[bold green]Hardware Check Passed:[/bold green] Native 4th Gen Tensor Core FP8 acceleration supported!")
        return True

    console.print(
        f"[yellow]Warning:[/yellow] GPU Compute Capability {compute_cap:.1f} < 8.9. "
        "FP8 can be simulated/emulated, but peak hardware speedup requires Ada/Hopper/Blackwell architecture."
    )
    return False


def quantize_model_fp8(
    model: nn.Module,
    calibration_forward_fn: Callable[[nn.Module], None],
    config_name: str = "FP8_DEFAULT_CFG",
) -> nn.Module:
    """Quantizes a PyTorch Vision model to FP8 using NVIDIA ModelOpt."""
    try:
        import modelopt.torch.quantization as mtq
    except ImportError:
        console.print("[red]Error: 'nvidia-modelopt' is not installed.[/red]")
        console.print("Please install it with: [cyan]pip install --extra-index-url https://pypi.nvidia.com nvidia-modelopt[torch][/cyan]")
        raise

    console.print(f"[bold cyan]Starting PyTorch FP8 Post-Training Quantization (Preset: {config_name})...[/bold cyan]")

    cfg = getattr(mtq, config_name) if hasattr(mtq, config_name) else mtq.FP8_DEFAULT_CFG

    model.eval()
    quantized_model = mtq.quantize(model, cfg, forward_loop=calibration_forward_fn)

    num_quantizers = sum(
        1
        for name, module in quantized_model.named_modules()
        if "quantizer" in name.lower() or "quant" in module.__class__.__name__.lower()
    )

    console.print(f"[bold green]Quantization Complete![/bold green] Total FP8 quantization layers active: {num_quantizers}")
    return quantized_model


def quantize_onnx_fp8(
    onnx_path: Union[str, Path],
    output_path: Union[str, Path],
    calibration_data: Optional[Dict[str, np.ndarray]] = None,
    calibration_data_reader=None,
    calibration_method: str = "max",
    op_types_to_quantize: Optional[List[str]] = None,
    calibration_eps: Optional[List[str]] = None,
    high_precision_dtype: str = "fp16",
    use_external_data_format: bool = False,
) -> Path:
    """
    Quantizes an ONNX model to FP8 QDQ using NVIDIA ModelOpt ONNX quantization
    and real calibrated image tensors.
    """
    import gc
    import shutil
    import tempfile
    import onnx
    from modelopt.onnx.quantization import quantize as onnx_quantize

    onnx_path = Path(onnx_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not onnx_path.exists():
        raise FileNotFoundError(f"Input ONNX model not found: {onnx_path}")
    if calibration_data is None and calibration_data_reader is None:
        raise ValueError("Either calibration_data or calibration_data_reader must be provided.")

    if verify_sha256_sidecar(onnx_path):
        console.print(f"[green]Verified SHA-256 integrity of {onnx_path.name}[/green]")

    op_types = op_types_to_quantize or ["MatMul", "Gemm", "Conv", "Add"]
    eps_attempts = [calibration_eps] if calibration_eps else [["cuda:0", "cpu"], ["cpu"]]

    console.print(
        f"[bold cyan]Starting ONNX FP8 PTQ ({calibration_method}) on {onnx_path.name}...[/bold cyan]"
    )

    last_err: Optional[Exception] = None
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_onnx = Path(tmp_dir) / onnx_path.name
        shutil.copy2(onnx_path, tmp_onnx)
        data_sidecar = Path(f"{onnx_path}.data")
        if data_sidecar.exists():
            shutil.copy2(data_sidecar, Path(tmp_dir) / data_sidecar.name)

        for eps in eps_attempts:
            try:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                console.print(f"[cyan]Calibrating with execution providers: {eps}...[/cyan]")
                if calibration_data_reader is not None and hasattr(calibration_data_reader, "rewind"):
                    calibration_data_reader.rewind()
                q_kwargs = dict(
                    onnx_path=str(tmp_onnx),
                    quantize_mode="fp8",
                    calibration_method=calibration_method,
                    calibration_eps=eps,
                    op_types_to_quantize=op_types,
                    output_path=str(output_path),
                    use_external_data_format=use_external_data_format,
                    high_precision_dtype=high_precision_dtype,
                )
                if calibration_data_reader is not None:
                    q_kwargs["calibration_data_reader"] = calibration_data_reader
                else:
                    q_kwargs["calibration_data"] = calibration_data
                onnx_quantize(**q_kwargs)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                console.print(f"[yellow]Calibration with {eps} failed ({exc}); trying fallback...[/yellow]")

    if last_err is not None:
        raise last_err

    if not output_path.exists():
        raise RuntimeError(f"ModelOpt did not produce expected ONNX output at {output_path}")

    q_model = onnx.load(str(output_path), load_external_data=False)
    qdq_count = sum(
        1 for node in q_model.graph.node if node.op_type in ("QuantizeLinear", "DequantizeLinear")
    )
    size_mb = output_path.stat().st_size / (1024 * 1024)
    data_sidecar = Path(f"{output_path}.data")
    if data_sidecar.exists():
        size_mb += data_sidecar.stat().st_size / (1024 * 1024)

    console.print(
        f"[bold green]ONNX FP8 Quantization Complete:[/bold green] {output_path} "
        f"({size_mb:.2f} MB, {len(q_model.graph.node)} nodes, {qdq_count} QDQ nodes)"
    )
    write_sha256_sidecar(output_path)
    return output_path
