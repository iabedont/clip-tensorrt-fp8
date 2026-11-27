"""
FP8 Quantization engine using NVIDIA Model Optimizer (ModelOpt).
Provides post-training quantization for Vision Transformer models (CLIP-ViT).
"""

import sys
from typing import Optional, Callable
import torch
import torch.nn as nn
from rich.console import Console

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
    
    # Ada Lovelace (8.9), Hopper (9.0), Blackwell (10.0+)
    if compute_cap >= 8.9:
        console.print("[bold green]Hardware Check Passed:[/bold green] Native 4th Gen Tensor Core FP8 acceleration supported!")
        return True
    else:
        console.print(f"[yellow]Warning:[/yellow] GPU Compute Capability {compute_cap:.1f} < 8.9. FP8 can be simulated/emulated, but peak hardware speedup requires Ada/Hopper/Blackwell architecture.")
        return False


def quantize_model_fp8(
    model: nn.Module,
    calibration_forward_fn: Callable[[nn.Module], None],
    config_name: str = "FP8_DEFAULT_CFG"
) -> nn.Module:
    """
    Quantizes a PyTorch Vision model to FP8 using NVIDIA ModelOpt.
    
    Args:
        model: Target PyTorch nn.Module (e.g. CLIPVisionModelWithProjection)
        calibration_forward_fn: Callable that accepts `model` and passes calibration data through it.
        config_name: ModelOpt configuration preset ('FP8_DEFAULT_CFG' or custom dictionary).
        
    Returns:
        Quantized PyTorch model with inserted FP8 QDQ layers.
    """
    try:
        import modelopt.torch.quantization as mtq
    except ImportError:
        console.print("[red]Error: 'nvidia-modelopt' is not installed.[/red]")
        console.print("Please install it with: [cyan]pip install --extra-index-url https://pypi.nvidia.com nvidia-modelopt[torch][/cyan]")
        raise

    console.print(f"[bold cyan]Starting FP8 Post-Training Quantization (Preset: {config_name})...[/bold cyan]")
    
    # Resolve ModelOpt config
    if hasattr(mtq, config_name):
        cfg = getattr(mtq, config_name)
    else:
        cfg = mtq.FP8_DEFAULT_CFG

    # Step 1: Quantize and insert calibration hooks
    model.eval()
    quantized_model = mtq.quantize(model, cfg, forward_loop=calibration_forward_fn)
    
    # Count inserted quantizers
    num_quantizers = 0
    for name, module in quantized_model.named_modules():
        if "quantizer" in name.lower() or "quant" in module.__class__.__name__.lower():
            num_quantizers += 1

    console.print(f"[bold green]Quantization Complete![/bold green] Total FP8 quantization layers active: {num_quantizers}")
    return quantized_model
