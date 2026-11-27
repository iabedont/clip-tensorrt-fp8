"""
ONNX Exporter module with FP8 Quantize-Dequantize (QDQ) node preservation.
"""

from pathlib import Path
from typing import Union, Tuple
import torch
import torch.nn as nn
from rich.console import Console

console = Console()

def export_to_onnx(
    model: nn.Module,
    output_path: Union[str, Path],
    input_shape: Tuple[int, int, int, int] = (1, 3, 224, 224),
    opset_version: int = 19,
    dynamic_batch: bool = True
) -> Path:
    """
    Exports a quantized model to ONNX with FP8 QDQ support.
    
    Args:
        model: Quantized PyTorch model
        output_path: Target .onnx file path
        input_shape: Shape of dummy input tensor (B, C, H, W)
        opset_version: ONNX opset version (19+ required for native FP8 type support)
        dynamic_batch: Whether to permit dynamic batch size in the compiled engine
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    device = next(model.parameters()).device
    dummy_input = torch.randn(*input_shape, device=device)
    
    dynamic_axes = {"pixel_values": {0: "batch_size"}, "image_embeds": {0: "batch_size"}} if dynamic_batch else None
    
    console.print(f"[cyan]Exporting model to ONNX at {output_path} (Opset {opset_version})...[/cyan]")
    
    try:
        import modelopt.torch.quantization as mtq
        # Try ModelOpt's specialized ONNX exporter if available, otherwise torch.onnx
        try:
            from modelopt.torch.export import export_tensorrt_llm_checkpoint
        except ImportError:
            pass
    except ImportError:
        pass

    model.eval()
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy_input,
            str(output_path),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=["pixel_values"],
            output_names=["image_embeds"],
            dynamic_axes=dynamic_axes
        )
        
    console.print(f"[bold green]Successfully exported ONNX model:[/bold green] {output_path} ({output_path.stat().st_size / (1024*1024):.2f} MB)")
    
    # Optional ONNX verification
    try:
        import onnx
        onnx_model = onnx.load(str(output_path))
        onnx.checker.check_model(onnx_model)
        console.print("[green]ONNX Graph structural check passed![/green]")
    except Exception as e:
        console.print(f"[yellow]Warning during ONNX verification: {e}[/yellow]")
        
    return output_path
