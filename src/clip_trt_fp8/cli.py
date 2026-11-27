"""
Command-Line Interface for clip-tensorrt-fp8.
Provides easy, reproducible workflows for the open source community.
"""

import sys
from pathlib import Path
import click
from rich.console import Console
from rich.panel import Panel

from .quantizer import check_cuda_fp8_support
from .calibration import get_calibration_dataloader
from .benchmark import compare_engines, benchmark_gpu_latency, TensorRTInferenceRunner

console = Console()

@click.group()
@click.version_option()
def main():
    """CLI toolkit for Quantizing and Benchmarking CLIP in FP8 with NVIDIA ModelOpt and TensorRT."""
    pass


@main.command()
def check_gpu():
    """Verify NVIDIA GPU capabilities and FP8 Tensor Core support."""
    console.print(Panel("[bold green]Checking NVIDIA Hardware Compatibility[/bold green]"))
    check_cuda_fp8_support()


@main.command()
@click.option("--model-name", default="openai/clip-vit-large-patch14", help="Hugging Face model ID")
@click.option("--dataset", type=click.Choice(["cifar100", "custom"]), default="cifar100", help="Calibration dataset source")
@click.option("--custom-dir", type=click.Path(exists=True), default=None, help="Directory for custom calibration images")
@click.option("--samples", default=256, help="Number of calibration samples")
@click.option("--output-dir", default="./output", help="Directory to save artifacts")
def quantize(model_name, dataset, custom_dir, samples, output_dir):
    """Run FP8 Post-Training Quantization on CLIP Vision encoder."""
    import torch
    from transformers import CLIPVisionModelWithProjection
    from .quantizer import quantize_model_fp8
    from .calibration import calibration_loop

    console.print(Panel(f"[bold cyan]Quantizing {model_name} to FP8[/bold cyan]"))
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    console.print(f"Loading base model from Hugging Face: {model_name}...")
    model = CLIPVisionModelWithProjection.from_pretrained(model_name).to(device)
    
    loader = get_calibration_dataloader(dataset_type=dataset, custom_dir=custom_dir, num_samples=samples)
    
    def forward_loop(m):
        with torch.no_grad():
            for batch in calibration_loop(loader, device):
                m(batch)
                
    quantized_model = quantize_model_fp8(model, forward_loop)
    
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_path = out_dir / "clip_vision_fp8_modelopt.pt"
    torch.save(quantized_model.state_dict(), save_path)
    console.print(f"[bold green]Saved quantized checkpoint to:[/bold green] {save_path}")


@main.command()
@click.option("--fp16-engine", required=True, type=click.Path(exists=True), help="Path to compiled FP16 TensorRT engine")
@click.option("--fp8-engine", required=True, type=click.Path(exists=True), help="Path to compiled FP8 TensorRT engine")
@click.option("--batches", default="1,8,16,32,64", help="Comma-separated batch sizes to benchmark")
def benchmark(fp16_engine, fp8_engine, batches):
    """Benchmark FP16 vs FP8 TensorRT engines with pure CUDA Events timing."""
    batch_list = [int(b.strip()) for b in batches.split(",") if b.strip()]
    console.print(Panel("[bold green]Benchmarking TensorRT Engines with Hardware CUDA Events[/bold green]"))
    compare_engines(fp16_engine, fp8_engine, batch_sizes=batch_list)


if __name__ == "__main__":
    main()
