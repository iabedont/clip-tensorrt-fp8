"""
Command-Line Interface for clip-tensorrt-fp8.
Provides end-to-end reproducible workflows for quantization, engine compilation,
CUDA Event benchmarking, CIFAR-100 zero-shot evaluation, and visualization.
"""

import gc
import json
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel

from .benchmark import compare_engines, evaluate_zero_shot_cifar100
from .builder import build_tensorrt_engine
from .calibration import (
    BatchedCalibrationDataReader,
    calibration_loop,
    get_calibration_dataloader,
)
from .exporter import export_vision_to_onnx
from .quantizer import check_cuda_fp8_support, quantize_model_fp8, quantize_onnx_fp8
from .visualizer import generate_charts

console = Console()


@click.group()
@click.version_option()
def main():
    """CLI toolkit for Quantizing and Benchmarking CLIP in FP8 with NVIDIA ModelOpt and TensorRT."""


@main.command("check-gpu")
def check_gpu():
    """Verify NVIDIA GPU capabilities and FP8 Tensor Core support."""
    console.print(Panel("[bold green]Checking NVIDIA Hardware Compatibility[/bold green]"))
    check_cuda_fp8_support()


@main.command("export")
@click.option("--model-name", default="openai/clip-vit-large-patch14", help="Hugging Face CLIP model ID")
@click.option("--output", default="./artifacts/clip_vision_fp16.onnx", help="Output ONNX file path")
@click.option("--opset", default=19, type=int, help="ONNX opset version")
@click.option("--image-size", default=224, type=int, help="Input image resolution")
@click.option("--revision", default=None, help="Optional pinned Hugging Face revision/commit")
def export_cmd(model_name, output, opset, image_size, revision):
    """Export CLIP Vision Encoder (with projection) to FP16 ONNX."""
    console.print(Panel(f"[bold cyan]Exporting {model_name} to ONNX[/bold cyan]"))
    export_vision_to_onnx(
        model_name=model_name,
        output_path=output,
        image_size=image_size,
        opset_version=opset,
        revision=revision,
    )


@main.command("quantize")
@click.option("--backend", type=click.Choice(["onnx", "torch"]), default="onnx", help="Quantization backend")
@click.option("--onnx-path", default="./artifacts/clip_vision_fp16.onnx", help="Input FP16 ONNX (for onnx backend)")
@click.option("--model-name", default="openai/clip-vit-large-patch14", help="Hugging Face model ID (for torch backend)")
@click.option("--dataset", type=click.Choice(["cifar100", "custom"]), default="cifar100", help="Calibration dataset source")
@click.option("--custom-dir", type=click.Path(exists=True), default=None, help="Directory for custom calibration images")
@click.option("--samples", default=128, type=int, help="Number of calibration samples")
@click.option("--batch-size", default=4, type=int, help="Calibration batch size (4 recommended for 6 GB VRAM)")
@click.option("--method", type=click.Choice(["max", "entropy"]), default="max", help="Calibration algorithm (max recommended for FP8)")
@click.option("--output-dir", default="./artifacts", help="Directory to save quantized artifacts")
@click.option("--data-dir", default="./data", help="Dataset cache directory")
@click.option("--seed", default=42, type=int, help="Deterministic random seed")
def quantize_cmd(backend, onnx_path, model_name, dataset, custom_dir, samples, batch_size, method, output_dir, data_dir, seed):
    """Run FP8 Post-Training Quantization with real calibrated image slices."""
    import numpy as np
    import torch

    console.print(Panel(f"[bold cyan]FP8 Post-Training Quantization ({backend.upper()} backend)[/bold cyan]"))
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loader = get_calibration_dataloader(
        dataset_type=dataset,
        custom_dir=custom_dir,
        num_samples=samples,
        batch_size=batch_size,
        seed=seed,
        data_dir=data_dir,
    )

    if backend == "onnx":
        calib_reader = BatchedCalibrationDataReader(loader, dtype=np.float16)
        out_onnx = out_dir / "clip_vision_fp8_qdq.onnx"
        quantize_onnx_fp8(
            onnx_path=onnx_path,
            output_path=out_onnx,
            calibration_data_reader=calib_reader,
            calibration_method=method,
        )
    else:
        from .model import load_clip_vision_model

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = load_clip_vision_model(model_name=model_name, dtype=torch.float32, device=str(device))

        def forward_loop(m):
            with torch.no_grad():
                for batch in calibration_loop(loader, device):
                    m(batch)

        quantized_model = quantize_model_fp8(model, forward_loop)
        save_path = out_dir / "clip_vision_fp8_modelopt.pt"
        torch.save(quantized_model.state_dict(), save_path)
        console.print(f"[bold green]Saved quantized checkpoint to:[/bold green] {save_path}")


@main.command("build")
@click.option("--onnx-path", required=True, type=click.Path(exists=True), help="Path to ONNX file")
@click.option("--output", required=True, help="Output TensorRT .engine path")
@click.option("--precision", type=click.Choice(["fp16", "fp8"]), default="fp8", help="Target engine precision")
@click.option("--workspace-gb", default=2.0, type=float, help="Max TensorRT workspace in GB")
@click.option("--min-batch", default=1, type=int, help="Minimum batch profile")
@click.option("--opt-batch", default=8, type=int, help="Optimal batch profile")
@click.option("--max-batch", default=32, type=int, help="Maximum batch profile")
@click.option("--timing-cache", default=None, help="Optional TensorRT timing cache file path")
def build_cmd(onnx_path, output, precision, workspace_gb, min_batch, opt_batch, max_batch, timing_cache):
    """Compile an ONNX model into a TensorRT .engine file."""
    console.print(Panel(f"[bold cyan]Building TensorRT {precision.upper()} Engine[/bold cyan]"))
    build_tensorrt_engine(
        onnx_path=onnx_path,
        engine_path=output,
        precision=precision,
        workspace_gb=workspace_gb,
        min_batch=min_batch,
        opt_batch=opt_batch,
        max_batch=max_batch,
        timing_cache_path=timing_cache,
    )


@main.command("benchmark")
@click.option("--fp16-engine", required=True, type=click.Path(exists=True), help="Path to compiled FP16 TensorRT engine")
@click.option("--fp8-engine", required=True, type=click.Path(exists=True), help="Path to compiled FP8 TensorRT engine")
@click.option("--batches", default="1,4,8,16,32", help="Comma-separated batch sizes to benchmark")
@click.option("--warmup", default=50, type=int, help="Warm-up iterations per batch size")
@click.option("--runs", default=100, type=int, help="Timed iterations per batch size")
@click.option("--cuda-graph", is_flag=True, help="Capture and replay CUDA Graph for minimal launch overhead")
@click.option("--output-json", default=None, help="Optional path to save JSON results")
def benchmark_cmd(fp16_engine, fp8_engine, batches, warmup, runs, cuda_graph, output_json):
    """Benchmark FP16 vs FP8 TensorRT engines with pure CUDA Events timing."""
    batch_list = [int(b.strip()) for b in batches.split(",") if b.strip()]
    console.print(Panel("[bold green]Benchmarking TensorRT Engines with Hardware CUDA Events[/bold green]"))
    compare_engines(
        fp16_engine,
        fp8_engine,
        batch_sizes=batch_list,
        warmup_runs=warmup,
        test_runs=runs,
        use_cuda_graph=cuda_graph,
        save_json=output_json,
    )


@main.command("eval")
@click.option("--fp16-engine", required=True, type=click.Path(exists=True), help="Path to compiled FP16 TensorRT engine")
@click.option("--fp8-engine", required=True, type=click.Path(exists=True), help="Path to compiled FP8 TensorRT engine")
@click.option("--model-name", default="openai/clip-vit-large-patch14", help="Hugging Face CLIP model for text encoder")
@click.option("--data-dir", default="./data", help="CIFAR-100 dataset directory")
@click.option("--batch-size", default=32, type=int, help="Evaluation batch size")
@click.option("--max-samples", default=None, type=int, help="Optional subset size (default: all 10,000 test images)")
@click.option("--seed", default=42, type=int, help="Deterministic random seed")
@click.option("--output-json", default=None, help="Optional JSON path to write/merge evaluation results")
def eval_cmd(fp16_engine, fp8_engine, model_name, data_dir, batch_size, max_samples, seed, output_json):
    """Evaluate zero-shot Top-1/Top-5 CIFAR-100 accuracy and FP16-FP8 cosine similarity."""
    console.print(Panel("[bold cyan]Evaluating CIFAR-100 Zero-Shot Accuracy[/bold cyan]"))
    eval_res = evaluate_zero_shot_cifar100(
        fp16_engine_path=fp16_engine,
        fp8_engine_path=fp8_engine,
        model_name=model_name,
        data_dir=data_dir,
        batch_size=batch_size,
        max_samples=max_samples,
        seed=seed,
    )
    if output_json:
        out_path = Path(output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
        payload["evaluation"] = eval_res
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        console.print(f"[green]Updated JSON report with evaluation data:[/green] {out_path}")


@main.command("visualize")
@click.option("--results-json", required=True, type=click.Path(exists=True), help="Path to benchmark_results.json")
@click.option("--output-dir", default="./artifacts/charts", help="Directory to save generated PNG charts")
def visualize_cmd(results_json, output_dir):
    """Generate publication-grade PNG charts from benchmark_results.json."""
    console.print(Panel("[bold cyan]Generating Benchmark Visualizations[/bold cyan]"))
    generate_charts(results_json_path=results_json, output_dir=output_dir)


@main.command("pipeline")
@click.option("--model-name", default="openai/clip-vit-large-patch14", help="Hugging Face CLIP model ID")
@click.option("--output-dir", default="./artifacts", help="Directory for all pipeline outputs")
@click.option("--data-dir", default="./data", help="Dataset directory")
@click.option("--calib-samples", default=128, type=int, help="Number of real CIFAR-100 calibration images")
@click.option("--calib-batch-size", default=4, type=int, help="Batch size during ORT FP8 calibration")
@click.option("--calib-method", type=click.Choice(["max", "entropy"]), default="max", help="Calibration algorithm")
@click.option("--batches", default="1,4,8,16,32", help="Comma-separated batch sizes for latency benchmarks")
@click.option("--eval-batch-size", default=32, type=int, help="Batch size for CIFAR-100 evaluation")
@click.option("--max-eval-samples", default=None, type=int, help="Optional cap on evaluation samples")
@click.option("--cuda-graph", is_flag=True, help="Also run CUDA Graph latency pass")
@click.option("--workspace-gb", default=2.0, type=float, help="TensorRT builder workspace limit (GB)")
@click.option("--force", is_flag=True, help="Force re-export/re-quantize even if valid artifacts exist")
@click.option("--seed", default=42, type=int, help="Random seed")
def pipeline_cmd(
    model_name,
    output_dir,
    data_dir,
    calib_samples,
    calib_batch_size,
    calib_method,
    batches,
    eval_batch_size,
    max_eval_samples,
    cuda_graph,
    workspace_gb,
    force,
    seed,
):
    """Run full end-to-end flow: Export -> Quantize -> Build -> Benchmark -> Eval -> Visualize."""
    import numpy as np
    import torch
    from .model import verify_sha256_sidecar

    console.print(Panel("[bold green]Running Full CLIP-TensorRT-FP8 Pipeline[/bold green]"))
    check_cuda_fp8_support()

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    batch_list = [int(b.strip()) for b in batches.split(",") if b.strip()]
    max_b = max(batch_list)

    fp16_onnx = out_dir / "clip_vision_fp16.onnx"
    fp8_onnx = out_dir / "clip_vision_fp8_qdq.onnx"
    fp16_engine = out_dir / "clip_vision_fp16.engine"
    fp8_engine = out_dir / "clip_vision_fp8.engine"
    timing_cache = out_dir / "trt_timing.cache"
    results_json = out_dir / "benchmark_results.json"
    charts_dir = out_dir / "charts"

    # 1. Export FP16 ONNX (reuse valid cached export unless --force)
    if not force and fp16_onnx.exists() and verify_sha256_sidecar(fp16_onnx):
        console.print(f"[green]Reusing verified FP16 ONNX export:[/green] {fp16_onnx}")
    else:
        export_vision_to_onnx(model_name=model_name, output_path=fp16_onnx, opset_version=19)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 2. Real CIFAR-100 Calibration & ONNX FP8 Quantization
    calib_loader = get_calibration_dataloader(
        dataset_type="cifar100",
        num_samples=calib_samples,
        batch_size=min(calib_batch_size, calib_samples),
        seed=seed,
        data_dir=data_dir,
    )
    calib_reader = BatchedCalibrationDataReader(calib_loader, dtype=np.float16)
    quantize_onnx_fp8(
        onnx_path=fp16_onnx,
        output_path=fp8_onnx,
        calibration_data_reader=calib_reader,
        calibration_method=calib_method,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Build FP16 & FP8 TensorRT Engines
    build_tensorrt_engine(
        onnx_path=fp16_onnx,
        engine_path=fp16_engine,
        precision="fp16",
        workspace_gb=workspace_gb,
        min_batch=1,
        opt_batch=min(8, max_b),
        max_batch=max_b,
        timing_cache_path=timing_cache,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    build_tensorrt_engine(
        onnx_path=fp8_onnx,
        engine_path=fp8_engine,
        precision="fp8",
        workspace_gb=workspace_gb,
        min_batch=1,
        opt_batch=min(8, max_b),
        max_batch=max_b,
        timing_cache_path=timing_cache,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Benchmark Latency & Throughput (Standard CUDA Events)
    report = compare_engines(
        fp16_engine_path=fp16_engine,
        fp8_engine_path=fp8_engine,
        batch_sizes=batch_list,
        warmup_runs=50,
        test_runs=100,
        use_cuda_graph=False,
    )

    # Optional CUDA Graph pass
    if cuda_graph:
        console.print("\n[bold cyan]Running CUDA Graph Benchmark Pass...[/bold cyan]")
        cg_report = compare_engines(
            fp16_engine_path=fp16_engine,
            fp8_engine_path=fp8_engine,
            batch_sizes=batch_list,
            warmup_runs=50,
            test_runs=100,
            use_cuda_graph=True,
        )
        report["cuda_graph_benchmarks"] = cg_report["latency_benchmarks"]

    # 5. Zero-Shot CIFAR-100 Accuracy Evaluation
    eval_res = evaluate_zero_shot_cifar100(
        fp16_engine_path=fp16_engine,
        fp8_engine_path=fp8_engine,
        model_name=model_name,
        data_dir=data_dir,
        batch_size=eval_batch_size,
        max_samples=max_eval_samples,
        seed=seed,
    )
    report["evaluation"] = eval_res

    results_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    console.print(f"[bold green]Saved full pipeline report:[/bold green] {results_json}")

    # 6. Generate Charts
    generate_charts(results_json_path=results_json, output_dir=charts_dir)


if __name__ == "__main__":
    main()
