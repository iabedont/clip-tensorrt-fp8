"""
Rigorous benchmarking and CIFAR-100 zero-shot evaluation module for TensorRT engines.
Uses TensorRT 10 execute_async_v3 API, persistent GPU buffers, CUDA Events, and optional CUDA Graphs.
"""

import gc
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from rich.console import Console
from rich.table import Table

from .calibration import get_cifar100_test_dataloader
from .model import verify_sha256_sidecar

console = Console()


def _trt_dtype_to_torch(trt_dtype) -> torch.dtype:
    import tensorrt as trt

    mapping = {
        trt.DataType.FLOAT: torch.float32,
        trt.DataType.HALF: torch.float16,
        trt.DataType.INT32: torch.int32,
        trt.DataType.INT8: torch.int8,
        trt.DataType.BOOL: torch.bool,
    }
    if hasattr(trt.DataType, "INT64"):
        mapping[trt.DataType.INT64] = torch.int64
    if hasattr(trt.DataType, "BF16"):
        mapping[trt.DataType.BF16] = torch.bfloat16
    return mapping.get(trt_dtype, torch.float32)


class TensorRTInferenceRunner:
    """Wrapper to run TensorRT 10 inference with persistent GPU buffers and CUDA Graph support."""

    def __init__(self, engine_path: Union[str, Path], verify_integrity: bool = True):
        self.engine_path = Path(engine_path)
        if not self.engine_path.exists():
            raise FileNotFoundError(f"Engine file not found: {self.engine_path}")

        if verify_integrity and verify_sha256_sidecar(self.engine_path):
            console.print(f"[green]Verified SHA-256 integrity of {self.engine_path.name}[/green]")

        import tensorrt as trt

        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        with open(self.engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {self.engine_path}")

        self.context = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()

        self.input_names: List[str] = []
        self.output_names: List[str] = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
            else:
                self.output_names.append(name)

        self.primary_input = self.input_names[0]
        self.primary_output = (
            "image_embeds" if "image_embeds" in self.output_names else self.output_names[0]
        )

        # Persistent buffers cached by batch_size
        self._buffers: Dict[int, Dict[str, torch.Tensor]] = {}
        self._prepared_batch: Optional[int] = None
        self._cuda_graph: Optional[torch.cuda.CUDAGraph] = None
        self._graph_batch: Optional[int] = None

    @property
    def input_dtype(self) -> torch.dtype:
        return _trt_dtype_to_torch(self.engine.get_tensor_dtype(self.primary_input))

    def _allocate_for_batch(self, batch_size: int) -> Dict[str, torch.Tensor]:
        if batch_size in self._buffers:
            return self._buffers[batch_size]

        in_shape = list(self.engine.get_tensor_shape(self.primary_input))
        in_shape[0] = batch_size
        for idx in range(1, len(in_shape)):
            if in_shape[idx] <= 0:
                in_shape[idx] = 3 if idx == 1 else 224
        self.context.set_input_shape(self.primary_input, tuple(in_shape))

        bufs: Dict[str, torch.Tensor] = {
            self.primary_input: torch.empty(
                tuple(in_shape), dtype=self.input_dtype, device="cuda"
            )
        }
        for out_name in self.output_names:
            out_shape = tuple(self.context.get_tensor_shape(out_name))
            out_dtype = _trt_dtype_to_torch(self.engine.get_tensor_dtype(out_name))
            bufs[out_name] = torch.empty(out_shape, dtype=out_dtype, device="cuda")

        self._buffers[batch_size] = bufs
        return bufs

    def prepare_batch(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """Binds shapes and tensor addresses once for a fixed batch_size."""
        bufs = self._allocate_for_batch(batch_size)
        if self._prepared_batch != batch_size:
            in_shape = tuple(bufs[self.primary_input].shape)
            self.context.set_input_shape(self.primary_input, in_shape)
            for name, tensor in bufs.items():
                self.context.set_tensor_address(name, int(tensor.data_ptr()))
            self._prepared_batch = batch_size
        return bufs

    def run_prepared(self) -> torch.Tensor:
        """Executes TensorRT asynchronously on already-bound persistent GPU buffers."""
        ok = self.context.execute_async_v3(self.stream.cuda_stream)
        if not ok:
            raise RuntimeError("TensorRT execute_async_v3 returned False.")
        return self._buffers[self._prepared_batch][self.primary_output]

    def capture_cuda_graph(self, batch_size: int) -> None:
        """Captures execute_async_v3 into a CUDA Graph for minimal launch overhead."""
        self.prepare_batch(batch_size)
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                self.context.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=self.stream):
            self.context.execute_async_v3(self.stream.cuda_stream)
        self.stream.synchronize()
        self._cuda_graph = graph
        self._graph_batch = batch_size

    def replay_cuda_graph(self) -> torch.Tensor:
        """Replays the captured CUDA Graph on the runner's stream."""
        if self._cuda_graph is None:
            raise RuntimeError("CUDA Graph has not been captured.")
        self._cuda_graph.replay()
        return self._buffers[self._graph_batch][self.primary_output]

    def infer(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """Runs inference on an input CUDA tensor (handles partial batches cleanly)."""
        batch_size = input_tensor.shape[0]
        bufs = self.prepare_batch(batch_size)
        in_buf = bufs[self.primary_input]
        if input_tensor.dtype != in_buf.dtype:
            in_buf.copy_(input_tensor.to(in_buf.dtype))
        else:
            in_buf.copy_(input_tensor)
        out = self.run_prepared()
        self.stream.synchronize()
        return out


def benchmark_gpu_latency(
    model_or_runner: Union[torch.nn.Module, TensorRTInferenceRunner],
    batch_size: int = 1,
    warmup_runs: int = 50,
    test_runs: int = 100,
    use_cuda_graph: bool = False,
    device: str = "cuda",
) -> Dict[str, float]:
    """
    Measures pure GPU kernel latency using CUDA Events on persistent GPU buffers.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for GPU latency benchmarking.")

    torch.cuda.reset_peak_memory_stats()
    is_trt = isinstance(model_or_runner, TensorRTInferenceRunner)

    graph_active = False
    if is_trt:
        bufs = model_or_runner.prepare_batch(batch_size)
        bufs[model_or_runner.primary_input].normal_()
        stream = model_or_runner.stream
        if use_cuda_graph:
            try:
                model_or_runner.capture_cuda_graph(batch_size)
                graph_active = True
            except Exception as e:
                console.print(f"[yellow]CUDA Graph capture skipped ({e}); using standard async execution.[/yellow]")
    else:
        dummy_input = torch.randn(batch_size, 3, 224, 224, device=device, dtype=torch.float32)
        stream = torch.cuda.current_stream()

    def _step() -> None:
        if is_trt:
            if graph_active:
                model_or_runner.replay_cuda_graph()
            else:
                model_or_runner.run_prepared()
        else:
            with torch.no_grad():
                _ = model_or_runner(dummy_input)

    # Warm-up
    with torch.cuda.stream(stream):
        for _ in range(warmup_runs):
            _step()
    stream.synchronize()

    # Measurement
    latencies_ms: List[float] = []
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)

    with torch.cuda.stream(stream):
        for _ in range(test_runs):
            start_event.record(stream)
            _step()
            end_event.record(stream)
            end_event.synchronize()
            latencies_ms.append(start_event.elapsed_time(end_event))

    latencies = np.array(latencies_ms, dtype=np.float64)
    mean_lat = float(np.mean(latencies))
    std_lat = float(np.std(latencies))
    p50_lat = float(np.percentile(latencies, 50))
    p95_lat = float(np.percentile(latencies, 95))
    p99_lat = float(np.percentile(latencies, 99))
    fps = float(batch_size / (mean_lat / 1000.0))
    peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))

    return {
        "batch_size": batch_size,
        "mean_ms": mean_lat,
        "std_ms": std_lat,
        "p50_ms": p50_lat,
        "p95_ms": p95_lat,
        "p99_ms": p99_lat,
        "throughput_fps": fps,
        "peak_vram_mb": peak_vram_mb,
        "cuda_graph": graph_active,
    }


def _wilson_ci95(correct: int, total: int) -> float:
    """Returns 95% Wilson score confidence interval half-width in percentage points."""
    if total == 0:
        return 0.0
    z = 1.959963984540054
    p = correct / total
    denom = 1.0 + (z * z) / total
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return half * 100.0


def evaluate_zero_shot_cifar100(
    fp16_engine_path: Union[str, Path],
    fp8_engine_path: Union[str, Path],
    model_name: str = "openai/clip-vit-large-patch14",
    data_dir: str = "./data",
    batch_size: int = 32,
    max_samples: Optional[int] = None,
    seed: int = 42,
    revision: Optional[str] = None,
) -> Dict:
    """
    Evaluates zero-shot Top-1 and Top-5 classification accuracy on CIFAR-100 test split
    for both FP16 and FP8 TensorRT engines, plus cosine similarity between embeddings.
    """
    from transformers import CLIPModel, CLIPTokenizer

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda"

    loader, classes = get_cifar100_test_dataloader(
        data_dir=data_dir,
        batch_size=batch_size,
        image_size=224,
        max_samples=max_samples,
        seed=seed,
    )

    console.print(f"[cyan]Encoding {len(classes)} CIFAR-100 class prompts via CLIP text encoder...[/cyan]")
    tokenizer = CLIPTokenizer.from_pretrained(model_name, revision=revision)
    try:
        clip_model = CLIPModel.from_pretrained(
            model_name, revision=revision, dtype=torch.float16, trust_remote_code=False
        ).to(device).eval()
    except TypeError:
        clip_model = CLIPModel.from_pretrained(
            model_name, revision=revision, torch_dtype=torch.float16, trust_remote_code=False
        ).to(device).eval()

    prompts = [f"a photo of a {c.replace('_', ' ')}" for c in classes]
    with torch.no_grad():
        inputs = tokenizer(prompts, padding=True, truncation=True, max_length=77, return_tensors="pt").to(device)
        text_out = clip_model.text_model(**inputs)
        text_proj = clip_model.text_projection(text_out.pooler_output)
        text_features = F.normalize(text_proj.float(), dim=-1)

    del clip_model, text_out, text_proj, inputs
    gc.collect()
    torch.cuda.empty_cache()

    runner_fp16 = TensorRTInferenceRunner(fp16_engine_path)
    runner_fp8 = TensorRTInferenceRunner(fp8_engine_path)

    fp16_top1 = 0
    fp16_top5 = 0
    fp8_top1 = 0
    fp8_top5 = 0
    top1_agree = 0
    cosine_sims: List[float] = []
    total = 0

    console.print("[cyan]Evaluating FP16 and FP8 engines on CIFAR-100 test split...[/cyan]")
    for images, labels in loader:
        images_gpu = images.to(device, non_blocking=False)
        labels_gpu = labels.to(device)
        bs = images_gpu.shape[0]

        emb16 = F.normalize(runner_fp16.infer(images_gpu).float(), dim=-1)
        emb8 = F.normalize(runner_fp8.infer(images_gpu).float(), dim=-1)

        cos_batch = F.cosine_similarity(emb16, emb8, dim=-1)
        cosine_sims.extend(cos_batch.detach().cpu().tolist())

        logits16 = 100.0 * (emb16 @ text_features.T)
        logits8 = 100.0 * (emb8 @ text_features.T)

        pred16_top1 = logits16.argmax(dim=-1)
        pred8_top1 = logits8.argmax(dim=-1)

        fp16_top1 += int((pred16_top1 == labels_gpu).sum().item())
        fp8_top1 += int((pred8_top1 == labels_gpu).sum().item())
        top1_agree += int((pred16_top1 == pred8_top1).sum().item())

        _, pred16_top5 = logits16.topk(5, dim=-1)
        _, pred8_top5 = logits8.topk(5, dim=-1)
        fp16_top5 += int((pred16_top5 == labels_gpu.unsqueeze(1)).any(dim=1).sum().item())
        fp8_top5 += int((pred8_top5 == labels_gpu.unsqueeze(1)).any(dim=1).sum().item())
        total += bs

    del runner_fp16, runner_fp8
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "dataset": "CIFAR-100",
        "num_samples": total,
        "seed": seed,
        "fp16": {
            "top1_acc": round(100.0 * fp16_top1 / total, 2),
            "top5_acc": round(100.0 * fp16_top5 / total, 2),
            "top1_ci95": round(_wilson_ci95(fp16_top1, total), 2),
        },
        "fp8": {
            "top1_acc": round(100.0 * fp8_top1 / total, 2),
            "top5_acc": round(100.0 * fp8_top5 / total, 2),
            "top1_ci95": round(_wilson_ci95(fp8_top1, total), 2),
        },
        "mean_cosine_similarity": round(float(np.mean(cosine_sims)), 5),
        "top1_agreement_pct": round(100.0 * top1_agree / total, 2),
    }

    acc_table = Table(title="[bold cyan]CIFAR-100 Zero-Shot Evaluation Summary[/bold cyan]")
    acc_table.add_column("Engine", style="bold")
    acc_table.add_column("Top-1 Accuracy (%)", justify="right")
    acc_table.add_column("Top-5 Accuracy (%)", justify="right")
    acc_table.add_column("Samples", justify="right")
    acc_table.add_row(
        "FP16 Baseline",
        f"{res['fp16']['top1_acc']:.2f} ± {res['fp16']['top1_ci95']:.2f}",
        f"{res['fp16']['top5_acc']:.2f}",
        str(total),
    )
    acc_table.add_row(
        "FP8 Quantized",
        f"{res['fp8']['top1_acc']:.2f} ± {res['fp8']['top1_ci95']:.2f}",
        f"{res['fp8']['top5_acc']:.2f}",
        str(total),
    )
    console.print(acc_table)
    console.print(
        f"[green]FP16 vs FP8 Embedding Cosine Similarity:[/green] {res['mean_cosine_similarity']:.5f} | "
        f"[green]Top-1 Agreement:[/green] {res['top1_agreement_pct']:.2f}%"
    )
    return res


def compare_engines(
    fp16_engine_path: Union[str, Path],
    fp8_engine_path: Union[str, Path],
    batch_sizes: Optional[List[int]] = None,
    warmup_runs: int = 50,
    test_runs: int = 100,
    use_cuda_graph: bool = False,
    save_json: Optional[Union[str, Path]] = None,
) -> Dict:
    """Compares FP16 vs FP8 TensorRT engines across multiple batch sizes and returns structured report."""
    import tensorrt as trt

    batches = batch_sizes or [1, 4, 8, 16, 32]
    fp16_path = Path(fp16_engine_path)
    fp8_path = Path(fp8_engine_path)

    fp16_mb = round(fp16_path.stat().st_size / (1024 * 1024), 2)
    fp8_mb = round(fp8_path.stat().st_size / (1024 * 1024), 2)
    size_reduction = round((1.0 - (fp8_mb / fp16_mb)) * 100.0, 2) if fp16_mb > 0 else 0.0

    runner_fp16 = TensorRTInferenceRunner(fp16_path)
    runner_fp8 = TensorRTInferenceRunner(fp8_path)

    table = Table(
        title=(
            "[bold green]NVIDIA TensorRT FP16 vs FP8 Benchmark Report "
            f"(CUDA Events{' + CUDA Graph' if use_cuda_graph else ''})[/bold green]"
        )
    )
    table.add_column("Batch", justify="center", style="bold")
    table.add_column("FP16 (ms)", justify="right")
    table.add_column("FP8 (ms)", justify="right", style="cyan")
    table.add_column("Speedup", justify="right", style="bold green")
    table.add_column("FP16 FPS", justify="right")
    table.add_column("FP8 FPS", justify="right", style="bold green")

    batch_results = []
    for b in batches:
        res_fp16 = benchmark_gpu_latency(
            runner_fp16,
            batch_size=b,
            warmup_runs=warmup_runs,
            test_runs=test_runs,
            use_cuda_graph=use_cuda_graph,
        )
        res_fp8 = benchmark_gpu_latency(
            runner_fp8,
            batch_size=b,
            warmup_runs=warmup_runs,
            test_runs=test_runs,
            use_cuda_graph=use_cuda_graph,
        )
        speedup = round(res_fp16["mean_ms"] / res_fp8["mean_ms"], 3)

        table.add_row(
            str(b),
            f"{res_fp16['mean_ms']:.2f} ± {res_fp16['std_ms']:.2f}",
            f"{res_fp8['mean_ms']:.2f} ± {res_fp8['std_ms']:.2f}",
            f"{speedup:.2f}×",
            f"{res_fp16['throughput_fps']:.1f}",
            f"{res_fp8['throughput_fps']:.1f}",
        )
        batch_results.append({
            "batch_size": b,
            "fp16": res_fp16,
            "fp8": res_fp8,
            "speedup": speedup,
        })

    console.print(table)
    console.print(
        f"[bold]Engine Size:[/bold] FP16 = {fp16_mb:.2f} MB | FP8 = {fp8_mb:.2f} MB "
        f"([green]-{size_reduction:.1f}%[/green])"
    )

    cap = torch.cuda.get_device_capability(0)
    props = torch.cuda.get_device_properties(0)
    report = {
        "hardware": {
            "gpu_name": torch.cuda.get_device_name(0),
            "compute_capability": f"{cap[0]}.{cap[1]}",
            "vram_total_mb": round(props.total_memory / (1024 * 1024), 1),
        },
        "software": {
            "torch": torch.__version__,
            "tensorrt": trt.__version__,
        },
        "engines": {
            "fp16_mb": fp16_mb,
            "fp8_mb": fp8_mb,
            "size_reduction_pct": size_reduction,
        },
        "warmup_runs": warmup_runs,
        "test_runs": test_runs,
        "cuda_graph_requested": use_cuda_graph,
        "latency_benchmarks": batch_results,
    }

    del runner_fp16, runner_fp8
    gc.collect()
    torch.cuda.empty_cache()

    if save_json is not None:
        out_path = Path(save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        console.print(f"[green]Saved benchmark JSON report to:[/green] {out_path}")

    return report
