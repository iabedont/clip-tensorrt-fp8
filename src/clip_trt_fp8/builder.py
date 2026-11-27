"""
TensorRT Engine Builder module for compiling FP16 and FP8 engines from ONNX.
"""

from pathlib import Path
from typing import Optional, Union

from rich.console import Console

from .model import verify_sha256_sidecar, write_sha256_sidecar

console = Console()


def build_tensorrt_engine(
    onnx_path: Union[str, Path],
    engine_path: Union[str, Path],
    precision: str = "fp8",
    workspace_gb: float = 2.0,
    min_batch: int = 1,
    opt_batch: int = 8,
    max_batch: int = 32,
    prefer_precision_constraints: bool = True,
    timing_cache_path: Optional[Union[str, Path]] = None,
) -> Path:
    """
    Compiles an ONNX model (including external data files) into a TensorRT .engine file.
    """
    onnx_path = Path(onnx_path)
    engine_path = Path(engine_path)
    engine_path.parent.mkdir(parents=True, exist_ok=True)

    if not onnx_path.exists():
        raise FileNotFoundError(f"Input ONNX file not found: {onnx_path}")

    if verify_sha256_sidecar(onnx_path):
        console.print(f"[green]Verified SHA-256 integrity of {onnx_path.name}[/green]")

    try:
        import tensorrt as trt
    except ImportError:
        console.print("[red]Error: TensorRT is not installed.[/red]")
        console.print("Please install TensorRT wheel via: [cyan]pip install --extra-index-url https://pypi.nvidia.com tensorrt[/cyan]")
        raise

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    try:
        network = builder.create_network()
    except TypeError:
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))

    parser = trt.OnnxParser(network, logger)
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(workspace_gb * (1 << 30)))

    # Load timing cache if provided
    tc_path = Path(timing_cache_path) if timing_cache_path else None
    timing_cache = None
    if tc_path is not None:
        cache_bytes = tc_path.read_bytes() if tc_path.exists() else b""
        timing_cache = config.create_timing_cache(cache_bytes)
        config.set_timing_cache(timing_cache, ignore_mismatch=False)

    # Parse ONNX from file so external data (.onnx.data) is resolved automatically
    console.print(f"[cyan]Parsing ONNX model from {onnx_path}...[/cyan]")
    if not parser.parse_from_file(str(onnx_path)):
        for error in range(parser.num_errors):
            console.print(f"[red]ONNX Parser Error: {parser.get_error(error)}[/red]")
        raise RuntimeError(f"Failed to parse ONNX file: {onnx_path}")

    # Enable precision flags
    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        console.print("[green]Enabled FP16 execution flag.[/green]")

    if precision.lower() == "fp8":
        if hasattr(trt.BuilderFlag, "FP8"):
            config.set_flag(trt.BuilderFlag.FP8)
            console.print("[bold green]Enabled native TensorRT FP8 builder flag.[/bold green]")
        else:
            console.print("[yellow]Warning: trt.BuilderFlag.FP8 is unavailable in this TensorRT version.[/yellow]")

        if prefer_precision_constraints and hasattr(trt.BuilderFlag, "PREFER_PRECISION_CONSTRAINTS"):
            config.set_flag(trt.BuilderFlag.PREFER_PRECISION_CONSTRAINTS)
            console.print("[green]Enabled PREFER_PRECISION_CONSTRAINTS for QDQ FP8 nodes.[/green]")

    # Dynamic batch optimization profile using inspected input tensor shape
    input_tensor = network.get_input(0)
    input_name = input_tensor.name
    dims = list(input_tensor.shape)
    c = dims[1] if len(dims) > 1 and dims[1] > 0 else 3
    h = dims[2] if len(dims) > 2 and dims[2] > 0 else 224
    w = dims[3] if len(dims) > 3 and dims[3] > 0 else 224

    profile = builder.create_optimization_profile()
    profile.set_shape(
        input_name,
        min=(min_batch, c, h, w),
        opt=(opt_batch, c, h, w),
        max=(max_batch, c, h, w),
    )
    config.add_optimization_profile(profile)

    console.print(
        f"[bold cyan]Compiling TensorRT {precision.upper()} Engine "
        f"(batches {min_batch}..{opt_batch}..{max_batch}, workspace {workspace_gb} GB)...[/bold cyan]"
    )
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError("Failed to build TensorRT serialized network.")

    with open(engine_path, "wb") as f:
        f.write(bytes(serialized_engine))

    if tc_path is not None and timing_cache is not None:
        tc_path.parent.mkdir(parents=True, exist_ok=True)
        tc_path.write_bytes(bytes(timing_cache.serialize()))

    file_size_mb = engine_path.stat().st_size / (1024 * 1024)
    console.print(f"[bold green]Successfully built TensorRT engine:[/bold green] {engine_path} ({file_size_mb:.2f} MB)")
    write_sha256_sidecar(engine_path)
    return engine_path
