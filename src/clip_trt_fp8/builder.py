"""
TensorRT Engine Builder module for compiling FP16 and FP8 engines from ONNX.
"""

from pathlib import Path
from typing import Union, Optional
from rich.console import Console

console = Console()

def build_tensorrt_engine(
    onnx_path: Union[str, Path],
    engine_path: Union[str, Path],
    precision: str = "fp8",
    workspace_gb: int = 4,
    min_batch: int = 1,
    opt_batch: int = 16,
    max_batch: int = 64
) -> Path:
    """
    Compiles an ONNX model into a high-performance TensorRT .engine file.
    
    Args:
        onnx_path: Path to the input .onnx file
        engine_path: Destination path for the .engine file
        precision: 'fp16' or 'fp8'
        workspace_gb: Max workspace size allocated in GB
        min_batch: Minimum batch size profile
        opt_batch: Optimal batch size profile
        max_batch: Maximum batch size profile
    """
    onnx_path = Path(onnx_path)
    engine_path = Path(engine_path)
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    
    if not onnx_path.exists():
        raise FileNotFoundError(f"Input ONNX file not found: {onnx_path}")
        
    try:
        import tensorrt as trt
    except ImportError:
        console.print("[red]Error: TensorRT is not installed.[/red]")
        console.print("Please install TensorRT wheel via: [cyan]pip install --extra-index-url https://pypi.nvidia.com tensorrt[/cyan]")
        raise

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    config = builder.create_builder_config()

    # Workspace memory limit
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))

    # Parse ONNX
    console.print(f"[cyan]Parsing ONNX model from {onnx_path}...[/cyan]")
    with open(onnx_path, "rb") as model_file:
        if not parser.parse(model_file.read()):
            for error in range(parser.num_errors):
                console.print(f"[red]ONNX Parser Error: {parser.get_error(error)}[/red]")
            raise RuntimeError("Failed to parse ONNX file.")

    # Enable precision flags
    if builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        console.print("[green]Enabled FP16 execution fallback flag.[/green]")
        
    if precision.lower() == "fp8":
        # Check FP8 support in TensorRT
        if hasattr(trt.BuilderFlag, "FP8"):
            config.set_flag(trt.BuilderFlag.FP8)
            console.print("[bold green]Enabled native TensorRT FP8 builder flag.[/bold green]")
        else:
            console.print("[yellow]Warning: trt.BuilderFlag.FP8 is not available in this TensorRT version. Ensure TensorRT >= 8.6 is installed.[/yellow]")

    # Dynamic batch optimization profile
    profile = builder.create_optimization_profile()
    profile.set_shape(
        "pixel_values",
        min=(min_batch, 3, 224, 224),
        opt=(opt_batch, 3, 224, 224),
        max=(max_batch, 3, 224, 224)
    )
    config.add_optimization_profile(profile)

    # Compile Engine
    console.print(f"[bold cyan]Compiling TensorRT {precision.upper()} Engine (this may take 1-3 minutes)...[/bold cyan]")
    serialized_engine = builder.build_serialized_network(network, config)
    if serialized_engine is None:
        raise RuntimeError("Failed to build TensorRT serialized network.")

    with open(engine_path, "wb") as f:
        f.write(serialized_engine)

    file_size_mb = engine_path.stat().st_size / (1024 * 1024)
    console.print(f"[bold green]Successfully built TensorRT engine:[/bold green] {engine_path} ({file_size_mb:.2f} MB)")
    return engine_path
