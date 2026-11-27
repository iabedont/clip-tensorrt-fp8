"""
Quickstart Example: End-to-End CLIP-ViT FP8 Quantization, TensorRT Compilation & CUDA Benchmarking.
"""

from pathlib import Path
import numpy as np

from clip_trt_fp8.benchmark import compare_engines, evaluate_zero_shot_cifar100
from clip_trt_fp8.builder import build_tensorrt_engine
from clip_trt_fp8.calibration import BatchedCalibrationDataReader, get_calibration_dataloader
from clip_trt_fp8.exporter import export_vision_to_onnx
from clip_trt_fp8.quantizer import check_cuda_fp8_support, quantize_onnx_fp8


def main():
    if not check_cuda_fp8_support():
        print("Note: Native FP8 Tensor Cores require NVIDIA Ada/Hopper/Blackwell architecture.")

    out_dir = Path("./artifacts")
    fp16_onnx = out_dir / "clip_vision_fp16.onnx"
    fp8_onnx = out_dir / "clip_vision_fp8_qdq.onnx"
    fp16_engine = out_dir / "clip_vision_fp16.engine"
    fp8_engine = out_dir / "clip_vision_fp8.engine"

    # 1. Export CLIP Vision Encoder (with projection) to FP16 ONNX
    export_vision_to_onnx("openai/clip-vit-large-patch14", output_path=fp16_onnx)

    # 2. Calibrate and Quantize ONNX to FP8 QDQ using real CIFAR-100 images
    calib_loader = get_calibration_dataloader(dataset_type="cifar100", num_samples=128, batch_size=4)
    calib_reader = BatchedCalibrationDataReader(calib_loader, dtype=np.float16)
    quantize_onnx_fp8(fp16_onnx, fp8_onnx, calibration_data_reader=calib_reader, calibration_method="max")

    # 3. Compile TensorRT Engines (FP16 baseline + FP8 quantized)
    build_tensorrt_engine(fp16_onnx, fp16_engine, precision="fp16", workspace_gb=2.0, max_batch=32)
    build_tensorrt_engine(fp8_onnx, fp8_engine, precision="fp8", workspace_gb=2.0, max_batch=32)

    # 4. Benchmark Pure GPU Latency (CUDA Events) & Evaluate Zero-Shot Accuracy
    compare_engines(fp16_engine, fp8_engine, batch_sizes=[1, 8, 16, 32])
    evaluate_zero_shot_cifar100(fp16_engine, fp8_engine, batch_size=32, max_samples=1000)


if __name__ == "__main__":
    main()
