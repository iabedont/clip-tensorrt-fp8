# ⚡ CLIP-TensorRT-FP8: Production-Grade FP8 Quantization for Vision-Language Models

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org)
[![NVIDIA](https://img.shields.io/badge/NVIDIA-ModelOpt%20%26%20TensorRT-76b900.svg)](https://developer.nvidia.com)
[![Hardware](https://img.shields.io/badge/Hardware-Ada%20%7C%20Hopper%20%7C%20Blackwell-yellow.svg)](https://developer.nvidia.com)

A reproducible, production-ready toolkit to quantize, benchmark, evaluate, and deploy **CLIP-ViT (Vision Transformers)** in **FP8 (Floating Point 8-bit)** using **NVIDIA Model Optimizer (`nvidia-modelopt`)** and **TensorRT 10**.

---

## 🎯 Key Verified Results (`openai/clip-vit-large-patch14`)

Measured end-to-end on an **NVIDIA GeForce RTX 4050 Laptop GPU** (Ada Lovelace, Compute Capability `8.9`, 6 GB VRAM) using `torch 2.12.0+cu130`, `tensorrt 10.16.1.11`, and `nvidia-modelopt 0.44.0`:

- **-49.2% Engine Footprint Reduction**: TensorRT serialized engine drops from **582.37 MB (FP16)** to **296.09 MB (FP8)**.
- **Up to 1.26× Pure GPU Speedup**: Batch-1 CUDA Graph latency drops from **7.74 ms** to **6.12 ms** (**163.3 FPS** vs **129.2 FPS**).
- **Zero Accuracy Degradation on CIFAR-100 (10,000 images)**: FP8 achieves **76.71 ± 0.83%** Top-1 (**93.41%** Top-5) vs FP16 **75.95 ± 0.84%** Top-1 (**93.13%** Top-5), with **0.98089** embedding cosine similarity.

![Latency and Throughput Benchmark](docs/assets/latency_throughput.png)
![Engine Size and Zero-Shot Accuracy](docs/assets/size_accuracy.png)

---

## 🛠️ Engineering Improvements Over Naive Prototypes

| Challenge | Previous Naive Approach | **Solution in This Toolkit** |
| :--- | :--- | :--- |
| **Calibration Data** | Gaussian random noise (`randn`) or random downloads | **Curated calibration splits (CIFAR-100 or custom folders)** via `BatchedCalibrationDataReader` with official CLIP normalization. |
| **Latency Measurement** | Python `time.time()` including PIL disk I/O & CPU prep | **Pure GPU CUDA Events** on pre-allocated persistent device buffers (`execute_async_v3`) + optional **CUDA Graph** capture/replay, 50 warm-up runs & 100 timed iterations. |
| **Statistical Rigor** | Single pass with unquantified variance | **Deterministic seeds (`seed=42`)**, mean ± std, p50/p95/p99 latency, 95% Wilson confidence intervals, and FP16-vs-FP8 cosine similarity. |
| **Artifact Integrity & Security** | Unverified ONNX/engines and `trust_remote_code=True` | **SHA-256 sidecar verification** on ONNX & TensorRT engines, isolated temp calibration copy, and `trust_remote_code=False`. |
| **Usability** | Scattered temporary scripts | **Unified CLI (`clip-fp8`)**, clean Python API, `unittest` suite, and NVIDIA NGC **Docker** support. |

---

## 🐳 Quickstart with Docker (Recommended)

To avoid host CUDA/cuDNN/TensorRT version mismatches, run inside the official NVIDIA PyTorch container:

### Prerequisites
- [Docker](https://docs.docker.com/engine/install/) & [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) (or Docker Desktop with WSL2 on Windows).

### Run with Docker Compose
```bash
# 1. Check GPU inside container
docker compose run --rm clip-fp8 check-gpu

# 2. Run the full end-to-end pipeline (Export -> Calibrate -> Build -> Benchmark -> Eval -> Charts)
docker compose run --rm clip-fp8 pipeline --output-dir /workspace/artifacts --data-dir /workspace/data --cuda-graph
```

### Build & Run Directly with Docker
```bash
docker build -t clip-tensorrt-fp8:latest .
docker run --gpus all --ipc=host -v $(pwd)/artifacts:/workspace/artifacts clip-tensorrt-fp8:latest check-gpu
```

---

## 💻 Local Installation & CLI Reference

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/iabedont/clip-tensorrt-fp8.git
cd clip-tensorrt-fp8

# Install base package and CLI
pip install -e .

# Install NVIDIA ModelOpt and TensorRT wheels
pip install --extra-index-url https://pypi.nvidia.com nvidia-modelopt[torch] tensorrt
```

### 2. Run the Full End-to-End Pipeline

```bash
clip-fp8 pipeline --output-dir ./artifacts --data-dir ./data --calib-samples 128 --calib-batch-size 4 --batches "1,4,8,16,32" --eval-batch-size 32 --cuda-graph
```

### 3. Individual CLI Subcommands

| Command | Purpose |
| :--- | :--- |
| `clip-fp8 check-gpu` | Verify NVIDIA GPU Compute Capability (`>= 8.9` for native FP8 Tensor Cores). |
| `clip-fp8 export` | Export `CLIPVisionModelWithProjection` (`image_embeds`) cleanly to FP16 ONNX + `.sha256`. |
| `clip-fp8 quantize` | Calibrate and quantize ONNX (`max` / `entropy`) or PyTorch models to FP8 using real images. |
| `clip-fp8 build` | Compile FP16 or FP8 ONNX graphs into TensorRT `.engine` files with dynamic batch profiles. |
| `clip-fp8 benchmark` | Measure pure GPU kernel latency (`mean ± std`, `p95`, `FPS`) with CUDA Events & optional `--cuda-graph`. |
| `clip-fp8 eval` | Evaluate zero-shot Top-1 / Top-5 accuracy on CIFAR-100 + FP16/FP8 embedding cosine similarity. |
| `clip-fp8 visualize` | Generate 300 DPI PNG comparison charts from `benchmark_results.json`. |

---

## 📊 Verified Benchmark Results (NVIDIA RTX 4050 Laptop GPU, 6 GB)

### A. Pure GPU Kernel Latency — CUDA Events (50 warm-up, 100 timed runs)

| Batch Size | FP16 Latency (ms) | FP8 Latency (ms) | Speedup | FP16 Throughput (FPS) | FP8 Throughput (FPS) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 8.24 ± 0.15 | **6.65 ± 0.22** | **1.24×** | 121.4 | **150.5** |
| **4** | 19.53 ± 0.18 | **18.04 ± 0.22** | **1.08×** | 204.8 | **221.7** |
| **8** | 36.93 ± 0.29 | **35.24 ± 0.27** | **1.05×** | 216.6 | **227.0** |
| **16** | 78.92 ± 0.72 | **73.30 ± 0.51** | **1.08×** | 202.7 | **218.3** |
| **32** | 175.75 ± 5.73 | **152.62 ± 0.74** | **1.15×** | 182.1 | **209.7** |

*(With `--cuda-graph` enabled at Batch 1: FP16 = **7.74 ± 0.11 ms** (`129.2 FPS`) vs FP8 = **6.12 ± 0.11 ms** (`163.3 FPS`), achieving **1.26×** speedup).*

### B. Engine Size & CIFAR-100 Zero-Shot Accuracy (10,000 test images, `seed=42`)

| Metric | FP16 Baseline | FP8 Quantized | Comparison |
| :--- | :---: | :---: | :---: |
| **Serialized Engine Size** | 582.37 MB | **296.09 MB** | **-49.2% footprint** |
| **CIFAR-100 Top-1 Accuracy** | 75.95 ± 0.84% | **76.71 ± 0.83%** | Within 95% Wilson CI |
| **CIFAR-100 Top-5 Accuracy** | 93.13% | **93.41%** | +0.28 pp |
| **Embedding Cosine Similarity** | — | — | **0.98089** |
| **Top-1 Prediction Agreement** | — | — | **91.23%** |

---

## 🐍 Python API Example

```python
from pathlib import Path
import numpy as np

from clip_trt_fp8.benchmark import compare_engines, evaluate_zero_shot_cifar100
from clip_trt_fp8.builder import build_tensorrt_engine
from clip_trt_fp8.calibration import BatchedCalibrationDataReader, get_calibration_dataloader
from clip_trt_fp8.exporter import export_vision_to_onnx
from clip_trt_fp8.quantizer import quantize_onnx_fp8

out_dir = Path("./artifacts")
fp16_onnx = out_dir / "clip_vision_fp16.onnx"
fp8_onnx = out_dir / "clip_vision_fp8_qdq.onnx"
fp16_engine = out_dir / "clip_vision_fp16.engine"
fp8_engine = out_dir / "clip_vision_fp8.engine"

# 1. Export Vision Encoder to FP16 ONNX
export_vision_to_onnx("openai/clip-vit-large-patch14", output_path=fp16_onnx)

# 2. Calibrate & Quantize to FP8 QDQ using real images
calib_loader = get_calibration_dataloader(dataset_type="cifar100", num_samples=128, batch_size=4)
calib_reader = BatchedCalibrationDataReader(calib_loader, dtype=np.float16)
quantize_onnx_fp8(fp16_onnx, fp8_onnx, calibration_data_reader=calib_reader, calibration_method="max")

# 3. Compile TensorRT Engines
build_tensorrt_engine(fp16_onnx, fp16_engine, precision="fp16", workspace_gb=2.0, max_batch=32)
build_tensorrt_engine(fp8_onnx, fp8_engine, precision="fp8", workspace_gb=2.0, max_batch=32)

# 4. Benchmark & Evaluate
compare_engines(fp16_engine, fp8_engine, batch_sizes=[1, 4, 8, 16, 32])
evaluate_zero_shot_cifar100(fp16_engine, fp8_engine, batch_size=32)
```

---

## 🌍 Community & Real-World Impact

This toolkit was designed to democratize multimodal AI deployment in resource-constrained environments:
- **Ecuador & Latin America**: Enabling local deployment of zero-shot inspection models in agriculture, clinical diagnostics, and biodiversity monitoring on affordable consumer GPUs without cloud latency or recurring fees.
- **UN Sustainable Development Goals (SDGs)**: Contributes to **SDG 9** (Industry & Innovation) and **SDG 12** (Responsible Consumption / Energy Efficiency in AI).

---

## 👥 Authors & Contributors

- **Iván Andrés Bedón Torres** — [@iabedont](https://github.com/iabedont) (Universidad Técnica del Norte)
- **Christopher Gerald Chavez Garzón** — [@iCrisantay96](https://github.com/iCrisantay96) (Universidad Técnica del Norte)

---

## 📄 License & Citation

Distributed under the **Apache 2.0 License** — see `LICENSE` for details.
If you use this software in academic or industrial work, please cite it using GitHub's **"Cite this repository"** button (`CITATION.cff`).
