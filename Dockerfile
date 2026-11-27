# Base image: Official NVIDIA PyTorch container with pre-installed CUDA 12.4, cuDNN 9, and TensorRT 10
FROM nvcr.io/nvidia/pytorch:24.05-py3

# Set non-interactive mode and environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

WORKDIR /workspace

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Install NVIDIA Model Optimizer from NVIDIA PyPI index
RUN pip install --no-cache-dir --extra-index-url https://pypi.nvidia.com "nvidia-modelopt[torch]>=0.11.0"

# Copy package definition and install dependencies
COPY pyproject.toml requirements.txt /workspace/
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code and artifacts
COPY src/ /workspace/src/
COPY examples/ /workspace/examples/
COPY tests/ /workspace/tests/
COPY README.md LICENSE /workspace/

# Install the package in editable mode
RUN pip install --no-cache-dir -e .

# Create directory for models, engines, and benchmark outputs
RUN mkdir -p /workspace/artifacts /workspace/data

VOLUME ["/workspace/artifacts", "/workspace/data"]

# Default entrypoint: CLI
ENTRYPOINT ["clip-fp8"]
CMD ["--help"]
