"""
Quickstart Example: Quantize and Benchmark CLIP-ViT in 3 Simple Steps.
"""

import torch
from transformers import CLIPVisionModelWithProjection
from clip_trt_fp8.quantizer import quantize_model_fp8, check_cuda_fp8_support
from clip_trt_fp8.calibration import get_calibration_dataloader, calibration_loop

def main():
    # Step 0: Check GPU compatibility
    if not check_cuda_fp8_support():
        print("Note: Native FP8 Tensor Cores require NVIDIA Ada/Hopper/Blackwell architecture.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Step 1: Load base CLIP-ViT model
    print("\n1. Loading pretrained CLIP-ViT-L-14 vision encoder...")
    model = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-large-patch14").to(device)

    # Step 2: Get calibrated data slice (128 images from CIFAR-100)
    print("\n2. Preparing calibration dataloader...")
    calib_loader = get_calibration_dataloader(dataset_type="cifar100", num_samples=128, batch_size=32)

    # Step 3: Run PTQ with ModelOpt
    print("\n3. Quantizing to FP8 with ModelOpt...")
    def calib_fn(m):
        with torch.no_grad():
            for batch in calibration_loop(calib_loader, device):
                m(batch)

    quantized_model = quantize_model_fp8(model, calib_fn)
    print("\nDone! Quantized model ready for TensorRT export.")

if __name__ == "__main__":
    main()
