"""
Unit tests for clip-tensorrt-fp8 pipeline components.
"""

import pytest
import torch
import torch.nn as nn
from clip_trt_fp8.calibration import get_clip_transform, CLIP_MEAN, CLIP_STD
from clip_trt_fp8.quantizer import check_cuda_fp8_support

def test_clip_transform_shape():
    """Verify that transform generates expected tensor shape (3, 224, 224)."""
    from PIL import Image
    transform = get_clip_transform(224)
    dummy_img = Image.new("RGB", (300, 400), color=(128, 128, 128))
    tensor = transform(dummy_img)
    
    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype == torch.float32

def test_cuda_detection():
    """Verify GPU check executes without exception."""
    result = check_cuda_fp8_support()
    assert isinstance(result, bool)
