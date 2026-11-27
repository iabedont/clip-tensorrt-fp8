"""
Unit tests for clip-tensorrt-fp8 pipeline components (stdlib unittest + pytest compatible).
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from clip_trt_fp8.calibration import (
    BatchedCalibrationDataReader,
    ImageFolderCalibrationDataset,
    get_calibration_numpy,
    get_clip_transform,
)
from clip_trt_fp8.model import (
    compute_sha256,
    verify_sha256_sidecar,
    write_sha256_sidecar,
)
from clip_trt_fp8.quantizer import check_cuda_fp8_support
from clip_trt_fp8.visualizer import generate_charts


class TestClipTensorRTFP8(unittest.TestCase):
    def test_clip_transform_shape_and_dtype(self):
        transform = get_clip_transform(224)
        dummy_img = Image.new("RGB", (300, 400), color=(128, 128, 128))
        tensor = transform(dummy_img)
        self.assertEqual(tuple(tensor.shape), (3, 224, 224))
        self.assertEqual(tensor.dtype, torch.float32)

    def test_image_folder_calibration_and_numpy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx in range(5):
                img = Image.new("RGB", (64, 64), color=(idx * 40, 100, 150))
                img.save(root / f"img_{idx}.png")
            # Corrupt file should gracefully return fallback zero tensor
            (root / "corrupt.png").write_bytes(b"not-a-valid-png")

            ds = ImageFolderCalibrationDataset(root, max_samples=4, seed=42)
            self.assertEqual(len(ds), 4)
            loader = DataLoader(ds, batch_size=2, shuffle=False)
            calib = get_calibration_numpy(loader, dtype=np.float16)
            self.assertIn("pixel_values", calib)
            self.assertEqual(calib["pixel_values"].shape, (4, 3, 224, 224))
            self.assertEqual(calib["pixel_values"].dtype, np.float16)

            reader = BatchedCalibrationDataReader(loader, dtype=np.float16)
            first = reader.get_first()
            self.assertEqual(first["pixel_values"].shape, (2, 3, 224, 224))
            batches = []
            while True:
                item = reader.get_next()
                if item is None:
                    break
                self.assertEqual(item["pixel_values"].shape, (2, 3, 224, 224))
                self.assertEqual(item["pixel_values"].dtype, np.float16)
                batches.append(item)
            self.assertEqual(len(batches), 2)
            reader.rewind()
            self.assertIsNotNone(reader.get_next())

    def test_sha256_sidecar_verification_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "artifact.bin"
            target.write_bytes(b"tensorrt-fp8-test-payload")

            self.assertFalse(verify_sha256_sidecar(target))
            digest = compute_sha256(target)
            self.assertEqual(len(digest), 64)

            sidecar = write_sha256_sidecar(target)
            self.assertTrue(sidecar.exists())
            self.assertTrue(verify_sha256_sidecar(target))

            # Tamper with artifact
            target.write_bytes(b"tampered-payload")
            with self.assertRaises(ValueError):
                verify_sha256_sidecar(target)

    def test_visualizer_generates_charts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mock_results = {
                "hardware": {"gpu_name": "Test GPU"},
                "engines": {"fp16_mb": 580.0, "fp8_mb": 300.0, "size_reduction_pct": 48.3},
                "latency_benchmarks": [
                    {
                        "batch_size": 1,
                        "fp16": {"mean_ms": 8.0, "std_ms": 0.2, "throughput_fps": 125.0},
                        "fp8": {"mean_ms": 5.0, "std_ms": 0.1, "throughput_fps": 200.0},
                        "speedup": 1.6,
                    },
                    {
                        "batch_size": 8,
                        "fp16": {"mean_ms": 30.0, "std_ms": 0.5, "throughput_fps": 266.7},
                        "fp8": {"mean_ms": 18.0, "std_ms": 0.3, "throughput_fps": 444.4},
                        "speedup": 1.67,
                    },
                ],
                "evaluation": {
                    "fp16": {"top1_acc": 73.3, "top5_acc": 92.1, "top1_ci95": 0.87},
                    "fp8": {"top1_acc": 73.1, "top5_acc": 91.9, "top1_ci95": 0.87},
                    "mean_cosine_similarity": 0.9942,
                },
            }
            json_path = root / "results.json"
            json_path.write_text(json.dumps(mock_results), encoding="utf-8")

            charts = generate_charts(json_path, root / "charts")
            self.assertEqual(len(charts), 2)
            for c in charts:
                self.assertTrue(c.exists())
                self.assertGreater(c.stat().st_size, 1000)

    def test_cuda_detection_returns_bool(self):
        self.assertIsInstance(check_cuda_fp8_support(), bool)

    def test_cli_help_subcommands(self):
        subcommands = ["check-gpu", "export", "quantize", "build", "benchmark", "eval", "visualize", "pipeline"]
        for sub in subcommands:
            proc = subprocess.run(
                [sys.executable, "-m", "clip_trt_fp8.cli", sub, "--help"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, f"CLI help failed for {sub}: {proc.stderr}")


if __name__ == "__main__":
    unittest.main()
