"""
Publication-grade chart generator for TensorRT FP16 vs FP8 benchmarks.
"""

import json
from pathlib import Path
from typing import List, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rich.console import Console

console = Console()

FP16_COLOR = "#2563EB"
FP8_COLOR = "#10B981"
TEXT_COLOR = "#1E293B"
GRID_COLOR = "#E2E8F0"


def generate_charts(
    results_json_path: Union[str, Path],
    output_dir: Union[str, Path],
) -> List[Path]:
    """Generates latency_throughput.png and size_accuracy.png from benchmark_results.json."""
    results_path = Path(results_json_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(results_path.read_text(encoding="utf-8"))
    benchmarks = data.get("latency_benchmarks", [])
    if not benchmarks:
        raise ValueError(f"No latency_benchmarks found in {results_path}")

    gpu_name = data.get("hardware", {}).get("gpu_name", "NVIDIA GPU")
    created_files: List[Path] = []

    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": TEXT_COLOR,
        "text.color": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "font.size": 10,
    })

    # ── Chart 1: Latency & Throughput across Batch Sizes ──
    batches = [b["batch_size"] for b in benchmarks]
    x = np.arange(len(batches))
    width = 0.36

    fp16_lat = [b["fp16"]["mean_ms"] for b in benchmarks]
    fp16_std = [b["fp16"]["std_ms"] for b in benchmarks]
    fp8_lat = [b["fp8"]["mean_ms"] for b in benchmarks]
    fp8_std = [b["fp8"]["std_ms"] for b in benchmarks]

    fp16_fps = [b["fp16"]["throughput_fps"] for b in benchmarks]
    fp8_fps = [b["fp8"]["throughput_fps"] for b in benchmarks]
    speedups = [b["speedup"] for b in benchmarks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=300)
    fig.suptitle(
        f"CLIP-ViT-L-14 TensorRT Performance: FP16 vs FP8 ({gpu_name})",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Latency (lower is better)
    bars1_16 = ax1.bar(x - width / 2, fp16_lat, width, yerr=fp16_std, capsize=4, label="FP16 Baseline", color=FP16_COLOR)
    bars1_8 = ax1.bar(x + width / 2, fp8_lat, width, yerr=fp8_std, capsize=4, label="FP8 Quantized", color=FP8_COLOR)
    ax1.set_title("Pure GPU Kernel Latency (ms, lower is better)", fontweight="bold", pad=10)
    ax1.set_xlabel("Batch Size")
    ax1.set_ylabel("Latency (ms)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(b) for b in batches])
    ax1.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.legend(frameon=False)

    for bar in bars1_16:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h * 1.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    for bar in bars1_8:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h * 1.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Panel B: Throughput (higher is better)
    bars2_16 = ax2.bar(x - width / 2, fp16_fps, width, label="FP16 Baseline", color=FP16_COLOR)
    bars2_8 = ax2.bar(x + width / 2, fp8_fps, width, label="FP8 Quantized", color=FP8_COLOR)
    ax2.set_title("Throughput (Images/sec, higher is better)", fontweight="bold", pad=10)
    ax2.set_xlabel("Batch Size")
    ax2.set_ylabel("Throughput (FPS)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(b) for b in batches])
    ax2.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.legend(frameon=False)

    max_fps = max(max(fp16_fps), max(fp8_fps))
    ax2.set_ylim(0, max_fps * 1.18)
    for bar, spd in zip(bars2_8, speedups):
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            h + max_fps * 0.02,
            f"{h:.0f}\n({spd:.2f}×)",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
            color="#047857",
        )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    lat_chart = out_dir / "latency_throughput.png"
    fig.savefig(lat_chart, dpi=300)
    plt.close(fig)
    created_files.append(lat_chart)

    # ── Chart 2: Engine Size & Zero-Shot Accuracy ──
    engines = data.get("engines", {})
    eval_data = data.get("evaluation")

    fig2, axes = plt.subplots(1, 2 if eval_data else 1, figsize=(12 if eval_data else 6, 4.8), dpi=300)
    ax_size = axes[0] if eval_data else axes

    fp16_mb = engines.get("fp16_mb", 0.0)
    fp8_mb = engines.get("fp8_mb", 0.0)
    red_pct = engines.get("size_reduction_pct", 0.0)

    size_bars = ax_size.bar(["FP16 Engine", "FP8 Engine"], [fp16_mb, fp8_mb], width=0.48, color=[FP16_COLOR, FP8_COLOR])
    ax_size.set_title("Compiled TensorRT Engine Footprint (MB)", fontweight="bold", pad=10)
    ax_size.set_ylabel("Size (MB)")
    ax_size.set_ylim(0, max(fp16_mb, fp8_mb, 1.0) * 1.22)
    ax_size.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.8)
    ax_size.set_axisbelow(True)

    for i, bar in enumerate(size_bars):
        h = bar.get_height()
        label = f"{h:.1f} MB" if i == 0 else f"{h:.1f} MB (-{red_pct:.1f}%)"
        ax_size.text(
            bar.get_x() + bar.get_width() / 2,
            h + max(fp16_mb, fp8_mb, 1.0) * 0.03,
            label,
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold" if i == 1 else "normal",
        )

    if eval_data:
        ax_acc = axes[1]
        metrics = ["Top-1 Accuracy", "Top-5 Accuracy"]
        ax_x = np.arange(len(metrics))
        vals16 = [eval_data["fp16"]["top1_acc"], eval_data["fp16"]["top5_acc"]]
        vals8 = [eval_data["fp8"]["top1_acc"], eval_data["fp8"]["top5_acc"]]
        errs16 = [eval_data["fp16"]["top1_ci95"], 0.0]
        errs8 = [eval_data["fp8"]["top1_ci95"], 0.0]

        b16 = ax_acc.bar(ax_x - width / 2, vals16, width, yerr=errs16, capsize=4, label="FP16 Baseline", color=FP16_COLOR)
        b8 = ax_acc.bar(ax_x + width / 2, vals8, width, yerr=errs8, capsize=4, label="FP8 Quantized", color=FP8_COLOR)
        cos_sim = eval_data.get("mean_cosine_similarity", 0.0)
        ax_acc.set_title(
            f"CIFAR-100 Zero-Shot Accuracy (Cosine Sim: {cos_sim:.4f})",
            fontweight="bold",
            pad=10,
        )
        ax_acc.set_ylabel("Accuracy (%)")
        ax_acc.set_xticks(ax_x)
        ax_acc.set_xticklabels(metrics)
        ax_acc.set_ylim(0, 114)
        ax_acc.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.8)
        ax_acc.set_axisbelow(True)
        ax_acc.legend(frameon=True, facecolor="white", framealpha=0.95, edgecolor="#CBD5E1", loc="upper left")

        for bar in list(b16) + list(b8):
            h = bar.get_height()
            ax_acc.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5)

    plt.tight_layout()
    size_chart = out_dir / "size_accuracy.png"
    fig2.savefig(size_chart, dpi=300)
    plt.close(fig2)
    created_files.append(size_chart)

    console.print(f"[bold green]Generated {len(created_files)} charts in {out_dir}[/bold green]")
    return created_files
