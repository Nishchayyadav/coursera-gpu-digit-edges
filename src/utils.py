"""Utility functions for GPU image processing on sklearn digits data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as f
from sklearn.datasets import load_digits


@dataclass
class RunStats:
    """Execution statistics for one pipeline run."""

    image_count: int
    batch_size: int
    elapsed_seconds: float
    images_per_second: float
    device_name: str


def load_digits_tensor(max_images: int | None = None) -> torch.Tensor:
    """Load sklearn digits as a 4D tensor [N, 1, H, W] in range [0, 1]."""
    digits = load_digits()
    images = digits.images.astype(np.float32) / 16.0

    if max_images is not None:
        images = images[:max_images]

    tensor = torch.from_numpy(images).unsqueeze(1)
    return tensor


def _make_kernels(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create Gaussian and Sobel kernels on the target device."""
    gaussian = torch.tensor(
        [[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]],
        device=device,
        dtype=torch.float32,
    ) / 16.0

    sobel_x = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=device,
        dtype=torch.float32,
    )

    sobel_y = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=device,
        dtype=torch.float32,
    )

    return (
        gaussian.view(1, 1, 3, 3),
        sobel_x.view(1, 1, 3, 3),
        sobel_y.view(1, 1, 3, 3),
    )


def process_images_gpu(images: torch.Tensor, device: torch.device, batch_size: int) -> torch.Tensor:
    """Apply Gaussian blur + Sobel edge magnitude on GPU in batches."""
    gaussian, sobel_x, sobel_y = _make_kernels(device)
    outputs = []

    for start in range(0, images.size(0), batch_size):
        end = start + batch_size
        batch = images[start:end].to(device, non_blocking=True)

        blurred = f.conv2d(batch, gaussian, padding=1)
        grad_x = f.conv2d(blurred, sobel_x, padding=1)
        grad_y = f.conv2d(blurred, sobel_y, padding=1)

        edges = torch.sqrt(grad_x * grad_x + grad_y * grad_y + 1e-8)

        per_image_max = edges.amax(dim=(2, 3), keepdim=True).clamp_min(1e-8)
        normalized_edges = (edges / per_image_max).clamp(0.0, 1.0)

        outputs.append(normalized_edges.detach().cpu())

    return torch.cat(outputs, dim=0)


def save_before_after_grid(
    originals: torch.Tensor,
    processed: torch.Tensor,
    output_path: Path,
    sample_count: int = 8,
) -> None:
    """Save a 2-row grid with original and processed images."""
    sample_count = min(sample_count, originals.size(0), processed.size(0))

    fig, axes = plt.subplots(2, sample_count, figsize=(2 * sample_count, 4))
    if sample_count == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for idx in range(sample_count):
        axes[0, idx].imshow(originals[idx, 0], cmap="gray")
        axes[0, idx].set_title(f"Orig {idx}")
        axes[0, idx].axis("off")

        axes[1, idx].imshow(processed[idx, 0], cmap="gray")
        axes[1, idx].set_title(f"Edge {idx}")
        axes[1, idx].axis("off")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def write_run_log(log_path: Path, stats: RunStats, extra: Dict[str, str]) -> None:
    """Write human-readable run details for proof-of-execution."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "GPU Image Processing Run Log",
        "=" * 40,
        f"Device: {stats.device_name}",
        f"Total images: {stats.image_count}",
        f"Batch size: {stats.batch_size}",
        f"Elapsed seconds: {stats.elapsed_seconds:.6f}",
        f"Images/second: {stats.images_per_second:.2f}",
    ]

    for key, value in extra.items():
        lines.append(f"{key}: {value}")

    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
