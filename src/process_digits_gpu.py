"""GPU image processing pipeline for the sklearn digits dataset.

This script performs Gaussian blur and Sobel edge detection on hundreds
of small images using GPU computation via PyTorch CUDA operations.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from utils import (
    RunStats,
    load_digits_tensor,
    process_images_gpu,
    save_before_after_grid,
    write_run_log,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="GPU processing for sklearn digits.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("proof"),
        help="Directory to store proof artifacts.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Batch size for GPU processing.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=1797,
        help="Maximum number of images to process.",
    )
    parser.add_argument(
        "--sample-count",
        type=int,
        default=8,
        help="Number of samples to show in the output comparison image.",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow CPU fallback for local debugging when CUDA is unavailable.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the complete processing pipeline and save proof artifacts."""
    args = parse_args()

    has_cuda = torch.cuda.is_available()
    if not has_cuda and not args.allow_cpu:
        print("CUDA GPU is required for assignment proof. Use --allow-cpu only for debugging.")
        return 1

    device = torch.device("cuda" if has_cuda else "cpu")
    device_name = torch.cuda.get_device_name(0) if has_cuda else "CPU (debug mode)"

    images = load_digits_tensor(max_images=args.max_images)

    start = time.perf_counter()
    processed = process_images_gpu(images, device=device, batch_size=args.batch_size)
    if has_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start

    image_count = int(processed.size(0))
    images_per_second = image_count / elapsed if elapsed > 0 else 0.0

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    before_after_path = output_dir / "sample_before_after.png"
    run_log_path = output_dir / "run_log.txt"

    save_before_after_grid(
        originals=images,
        processed=processed,
        output_path=before_after_path,
        sample_count=args.sample_count,
    )

    stats = RunStats(
        image_count=image_count,
        batch_size=args.batch_size,
        elapsed_seconds=elapsed,
        images_per_second=images_per_second,
        device_name=device_name,
    )
    write_run_log(
        log_path=run_log_path,
        stats=stats,
        extra={
            "Operation": "Gaussian blur + Sobel edge magnitude",
            "Dataset": "sklearn.datasets.load_digits",
            "Output image": str(before_after_path),
            "GPU enabled": str(has_cuda),
        },
    )

    print(f"Saved: {before_after_path}")
    print(f"Saved: {run_log_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
