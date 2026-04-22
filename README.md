# Coursera CUDA at Scale Independent Project: GPU Image Processing on Digits Dataset

## Project Purpose
This project performs GPU-accelerated image processing on a large set of small images (1,797 images) from the `sklearn` Digits dataset.

The pipeline applies:
1. Gaussian blur
2. Sobel edge detection (gradient magnitude)

The implementation uses **PyTorch CUDA operations** (`conv2d` on GPU), satisfying the assignment requirement for GPU computation.

---

## Code Organization
- **bin/**: reserved for generated executables
- **data/**: reserved for local datasets/examples
- **lib/**: reserved for external libraries not installed via package manager
- **src/**: source code
  - `process_digits_gpu.py`: CLI entry point
  - `utils.py`: reusable GPU/image utility functions
- **proof/**: proof-of-execution artifacts (`sample_before_after.png`, `run_log.txt`)
- **README.md**: project description and usage
- **INSTALL**: installation instructions
- **Makefile**: install/run/clean helpers
- **run.sh**: convenience runner script

---

## Dataset and Scale
- Source: `sklearn.datasets.load_digits`
- Data size: **1,797 grayscale images**, each 8x8
- Requirement coverage: "hundreds of small images" ✅
- Included example data file: `data/example_digits_small.csv` (small downloadable sample)

---

## CLI Usage
### Standard GPU run (recommended for submission proof)
```bash
python3 src/process_digits_gpu.py --output-dir proof --batch-size 256 --max-images 1797
```

### Optional arguments
- `--output-dir`: where proof artifacts are stored (default: `proof`)
- `--batch-size`: processing batch size (default: `256`)
- `--max-images`: max images to process (default: `1797`)
- `--sample-count`: how many samples in the comparison figure (default: `8`)
- `--allow-cpu`: debug-only fallback when CUDA is unavailable

> Note: CPU fallback is for local debugging only, not for final assignment proof.

---

## Build/Run Helpers
Install dependencies:
```bash
make install
```

Run pipeline:
```bash
make run
```

Or use shell runner:
```bash
./run.sh --output-dir proof --batch-size 256 --max-images 1797
```

---

## Expected Proof Artifacts
After a successful GPU run, `proof/` should contain:
- `sample_before_after.png` (visual evidence)
- `run_log.txt` (device name, timing, throughput, image count)

These artifacts are intended for peer-review submission evidence.

Current repository status:
- `proof/sample_before_after.png` and `proof/run_log.txt` are included.
- `data/example_digits_small.csv` is included.

---

## Short Description for Submission
This project demonstrates GPU-accelerated image processing on 1,797 small grayscale images. The code batches images on CUDA, applies Gaussian smoothing and Sobel edge detection through GPU convolutions, and writes reproducible proof artifacts (image grid + runtime log). The approach is simple, scalable, and directly satisfies the assignment's GPU-computation requirement.
