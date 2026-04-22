#!/usr/bin/env bash
set -euo pipefail

python3 src/process_digits_gpu.py "$@"
