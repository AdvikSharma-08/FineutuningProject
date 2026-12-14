#!/usr/bin/env python3
"""Report whether this environment can see the NVIDIA GPU through PyTorch."""

import platform
import subprocess

import torch


print(f"Python: {platform.python_version()}")
print(f"PyTorch: {torch.__version__}")
print(f"PyTorch CUDA runtime: {torch.version.cuda}")
print(f"CUDA available to PyTorch: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        print(
            f"GPU {index}: {properties.name}; "
            f"{properties.total_memory / (1024**3):.2f} GiB VRAM; "
            f"compute capability {properties.major}.{properties.minor}"
        )

try:
    result = subprocess.run(
        ["nvidia-smi"], capture_output=True, check=False, text=True, timeout=10
    )
    print("nvidia-smi:")
    print(result.stdout.strip() or result.stderr.strip() or f"exit code {result.returncode}")
except (FileNotFoundError, subprocess.TimeoutExpired):
    print("nvidia-smi: not available")
