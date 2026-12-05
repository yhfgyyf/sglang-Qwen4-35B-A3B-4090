#!/usr/bin/env python3
"""Build all 12 SM89 CUDA extensions for the current Python/PyTorch/CUDA environment."""
from sglang.srt.layers.sm89_qwen4_ext.build import main

if __name__ == "__main__":
    raise SystemExit(main())
