"""CLI builder to compile all 23 SM89 CUDA extensions for Qwen4-35B-A3B (NVFP4 & FP8, DMTP & DFlash2 & Native MTP) on RTX 4090."""

from __future__ import annotations

import argparse
import time

from sglang.srt.layers.sm89_qwen4_ext import EXTENSION_SPECS, build_sm89_ext


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build all SM89 CUDA extensions for Qwen4-35B-A3B-4090")
    parser.add_argument(
        "--into-pkg-lib",
        action="store_true",
        help="Copy built .so files into the package lib/ directory (used for wheel packaging)",
    )
    parser.add_argument("--verbose", action="store_true", help="Show nvcc/ptxas compiler output")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=list(EXTENSION_SPECS.keys()),
        help="Build only selected extension keys",
    )
    args = parser.parse_args(argv)

    keys = args.only or list(EXTENSION_SPECS.keys())
    t0 = time.perf_counter()
    for key in keys:
        ts = time.perf_counter()
        out = build_sm89_ext(key, into_pkg_lib=args.into_pkg_lib, verbose=args.verbose)
        print(f"[OK] {key:10s} -> {out} ({time.perf_counter() - ts:.1f}s)")
    print(f"Built {len(keys)} SM89 extensions in {time.perf_counter() - t0:.1f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
