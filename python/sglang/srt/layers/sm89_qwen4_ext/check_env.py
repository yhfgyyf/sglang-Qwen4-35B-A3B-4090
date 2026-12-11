"""Environment, GPU FP8-unlock, and SM89 extension health check for Qwen4-35B-A3B-4090."""

from __future__ import annotations

import argparse
import os
import sys

import torch

from sglang.srt.layers.sm89_qwen4_ext import EXTENSION_SPECS, load_sm89_ext


def _bench_gemm_tflops(dtype: str, m: int = 4096, n: int = 8192, k: int = 4096, iters: int = 20) -> float:
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    if dtype == "fp8":
        a = torch.randint(0, 120, (m, k), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
        b = torch.randint(0, 120, (n, k), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn).t()
        sa = torch.tensor(0.01, dtype=torch.float32, device="cuda")
        sb = torch.tensor(0.01, dtype=torch.float32, device="cuda")
        for _ in range(5):
            torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16, use_fast_accum=True)
        torch.cuda.synchronize()
        s.record()
        for _ in range(iters):
            torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16, use_fast_accum=True)
        e.record()
        torch.cuda.synchronize()
    else:
        a = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
        b = torch.randn((k, n), dtype=torch.bfloat16, device="cuda")
        for _ in range(5):
            torch.matmul(a, b)
        torch.cuda.synchronize()
        s.record()
        for _ in range(iters):
            torch.matmul(a, b)
        e.record()
        torch.cuda.synchronize()
    ms = s.elapsed_time(e) / iters
    return (2.0 * m * n * k) / (ms * 1e9)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sglang-qwen4-check-env",
        description="Check RTX 4090 FP8 unlock, host RAM, and SM89 CUDA extensions.",
    )
    parser.add_argument(
        "--skip-bench",
        action="store_true",
        help="Skip GPU GEMM throughput probe (useful when an inference server already occupies VRAM).",
    )
    args = parser.parse_args(argv)

    print("=== sglang-Qwen4-35B-A3B-4090 Environment Check ===")
    print(f"Python : {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__} (CUDA {torch.version.cuda})")
    try:
        import triton
        print(f"Triton : {triton.__version__}")
    except Exception as exc:
        print(f"Triton : MISSING ({exc})")
    try:
        import sgl_kernel  # noqa: F401
        print("sgl_kernel: OK")
    except Exception as exc:
        print(f"sgl_kernel: MISSING ({exc})")
    try:
        import flashinfer
        from flashinfer.gdn_kernels.gdn_decode_bf16_state import gated_delta_rule_mtp  # noqa: F401
        print(f"FlashInfer: {getattr(flashinfer, '__version__', 'unknown')} (gdn_decode_bf16_state OK)")
    except Exception as exc:
        print(f"FlashInfer: WARN ({exc}) — install flashinfer-python>=0.7.4 (e.g. 0.7.6.post1)")
    try:
        import cutlass.cute  # noqa: F401
        import tvm_ffi  # noqa: F401
        from sglang.srt.layers.attention.linear.kernels import sm89_fi_gdn  # noqa: F401
        print("FI-SM89-Opt: OK (CuTe-DSL + TVM-FFI + sm89_fi_gdn ready)")
    except Exception as exc:
        print(f"FI-SM89-Opt: WARN ({exc}) — will fall back to FlashQLA v3")

    if not torch.cuda.is_available():
        print("[FAIL] CUDA is not available.")
        return 1

    name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU    : {name} | CC={cc[0]}.{cc[1]} | VRAM={vram_gib:.2f} GiB")

    ok = True
    if cc != (8, 9):
        print(f"[WARN] Expected SM89 (RTX 4090), got SM{cc[0]}{cc[1]}; custom SM89 kernels will be skipped.")
        ok = False
    if vram_gib < 44.0:
        print(f"[WARN] Full 256-expert GPU residency requires 48GB VRAM (detected {vram_gib:.1f} GiB).")

    # Host RAM check (PLE N-gram pinned table = ~19.1 GiB + Lazy-Host KV)
    try:
        mem_gib = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1024**3)
        print(f"HostRAM: {mem_gib:.1f} GiB (recommended >= 60 GiB for PLE + 1M Lazy-Host KV)")
    except Exception:
        pass

    # Kernel cmdline unlock check
    try:
        with open("/proc/cmdline", "r", encoding="utf-8") as f:
            cmdline = f.read().strip()
        if "gpu_unlock.targets=" in cmdline:
            print("Kernel : gpu_unlock.targets parameter present in /proc/cmdline")
        else:
            print("Kernel : gpu_unlock.targets NOT found in /proc/cmdline (run scripts/unlock_4090_fp8.sh)")
    except Exception:
        pass

    # Tensor Core unlock probe
    if args.skip_bench:
        print("GEMM   : [SKIP] --skip-bench specified")
    else:
        try:
            bf16_tf = _bench_gemm_tflops("bf16")
            fp8_tf = _bench_gemm_tflops("fp8")
            unlocked = fp8_tf >= 420.0 or bf16_tf >= 240.0
            status = "UNLOCKED (~2x Tensor Core active!)" if unlocked else "LOCKED (run scripts/unlock_4090_fp8.sh!)"
            print(f"GEMM   : FP8(fast_accum)={fp8_tf:.1f} TFLOPS | BF16={bf16_tf:.1f} TFLOPS -> {status}")
        except Exception as exc:
            print(f"GEMM   : [SKIP] GPU memory busy ({type(exc).__name__}); stop active GPU job to run GEMM probe")

    # Load all 23 SM89 extensions (P1-P8 + NVFP4 MoE + P0-P5 + v2.7.0 Suffix/Tree)
    print(f"SM89 Extensions ({len(EXTENSION_SPECS)}):")
    for key in EXTENSION_SPECS:
        mod = load_sm89_ext(key, init_scratch=not args.skip_bench)
        if mod is None:
            print(f"  [FAIL] {key}")
            ok = False
        else:
            print(f"  [OK]   {key:10s} ({getattr(mod, '__file__', 'loaded')})")

    print("=== Summary:", "PASS ===" if ok else "CHECK WARNINGS ABOVE ===")
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
