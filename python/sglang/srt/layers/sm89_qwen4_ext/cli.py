"""One-command launcher for Qwen4-35B-A3B-FP8 on RTX 4090 48GB (SGLang P7-Turbo)."""

from __future__ import annotations

import argparse
import os
import sys

DEFAULT_SM89_ENV: dict[str, str] = {
    "PYTHONUNBUFFERED": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "SGLANG_QWEN4_ONLINE_FP8_DENSE": "0",
    "SGLANG_QWEN4_ONLINE_FP8_MSE": "0",
    "SGLANG_QWEN4_SM89_MOE": "1",
    "SGLANG_QWEN4_SM89_MOE_V5": "1",
    "SGLANG_QWEN4_SM89_QSA": "1",
    "SGLANG_QWEN4_SM89_QSA_TC_DEC": "1",
    "SGLANG_QSA_LAZY_HOST_KV": "0",
    "SGLANG_QSA_HOST_KV_SLOTS": "1048576",
    "SGLANG_ENABLE_DFLASH_DRAFT_KV_RING": "1",
    "SGLANG_QWEN4_SM89_HC": "1",
    "SGLANG_QWEN4_SM89_HC_FP8": "0",
    "SGLANG_QWEN4_SM89_HC_V2": "1",
    "SGLANG_QWEN4_SM89_HC_V4": "1",
    "SGLANG_QWEN4_SM89_GDN": "0",
    "SGLANG_QWEN4_FP8_LM_HEAD": "0",
    "SGLANG_QWEN4_SM89_DFLASH_TC": "1",
    "SGLANG_QWEN4_SM89_DFLASH_ATTN": "1",
    "SGLANG_QWEN4_SM89_BF16_GEMV": "1",
    "SGLANG_QWEN4_SM89_BF16_LT": "1",
    "SGLANG_QWEN4_SM89_FLASHQLA_GDN": "1",
    "SGLANG_QWEN4_SM89_FUSED_SWIGLU_QUANT": "1",
    "SGLANG_OPT_DFLASH_AUX_GRAPH": "0",
    "SGLANG_OPT_DFLASH_COMMIT_METADATA": "0",
    "SGLANG_OPT_DFLASH_AUX_OVERLAP": "0",
    "SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH": "0",
    "SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY": "1",
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sglang-qwen4-4090",
        description="Launch Qwen4-35B-A3B-FP8 on RTX 4090 48GB with SM89 P1-P8 + ReplaySSM + DFlash2-FP8 + NVFP4 Radix Prefix Cache & Memory HiCache (665K GPU / 2.66M L1+L2).",
    )
    parser.add_argument("--model-path", required=True, help="Path to Qwen4-35B-A3B-FP8 weights")
    parser.add_argument("--draft-model-path", required=True, help="Path to Qwen4-35B-A3B-Dflash2-FP8 weights")
    parser.add_argument("--served-model-name", default="Qwen4-35B-A3B-FP8")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--mem-fraction-static", type=float, default=0.93)
    parser.add_argument("--chunked-prefill-size", type=int, default=8192)
    parser.add_argument("--max-running-requests", type=int, default=10)
    parser.add_argument("--max-mamba-cache-size", type=int, default=48, help="GPU Mamba state slots (48 for HiCache/Radix, 10 with --disable-radix-cache)")
    parser.add_argument("--hicache-ratio", type=float, default=3.0, help="Host RAM HiCache size ratio vs GPU KV/Mamba (0 to disable HiCache)")
    parser.add_argument("--disable-radix-cache", action="store_true", help="Disable Radix Prefix Cache (for max Lazy-Host UVA capacity)")
    parser.add_argument("--context-length", type=int, default=1048576)
    parser.add_argument("--host-kv-slots", type=int, default=1048576, help="Lazy-pinned host UVA cold NVFP4 KV slots (when HiCache is disabled)")
    args, extra_args = parser.parse_known_args(argv)

    env = os.environ.copy()
    for k, v in DEFAULT_SM89_ENV.items():
        env.setdefault(k, v)
    env["SGLANG_QSA_HOST_KV_SLOTS"] = str(args.host_kv_slots)
    env.setdefault("CUDA_HOME", "/usr/local/cuda")

    replay_args: list[str] = (
        []
        if "--enable-linear-replayssm-spec" in extra_args
        else ["--enable-linear-replayssm-spec"]
    )

    if args.disable_radix_cache:
        cache_args: list[str] = [
            "--disable-radix-cache",
            "--max-mamba-cache-size",
            str(args.max_mamba_cache_size),
        ]
    else:
        cache_args = [
            "--mamba-radix-cache-strategy",
            "extra_buffer_lazy",
            "--max-mamba-cache-size",
            str(args.max_mamba_cache_size),
        ]
        if args.hicache_ratio > 0:
            cache_args.extend(
                [
                    "--enable-hierarchical-cache",
                    "--hicache-ratio",
                    str(args.hicache_ratio),
                    "--hicache-size",
                    "0",
                    "--hicache-write-policy",
                    "write_through",
                    "--hicache-mem-layout",
                    "page_first",
                    "--hicache-io-backend",
                    "kernel",
                ]
            )

    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        args.model_path,
        "--trust-remote-code",
        "--served-model-name",
        args.served_model_name,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--context-length",
        str(args.context_length),
        "--max-running-requests",
        str(args.max_running_requests),
        "--kv-cache-dtype",
        "fp4_e4m3_block16",
        "--qsa-indexer-dtype",
        "fp8_e4m3",
        "--mamba-ssm-dtype",
        "bfloat16",
        "--linear-attn-backend",
        "triton",
        "--attention-backend",
        "triton",
        "--moe-runner-backend",
        "triton",
        "--ple-offload-embedding",
        "--ple-offload-backend",
        "pinned",
        "--mem-fraction-static",
        str(args.mem_fraction_static),
        "--chunked-prefill-size",
        str(args.chunked_prefill_size),
        *replay_args,
        *cache_args,
        "--cuda-graph-backend-prefill",
        "disabled",
        "--cuda-graph-backend-decode",
        "full",
        "--cuda-graph-bs-decode",
        "1",
        "2",
        "4",
        "6",
        "8",
        "10",
        "--speculative-algorithm",
        "DFLASH",
        "--speculative-draft-model-path",
        args.draft_model_path,
        "--speculative-num-draft-tokens",
        "8",
        "--speculative-draft-kv-cache-dtype",
        "bfloat16",
        "--reasoning-parser",
        "qwen4",
        "--tool-call-parser",
        "qwen4",
        "--enable-metrics",
        *extra_args,
    ]
    os.execvpe(sys.executable, cmd, env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
