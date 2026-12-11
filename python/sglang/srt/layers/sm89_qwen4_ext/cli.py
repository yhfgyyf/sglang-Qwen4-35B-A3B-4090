"""One-command launcher for Qwen4-35B-A3B (NVFP4 & FP8) on single RTX 4090 48GB (SM89)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

DEFAULT_SM89_SHARED_ENV: dict[str, str] = {
    "PYTHONUNBUFFERED": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    # Zero online quantization of target model weights
    "SGLANG_QWEN4_ONLINE_FP8_DENSE": "0",
    "SGLANG_QWEN4_ONLINE_FP8_MSE": "0",
    "SGLANG_QWEN4_SM89_HC_FP8": "0",
    # Target 100% lossless native BF16 lm_head; Draft-only Per-Channel MSE FP8 lm_head (-0.5 ms/step)
    "SGLANG_QWEN4_FP8_LM_HEAD": "draft",
    # Shared SM89 P1-P8 + Dec 5 Nsight-guided kernels
    "SGLANG_QWEN4_SM89_QSA": "1",
    "SGLANG_QWEN4_SM89_QSA_TC_DEC": "1",
    "SGLANG_QWEN4_SM89_QSA_PF_V2": "1",
    "SGLANG_QSA_LAZY_HOST_KV": "0",
    "SGLANG_QSA_HOST_KV_SLOTS": "1048576",
    "SGLANG_ENABLE_DFLASH_DRAFT_KV_RING": "1",
    "SGLANG_QWEN4_SM89_HC": "1",
    "SGLANG_QWEN4_SM89_HC_V2": "1",
    "SGLANG_QWEN4_SM89_HC_V4": "1",
    "SGLANG_QWEN4_SM89_GDN": "0",
    "SGLANG_QWEN4_SM89_DFLASH_TC": "1",
    "SGLANG_QWEN4_SM89_DFLASH_ATTN": "1",
    "SGLANG_QWEN4_SM89_BF16_GEMV": "1",
    "SGLANG_QWEN4_SM89_BF16_LT": "1",
    # FlashInfer SM89 GDN (FI-SM89-Opt) with FlashQLA v3 fallback
    "SGLANG_QWEN4_SM89_FI_GDN": "1",
    "SGLANG_QWEN4_SM89_FLASHQLA_GDN": "1",
    # Shared P0-P5 Hardware-Audit Kernels (BF16 cuBLASLt v2 + HC Mix v7/M>=17 + GateUp 64CTA + Fast Logits + GDN Fused Norm + ReplaySSM v8 + Lazy Fold)
    "SGLANG_QWEN4_SM89_BF16_LT_V2": "1",
    "SGLANG_QWEN4_SM89_HC_DEC_V6": "1",
    "SGLANG_QWEN4_SM89_HC_MIN_M": "17",
    "SGLANG_QWEN4_SM89_GATEUP_64": "1",
    "SGLANG_QWEN4_SM89_FAST_LOGITS": "1",
    "SGLANG_QWEN4_SM89_GDN_FUSED_NORM_SPLIT": "1",
    "SGLANG_QWEN4_SM89_LT_LM_HEAD": "1",
    "SGLANG_QWEN4_SM89_REPLAYSSM": "1",
    "SGLANG_QWEN4_SM89_REPLAYSSM_MAX_B": "32",
    "SGLANG_QWEN4_REPLAYSSM_LAZY_FOLD_BF16": "1",
    # v2.3.0..v2.6.0 Roofline Optimizations (FWHT-2048 + 1-Barrier v26 Bit-Exact CS-INT8 Target lm_head & Draft Fused Top-K, WG3-Overlapped GDN Fused Gated RMSNorm [SiLU+Sigmoid] + Startup Prewarm, Persistent NVFP4 MoE Ws-Prefetch, Dual-Stream Async Shared Expert, HC v24/v7, QSA Fused Output Gate + Lossless FWHT-256 INT8/FP8 QSA Prefill V24, BF16 cuBLASLt v2 N=12352)
    "SGLANG_QWEN4_SM89_REPLAYSSM_COMMIT": "1",
    "SGLANG_QWEN4_SM89_HC_OPT2A": "1",
    "SGLANG_QWEN4_SM89_HC_V24": "2",
    "SGLANG_QWEN4_SM89_HC_V7": "2",
    "SGLANG_QWEN4_SM89_HC_DOWN_RED": "4",
    "SGLANG_QWEN4_SM89_GDN_CONV_SPLIT": "1",
    "SGLANG_QWEN4_SM89_FI_GDN_FUSED_NORM": "1",
    "SGLANG_QWEN4_SM89_MOE_SHARED_FUSE": "1",
    "SGLANG_QWEN4_SM89_MOE_ASYNC_SHARED": "1",
    "SGLANG_QWEN4_SM89_CS_LM_HEAD": "1",
    "SGLANG_QWEN4_SM89_QSA_FUSE_GATE": "1",
    "SGLANG_QWEN4_SM89_QSA_PF_V24": "1",
    # Safe DFlash2 CUDA Graph flags
    "SGLANG_OPT_DFLASH_AUX_GRAPH": "0",
    "SGLANG_OPT_DFLASH_COMMIT_METADATA": "0",
    "SGLANG_OPT_DFLASH_AUX_OVERLAP": "0",
    "SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH": "0",
    "SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY": "1",
}

# Backwards-compatible alias kept for callers importing DEFAULT_SM89_ENV directly.
DEFAULT_SM89_ENV: dict[str, str] = {
    **DEFAULT_SM89_SHARED_ENV,
    "SGLANG_QWEN4_SM89_MOE": "1",
    "SGLANG_QWEN4_SM89_MOE_V5": "1",
    "SGLANG_QWEN4_SM89_FP8_MOE_PF": "1",
    "SGLANG_QWEN4_SM89_FP8_MOE_PF_MIN_M": "80",
    "SGLANG_QWEN4_SM89_FP8_MOE_PF_EPI": "1",
    "SGLANG_QWEN4_SM89_MOE_8TOK": "1",
    "SGLANG_QWEN4_SM89_NVFP4_MOE": "0",
    "SGLANG_QWEN4_SM89_FUSED_SWIGLU_QUANT": "1",
}


def _detect_nvfp4(model_path: str, quant_mode: str) -> bool:
    if quant_mode == "nvfp4":
        return True
    if quant_mode == "fp8":
        return False
    p = Path(model_path)
    for cfg_name in ("hf_quant_config.json", "config.json"):
        cfg_path = p / cfg_name
        if cfg_path.is_file():
            try:
                txt = cfg_path.read_text(encoding="utf-8", errors="ignore")
                if "NVFP4" in txt or "nvfp4" in txt:
                    return True
            except OSError:
                pass
    return "nvfp4" in model_path.lower()


def _detect_spec_mode(draft_model_path: str | None, spec_mode: str) -> str:
    if spec_mode in ("dmtp", "dflash2", "mtp"):
        return spec_mode
    if not draft_model_path:
        return "mtp"
    cfg_path = Path(draft_model_path) / "config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8", errors="ignore"))
            dcfg = cfg.get("dflash_config") or {}
            if (
                dcfg.get("mtp_prefix")
                or dcfg.get("mtp_t1_residual")
                or dcfg.get("mtp")
                or dcfg.get("mtp_injection_mode")
            ):
                return "dmtp"
        except Exception:
            pass
    if "dmtp" in draft_model_path.lower():
        return "dmtp"
    return "dflash2"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sglang-qwen4-4090",
        description=(
            "Launch Qwen4-35B-A3B (NVFP4 or FP8, auto-detected) on single RTX 4090 48GB "
            "with 23 SM89 CUDA extensions (incl. lossless GPU Suffix + W=8 Tree Verify + Static W=1 Auto-Bypass), "
            "FI-SM89-Opt FlashInfer SM89 GDN, ReplaySSM v8 + Lazy Fold, "
            "tri-mode speculative decoding (DFlash2-FP8 / DMTP-FP8 / zero-extra-VRAM Native MTP, auto-detected), "
            "and native NVFP4 Radix Prefix Cache / Memory HiCache."
        ),
    )
    parser.add_argument(
        "--model-path",
        required=True,
        help="Path to Qwen4-35B-A3B-NVFP4 or Qwen4-35B-A3B-FP8 weights",
    )
    parser.add_argument(
        "--draft-model-path",
        default=None,
        help="Path to Qwen4-35B-A3B-DMTP-FP8 or Qwen4-35B-A3B-Dflash2-FP8 draft weights (omit for Native MTP mode)",
    )
    parser.add_argument(
        "--quant-mode",
        choices=["auto", "nvfp4", "fp8"],
        default="auto",
        help="Target checkpoint format (default: auto-detect from hf_quant_config.json / model path)",
    )
    parser.add_argument(
        "--spec-mode",
        choices=["auto", "dmtp", "dflash2", "mtp"],
        default="auto",
        help="Speculative mode: dmtp, dflash2, or native mtp (default: auto-detect; mtp when --draft-model-path is omitted)",
    )
    parser.add_argument(
        "--mtp-steps",
        type=int,
        default=3,
        help="Native MTP speculative steps (default: 3, draft_tokens=steps+1=4, topk=1)",
    )
    parser.add_argument(
        "--draft-kv-cache-dtype",
        default=None,
        help="Draft KV cache dtype (default: fp8_e4m3 for DMTP, bfloat16 for DFlash2)",
    )
    parser.add_argument("--served-model-name", default=None)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument(
        "--mem-fraction-static",
        type=float,
        default=None,
        help="Static GPU memory fraction (default: 0.89 NVFP4-DMTP/MTP, 0.91 NVFP4-DFlash2, 0.925 FP8-DFlash2, 0.93 FP8-DMTP/MTP)",
    )
    parser.add_argument("--chunked-prefill-size", type=int, default=8192)
    parser.add_argument(
        "--max-running-requests",
        type=int,
        default=None,
        help="Max concurrent requests (default: 32 for NVFP4, 10 for FP8)",
    )
    parser.add_argument(
        "--max-mamba-cache-size",
        type=int,
        default=None,
        help="GPU Mamba state slots (default: 128 for NVFP4, 48 for FP8)",
    )
    parser.add_argument(
        "--hicache-ratio",
        type=float,
        default=None,
        help="Host RAM HiCache ratio vs GPU KV (default: 0.0 for NVFP4, 3.0 for FP8)",
    )
    parser.add_argument(
        "--disable-radix-cache",
        action="store_true",
        help="Disable Radix Prefix Cache (for max Lazy-Host UVA capacity)",
    )
    parser.add_argument("--context-length", type=int, default=1048576)
    parser.add_argument(
        "--host-kv-slots",
        type=int,
        default=1048576,
        help="Lazy-pinned host UVA cold NVFP4 KV slots (when HiCache is disabled)",
    )
    args, extra_args = parser.parse_known_args(argv)

    is_nvfp4 = _detect_nvfp4(args.model_path, args.quant_mode)
    resolved_spec = _detect_spec_mode(args.draft_model_path, args.spec_mode)
    is_dmtp = resolved_spec == "dmtp"
    is_mtp = resolved_spec == "mtp"
    if not is_mtp and not args.draft_model_path:
        parser.error(f"--draft-model-path is required when --spec-mode={resolved_spec}")

    served_model_name = args.served_model_name or (
        "Qwen4-35B-A3B-NVFP4" if is_nvfp4 else "Qwen4-35B-A3B-FP8"
    )
    default_mem_frac = (
        (0.89 if (is_dmtp or is_mtp) else 0.91)
        if is_nvfp4
        else (0.93 if (is_dmtp or is_mtp) else 0.925)
    )
    mem_fraction_static = (
        args.mem_fraction_static
        if args.mem_fraction_static is not None
        else default_mem_frac
    )
    draft_kv_cache_dtype = args.draft_kv_cache_dtype or (
        "fp8_e4m3" if is_dmtp else "bfloat16"
    )
    max_running_requests = (
        args.max_running_requests
        if args.max_running_requests is not None
        else (32 if is_nvfp4 else 10)
    )
    max_mamba_cache_size = (
        args.max_mamba_cache_size
        if args.max_mamba_cache_size is not None
        else (128 if is_nvfp4 else 48)
    )
    # MXFP8 host HiCache pool does not pack NEXTN/MTP draft KV layers; default to pure VRAM for MTP.
    hicache_ratio = (
        args.hicache_ratio
        if args.hicache_ratio is not None
        else (0.0 if (is_nvfp4 or is_mtp) else 3.0)
    )

    env = os.environ.copy()
    for k, v in DEFAULT_SM89_SHARED_ENV.items():
        env.setdefault(k, v)
    if is_mtp:
        env.setdefault("SGLANG_MTP_OPT_EARLY_SHARE", "1")
        env.setdefault("SGLANG_MTP_OPT_MOE_FP8", "1")
        env.setdefault("SGLANG_MTP_SPLIT_PREFILL_KV_ONLY", "1")
        env.setdefault("SGLANG_MTP_LAST_TOKEN_EXTEND", "1")
        env.setdefault("SGLANG_MTP_FAST_LM_HEAD", "cs_i8")
        env.setdefault("SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING", "1")
        env.setdefault("SGLANG_OPT_SPEC_PACKED_VERIFY_BCAST", "1")
        env.setdefault("SGLANG_DMTP_W4_LMHEAD", "0")
        env.setdefault("SGLANG_DMTP_DRAFT_W4_LM_HEAD", "0")
    elif is_dmtp:
        env.setdefault("SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN", "1")
        env.setdefault("SGLANG_DMTP_LAST_TOKEN_MTP", "1")
        env.setdefault("SGLANG_DMTP_MTP_MOE_QUANT", "fp8")
        env.setdefault("SGLANG_DMTP_W4_LMHEAD", "1")
        env.setdefault("SGLANG_DMTP_DRAFT_W4_LM_HEAD", "1")
        env.setdefault("SGLANG_DMTP_TARGET_SPARSE_VERIFY", "1")
        env.setdefault("SGLANG_DMTP_GQA_SPLITKV", "1")
        env.setdefault("SGLANG_DMTP_DRAFT_FUSIONS", "1")
        env.setdefault("SGLANG_DMTP_MTP_KV_SPLIT", "1")
        env.setdefault("SGLANG_DMTP_DIRECT_VERIFY_KV", "1")
        env.setdefault("SGLANG_DMTP_MTP_MATCH_TARGET_KV", "1")
        env.setdefault("SGLANG_DMTP_SPARSE_ACCEPT", "1")
        env.setdefault("SGLANG_DMTP_HYBRID_SWA_RING", "1")
    else:
        # v2.6.0 S4-a: Enable W4 Group-32 + exact BF16 Top-64 rerank Draft lm_head for M<=192 (B=1..24 speedup; set =0 for +45K extra pure-VRAM KV)
        env.setdefault("SGLANG_DMTP_W4_LMHEAD", "1")
        env.setdefault("SGLANG_DMTP_DRAFT_W4_LM_HEAD", "1")
        # v2.7.0 lossless speculative breakthroughs (100% KL=0):
        # 1) Zero-Sync GPU Suffix Drafter (Mode 1A, min_match=6)
        # 2) SM89 CUDA c=1 W=8 Confidence-Pruned Tree Verify (0 extra MoE BW, 0 extra KV)
        # 3) Lightweight Static W=1 Zero-Sync Auto-Bypass (B>=8 low-accept prose speedup, 0 Coding/HH regression)
        env.setdefault("SGLANG_QWEN4_SUFFIX_DRAFT", "1")
        env.setdefault("SGLANG_QWEN4_SUFFIX_MIN_MATCH", "6")
        env.setdefault("SGLANG_QWEN4_TREE_VERIFY", "1")
        env.setdefault("SGLANG_QWEN4_TREE_BETA", "0.75")
        env.setdefault("SGLANG_QWEN4_AUTO_BYPASS", "1")
        env.setdefault("SGLANG_QWEN4_AUTO_BYPASS_MIN_BS", "8")
    if is_nvfp4:
        env.setdefault("SGLANG_QWEN4_SM89_MOE", "0")
        env.setdefault("SGLANG_QWEN4_SM89_MOE_V5", "0")
        env.setdefault("SGLANG_QWEN4_SM89_FP8_MOE_PF", "0")
        env.setdefault("SGLANG_QWEN4_SM89_MOE_8TOK", "0")
        env.setdefault("SGLANG_QWEN4_SM89_NVFP4_MOE", "1")
        env.setdefault("SGLANG_QWEN4_SM89_NVFP4_MOE_SPLIT", "4")
        env.setdefault("SGLANG_QWEN4_SM89_NVFP4_MOE_SLAB_RED", "1")
        env.setdefault("SGLANG_QWEN4_SM89_NVFP4_PF_V24", "1")
        env.setdefault("SGLANG_QWEN4_SM89_NVFP4_DEC_V24", "1")
        env.setdefault("SGLANG_QWEN4_SM89_FUSED_SWIGLU_QUANT", "0")
    else:
        env.setdefault("SGLANG_QWEN4_SM89_MOE", "1")
        env.setdefault("SGLANG_QWEN4_SM89_MOE_V5", "1")
        env.setdefault("SGLANG_QWEN4_SM89_FP8_MOE_PF", "1")
        env.setdefault("SGLANG_QWEN4_SM89_FP8_MOE_PF_MIN_M", "80")
        env.setdefault("SGLANG_QWEN4_SM89_FP8_MOE_PF_EPI", "1")
        env.setdefault("SGLANG_QWEN4_SM89_MOE_8TOK", "1")
        env.setdefault("SGLANG_QWEN4_SM89_NVFP4_MOE", "0")
        env.setdefault("SGLANG_QWEN4_SM89_FUSED_SWIGLU_QUANT", "1")

    env["SGLANG_QSA_HOST_KV_SLOTS"] = str(args.host_kv_slots)
    env.setdefault("CUDA_HOME", "/usr/local/cuda")

    replay_args: list[str] = []
    if "--enable-linear-replayssm-spec" not in extra_args:
        replay_args.append("--enable-linear-replayssm-spec")
    if "--linear-replayssm-cache-len" not in extra_args:
        replay_args.extend(["--linear-replayssm-cache-len", "32"])

    if args.disable_radix_cache:
        cache_args: list[str] = [
            "--disable-radix-cache",
            "--max-mamba-cache-size",
            str(max_mamba_cache_size),
        ]
    else:
        cache_args = [
            "--mamba-radix-cache-strategy",
            "extra_buffer_lazy",
            "--max-mamba-cache-size",
            str(max_mamba_cache_size),
        ]
        if hicache_ratio > 0:
            cache_args.extend(
                [
                    "--enable-hierarchical-cache",
                    "--hicache-ratio",
                    str(hicache_ratio),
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

    if "--cuda-graph-bs-decode" in extra_args:
        cg_bs_args: list[str] = []
    else:
        base_tiers = (
            (1, 2, 4, 6, 8, 10, 16, 24, 32)
            if max_running_requests > 10
            else (1, 2, 4, 6, 8, 10)
        )
        tiers = [bs for bs in base_tiers if bs <= max_running_requests]
        if max_running_requests not in tiers:
            tiers.append(max_running_requests)
        cg_bs_args = ["--cuda-graph-bs-decode", *(str(x) for x in tiers)]

    if is_mtp:
        spec_args: list[str] = [
            "--speculative-algorithm",
            "NEXTN",
            "--speculative-num-steps",
            str(args.mtp_steps),
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            str(args.mtp_steps + 1),
        ]
    else:
        spec_args = [
            "--speculative-algorithm",
            "DFLASH",
            "--speculative-draft-model-path",
            args.draft_model_path,
            "--speculative-num-draft-tokens",
            "8",
            "--speculative-draft-kv-cache-dtype",
            draft_kv_cache_dtype,
        ]

    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        args.model_path,
        "--trust-remote-code",
        "--served-model-name",
        served_model_name,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--context-length",
        str(args.context_length),
        "--max-running-requests",
        str(max_running_requests),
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
        str(mem_fraction_static),
        "--chunked-prefill-size",
        str(args.chunked_prefill_size),
        *replay_args,
        *cache_args,
        "--cuda-graph-backend-prefill",
        "disabled",
        "--cuda-graph-backend-decode",
        "full",
        *cg_bs_args,
        *spec_args,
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
