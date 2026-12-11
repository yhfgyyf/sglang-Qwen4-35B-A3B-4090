#!/usr/bin/env bash
# Optimized single RTX 4090 48GB launcher for Qwen4-35B-A3B (NVFP4 & FP8; DFlash2 / DMTP / Native MTP auto-detected)
# Includes: 23 zero-spill SM89 CUDA extensions (v2.7.0 GPU Suffix + W=8 Tree Verify + Static W=1 Auto-Bypass) + DMTP-1..7 + Zero-VRAM Native MTP + FI-SM89-Opt GDN + ReplaySSM v8
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/path/to/Qwen4-35B-A3B-NVFP4}"
DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:-}"
QUANT_MODE="${QUANT_MODE:-auto}" # auto | nvfp4 | fp8
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30000}"
CHUNK_SIZE="${CHUNK_SIZE:-8192}"
DISABLE_RADIX_CACHE="${DISABLE_RADIX_CACHE:-0}"
HOST_KV_SLOTS="${HOST_KV_SLOTS:-1048576}"
MTP_STEPS="${MTP_STEPS:-3}"

# Auto-detect DMTP vs DFlash2 vs Native MTP (override via SPEC_MODE=dmtp|dflash2|mtp)
SPEC_MODE="${SPEC_MODE:-auto}" # auto | dmtp | dflash2 | mtp
IS_DMTP=0
IS_MTP=0
if [[ "${SPEC_MODE}" == "mtp" ]]; then
  IS_MTP=1
elif [[ "${SPEC_MODE}" == "dmtp" ]]; then
  IS_DMTP=1
elif [[ "${SPEC_MODE}" == "dflash2" ]]; then
  IS_DMTP=0
elif [[ -z "${DRAFT_MODEL_PATH}" ]]; then
  IS_MTP=1
elif [[ -f "${DRAFT_MODEL_PATH}/config.json" ]] && grep -qiE '"mtp_prefix"\s*:\s*true|"mtp_t1_residual"\s*:\s*true|mtp_prefix_conditioner|frozen_t1_lowrank_rmsnorm' "${DRAFT_MODEL_PATH}/config.json"; then
  IS_DMTP=1
elif [[ "${DRAFT_MODEL_PATH,,}" == *"dmtp"* ]]; then
  IS_DMTP=1
fi

# Auto-detect NVFP4 vs FP8 checkpoint
IS_NVFP4=0
if [[ "${QUANT_MODE}" == "nvfp4" ]]; then
  IS_NVFP4=1
elif [[ "${QUANT_MODE}" == "fp8" ]]; then
  IS_NVFP4=0
else
  if [[ -f "${MODEL_PATH}/hf_quant_config.json" ]] && grep -qi "nvfp4" "${MODEL_PATH}/hf_quant_config.json"; then
    IS_NVFP4=1
  elif [[ "${MODEL_PATH,,}" == *"nvfp4"* ]]; then
    IS_NVFP4=1
  fi
fi

if [[ "${IS_NVFP4}" == "1" ]]; then
  SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen4-35B-A3B-NVFP4}"
  if [[ "${IS_DMTP}" == "1" || "${IS_MTP}" == "1" ]]; then
    MEM_FRAC="${MEM_FRAC:-0.89}"
    DRAFT_KV_DTYPE="${DRAFT_KV_DTYPE:-fp8_e4m3}"
  else
    MEM_FRAC="${MEM_FRAC:-0.91}"
    DRAFT_KV_DTYPE="${DRAFT_KV_DTYPE:-bfloat16}"
  fi
  MAX_REQS="${MAX_REQS:-32}"
  MAX_MAMBA_CACHE_SIZE="${MAX_MAMBA_CACHE_SIZE:-128}"
  ENABLE_HICACHE="${ENABLE_HICACHE:-0}"
  HICACHE_RATIO="${HICACHE_RATIO:-1.5}"
  CG_BS_DECODE=(1 2 4 6 8 10 16 24 32)
  export SGLANG_QWEN4_SM89_MOE="${SGLANG_QWEN4_SM89_MOE:-0}"
  export SGLANG_QWEN4_SM89_MOE_V5="${SGLANG_QWEN4_SM89_MOE_V5:-0}"
  export SGLANG_QWEN4_SM89_FP8_MOE_PF="${SGLANG_QWEN4_SM89_FP8_MOE_PF:-0}"
  export SGLANG_QWEN4_SM89_MOE_8TOK="${SGLANG_QWEN4_SM89_MOE_8TOK:-0}"
  export SGLANG_QWEN4_SM89_NVFP4_MOE="${SGLANG_QWEN4_SM89_NVFP4_MOE:-1}"
  export SGLANG_QWEN4_SM89_NVFP4_MOE_SPLIT="${SGLANG_QWEN4_SM89_NVFP4_MOE_SPLIT:-4}"
  export SGLANG_QWEN4_SM89_NVFP4_MOE_SLAB_RED="${SGLANG_QWEN4_SM89_NVFP4_MOE_SLAB_RED:-1}"
  export SGLANG_QWEN4_SM89_FUSED_SWIGLU_QUANT="${SGLANG_QWEN4_SM89_FUSED_SWIGLU_QUANT:-0}"
else
  SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen4-35B-A3B-FP8}"
  if [[ "${IS_DMTP}" == "1" || "${IS_MTP}" == "1" ]]; then
    MEM_FRAC="${MEM_FRAC:-0.93}"
    DRAFT_KV_DTYPE="${DRAFT_KV_DTYPE:-fp8_e4m3}"
  else
    MEM_FRAC="${MEM_FRAC:-0.925}"
    DRAFT_KV_DTYPE="${DRAFT_KV_DTYPE:-bfloat16}"
  fi
  MAX_REQS="${MAX_REQS:-10}"
  MAX_MAMBA_CACHE_SIZE="${MAX_MAMBA_CACHE_SIZE:-48}"
  if [[ "${IS_MTP}" == "1" ]]; then
    ENABLE_HICACHE="${ENABLE_HICACHE:-0}"
  else
    ENABLE_HICACHE="${ENABLE_HICACHE:-1}"
  fi
  HICACHE_RATIO="${HICACHE_RATIO:-3.0}"
  CG_BS_DECODE=(1 2 4 6 8 10)
  export SGLANG_QWEN4_SM89_MOE="${SGLANG_QWEN4_SM89_MOE:-1}"
  export SGLANG_QWEN4_SM89_MOE_V5="${SGLANG_QWEN4_SM89_MOE_V5:-1}"
  export SGLANG_QWEN4_SM89_FP8_MOE_PF="${SGLANG_QWEN4_SM89_FP8_MOE_PF:-1}"
  export SGLANG_QWEN4_SM89_FP8_MOE_PF_MIN_M="${SGLANG_QWEN4_SM89_FP8_MOE_PF_MIN_M:-80}"
  export SGLANG_QWEN4_SM89_FP8_MOE_PF_EPI="${SGLANG_QWEN4_SM89_FP8_MOE_PF_EPI:-1}"
  export SGLANG_QWEN4_SM89_MOE_8TOK="${SGLANG_QWEN4_SM89_MOE_8TOK:-1}"
  export SGLANG_QWEN4_SM89_NVFP4_MOE="${SGLANG_QWEN4_SM89_NVFP4_MOE:-0}"
  export SGLANG_QWEN4_SM89_FUSED_SWIGLU_QUANT="${SGLANG_QWEN4_SM89_FUSED_SWIGLU_QUANT:-1}"
fi

# Speculative mode SM89 extreme optimizations (Target stays 100% lossless)
if [[ "${IS_MTP}" == "1" ]]; then
  export SGLANG_MTP_OPT_EARLY_SHARE="${SGLANG_MTP_OPT_EARLY_SHARE:-1}"
  export SGLANG_MTP_OPT_MOE_FP8="${SGLANG_MTP_OPT_MOE_FP8:-1}"
  export SGLANG_MTP_SPLIT_PREFILL_KV_ONLY="${SGLANG_MTP_SPLIT_PREFILL_KV_ONLY:-1}"
  export SGLANG_MTP_LAST_TOKEN_EXTEND="${SGLANG_MTP_LAST_TOKEN_EXTEND:-1}"
  export SGLANG_MTP_FAST_LM_HEAD="${SGLANG_MTP_FAST_LM_HEAD:-cs_i8}"
  export SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING="${SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING:-1}"
  export SGLANG_OPT_SPEC_PACKED_VERIFY_BCAST="${SGLANG_OPT_SPEC_PACKED_VERIFY_BCAST:-1}"
  export SGLANG_DMTP_W4_LMHEAD=0
  export SGLANG_DMTP_DRAFT_W4_LM_HEAD=0
elif [[ "${IS_DMTP}" == "1" ]]; then
  export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="${SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN:-1}"
  export SGLANG_DMTP_LAST_TOKEN_MTP="${SGLANG_DMTP_LAST_TOKEN_MTP:-1}"
  export SGLANG_DMTP_MTP_MOE_QUANT="${SGLANG_DMTP_MTP_MOE_QUANT:-fp8}"
  export SGLANG_DMTP_W4_LMHEAD="${SGLANG_DMTP_W4_LMHEAD:-1}"
  export SGLANG_DMTP_DRAFT_W4_LM_HEAD="${SGLANG_DMTP_DRAFT_W4_LM_HEAD:-1}"
  export SGLANG_DMTP_TARGET_SPARSE_VERIFY="${SGLANG_DMTP_TARGET_SPARSE_VERIFY:-1}"
  export SGLANG_DMTP_GQA_SPLITKV="${SGLANG_DMTP_GQA_SPLITKV:-1}"
  export SGLANG_DMTP_DRAFT_FUSIONS="${SGLANG_DMTP_DRAFT_FUSIONS:-1}"
  export SGLANG_DMTP_MTP_KV_SPLIT="${SGLANG_DMTP_MTP_KV_SPLIT:-1}"
  export SGLANG_DMTP_DIRECT_VERIFY_KV="${SGLANG_DMTP_DIRECT_VERIFY_KV:-1}"
  export SGLANG_DMTP_MTP_MATCH_TARGET_KV="${SGLANG_DMTP_MTP_MATCH_TARGET_KV:-1}"
  export SGLANG_DMTP_SPARSE_ACCEPT="${SGLANG_DMTP_SPARSE_ACCEPT:-1}"
  export SGLANG_DMTP_HYBRID_SWA_RING="${SGLANG_DMTP_HYBRID_SWA_RING:-1}"
else
  # v2.6.0 S4-a: W4 Group-32 + exact BF16 Top-64 rerank Draft lm_head for M<=192 (set =0 for +45K extra pure-VRAM KV)
  export SGLANG_DMTP_W4_LMHEAD="${SGLANG_DMTP_W4_LMHEAD:-1}"
  export SGLANG_DMTP_DRAFT_W4_LM_HEAD="${SGLANG_DMTP_DRAFT_W4_LM_HEAD:-1}"
  # v2.7.0 lossless speculative breakthroughs (100% KL=0): GPU Suffix Mode 1A + SM89 W=8 Tree Verify + Static W=1 Zero-Sync Auto-Bypass
  export SGLANG_QWEN4_SUFFIX_DRAFT="${SGLANG_QWEN4_SUFFIX_DRAFT:-1}"
  export SGLANG_QWEN4_SUFFIX_MIN_MATCH="${SGLANG_QWEN4_SUFFIX_MIN_MATCH:-6}"
  export SGLANG_QWEN4_TREE_VERIFY="${SGLANG_QWEN4_TREE_VERIFY:-1}"
  export SGLANG_QWEN4_TREE_BETA="${SGLANG_QWEN4_TREE_BETA:-0.75}"
  export SGLANG_QWEN4_AUTO_BYPASS="${SGLANG_QWEN4_AUTO_BYPASS:-1}"
  export SGLANG_QWEN4_AUTO_BYPASS_MIN_BS="${SGLANG_QWEN4_AUTO_BYPASS_MIN_BS:-8}"
fi

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Shared SM89 Optimizations (zero online quantization of target model weights!)
export SGLANG_QWEN4_ONLINE_FP8_DENSE="${SGLANG_QWEN4_ONLINE_FP8_DENSE:-0}"
export SGLANG_QWEN4_ONLINE_FP8_MSE="${SGLANG_QWEN4_ONLINE_FP8_MSE:-0}"
export SGLANG_QWEN4_SM89_QSA="${SGLANG_QWEN4_SM89_QSA:-1}"
export SGLANG_QWEN4_SM89_QSA_TC_DEC="${SGLANG_QWEN4_SM89_QSA_TC_DEC:-1}"
export SGLANG_QWEN4_SM89_QSA_PF_V2="${SGLANG_QWEN4_SM89_QSA_PF_V2:-1}"
export SGLANG_QSA_LAZY_HOST_KV="${SGLANG_QSA_LAZY_HOST_KV:-0}"
export SGLANG_QSA_HOST_KV_SLOTS="${HOST_KV_SLOTS}"
export SGLANG_ENABLE_DFLASH_DRAFT_KV_RING="${SGLANG_ENABLE_DFLASH_DRAFT_KV_RING:-1}"
export SGLANG_QWEN4_SM89_HC="${SGLANG_QWEN4_SM89_HC:-1}"
export SGLANG_QWEN4_SM89_HC_FP8="${SGLANG_QWEN4_SM89_HC_FP8:-0}"
export SGLANG_QWEN4_SM89_HC_V2="${SGLANG_QWEN4_SM89_HC_V2:-1}"
export SGLANG_QWEN4_SM89_HC_V4="${SGLANG_QWEN4_SM89_HC_V4:-1}"
export SGLANG_QWEN4_SM89_GDN="${SGLANG_QWEN4_SM89_GDN:-0}"
export SGLANG_QWEN4_FP8_LM_HEAD="${SGLANG_QWEN4_FP8_LM_HEAD:-draft}"
export SGLANG_QWEN4_SM89_DFLASH_TC="${SGLANG_QWEN4_SM89_DFLASH_TC:-1}"
export SGLANG_QWEN4_SM89_DFLASH_ATTN="${SGLANG_QWEN4_SM89_DFLASH_ATTN:-1}"
export SGLANG_QWEN4_SM89_BF16_GEMV="${SGLANG_QWEN4_SM89_BF16_GEMV:-1}"
export SGLANG_QWEN4_SM89_BF16_LT="${SGLANG_QWEN4_SM89_BF16_LT:-1}"
export SGLANG_QWEN4_SM89_FI_GDN="${SGLANG_QWEN4_SM89_FI_GDN:-1}"
export SGLANG_QWEN4_SM89_FLASHQLA_GDN="${SGLANG_QWEN4_SM89_FLASHQLA_GDN:-1}"
export SGLANG_QWEN4_SM89_BF16_LT_V2="${SGLANG_QWEN4_SM89_BF16_LT_V2:-1}"
export SGLANG_QWEN4_SM89_HC_DEC_V6="${SGLANG_QWEN4_SM89_HC_DEC_V6:-1}"
export SGLANG_QWEN4_SM89_HC_MIN_M="${SGLANG_QWEN4_SM89_HC_MIN_M:-17}"
export SGLANG_QWEN4_SM89_GATEUP_64="${SGLANG_QWEN4_SM89_GATEUP_64:-1}"
export SGLANG_QWEN4_SM89_FAST_LOGITS="${SGLANG_QWEN4_SM89_FAST_LOGITS:-1}"
export SGLANG_QWEN4_SM89_GDN_FUSED_NORM_SPLIT="${SGLANG_QWEN4_SM89_GDN_FUSED_NORM_SPLIT:-1}"
export SGLANG_QWEN4_SM89_LT_LM_HEAD="${SGLANG_QWEN4_SM89_LT_LM_HEAD:-1}"
export SGLANG_QWEN4_SM89_REPLAYSSM="${SGLANG_QWEN4_SM89_REPLAYSSM:-1}"
export SGLANG_QWEN4_SM89_REPLAYSSM_MAX_B="${SGLANG_QWEN4_SM89_REPLAYSSM_MAX_B:-32}"
export SGLANG_QWEN4_REPLAYSSM_LAZY_FOLD_BF16="${SGLANG_QWEN4_REPLAYSSM_LAZY_FOLD_BF16:-1}"
# v2.3.0..v2.6.0 Roofline Optimizations (FWHT-2048 + 1-Barrier v26 Bit-Exact CS-INT8 Target lm_head & Draft Fused Top-K + WG3-Overlapped GDN Fused Gated RMSNorm [SiLU+Sigmoid] + Persistent NVFP4 MoE Ws-Prefetch + Dual-Stream Async Shared Expert + HC v24/v7 + QSA Fused Output Gate + Lossless FWHT-256 INT8/FP8 QSA Prefill V24 + BF16 cuBLASLt v2 N=12352)
export SGLANG_QWEN4_SM89_REPLAYSSM_COMMIT="${SGLANG_QWEN4_SM89_REPLAYSSM_COMMIT:-1}"
export SGLANG_QWEN4_SM89_HC_OPT2A="${SGLANG_QWEN4_SM89_HC_OPT2A:-1}"
export SGLANG_QWEN4_SM89_HC_V24="${SGLANG_QWEN4_SM89_HC_V24:-2}"
export SGLANG_QWEN4_SM89_HC_V7="${SGLANG_QWEN4_SM89_HC_V7:-2}"
export SGLANG_QWEN4_SM89_HC_DOWN_RED="${SGLANG_QWEN4_SM89_HC_DOWN_RED:-4}"
export SGLANG_QWEN4_SM89_GDN_CONV_SPLIT="${SGLANG_QWEN4_SM89_GDN_CONV_SPLIT:-1}"
export SGLANG_QWEN4_SM89_FI_GDN_FUSED_NORM="${SGLANG_QWEN4_SM89_FI_GDN_FUSED_NORM:-1}"
export SGLANG_QWEN4_SM89_MOE_SHARED_FUSE="${SGLANG_QWEN4_SM89_MOE_SHARED_FUSE:-1}"
export SGLANG_QWEN4_SM89_MOE_ASYNC_SHARED="${SGLANG_QWEN4_SM89_MOE_ASYNC_SHARED:-1}"
export SGLANG_QWEN4_SM89_CS_LM_HEAD="${SGLANG_QWEN4_SM89_CS_LM_HEAD:-1}"
export SGLANG_QWEN4_SM89_QSA_FUSE_GATE="${SGLANG_QWEN4_SM89_QSA_FUSE_GATE:-1}"
export SGLANG_QWEN4_SM89_QSA_PF_V24="${SGLANG_QWEN4_SM89_QSA_PF_V24:-1}"
export SGLANG_QWEN4_SM89_NVFP4_PF_V24="${SGLANG_QWEN4_SM89_NVFP4_PF_V24:-1}"
export SGLANG_QWEN4_SM89_NVFP4_DEC_V24="${SGLANG_QWEN4_SM89_NVFP4_DEC_V24:-1}"

# Safe DFlash2 CUDA Graph flags
export SGLANG_OPT_DFLASH_AUX_GRAPH=0
export SGLANG_OPT_DFLASH_COMMIT_METADATA=0
export SGLANG_OPT_DFLASH_AUX_OVERLAP=0
export SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH=0
export SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY=1

CACHE_ARGS=()
if [[ "${DISABLE_RADIX_CACHE}" == "1" ]]; then
  CACHE_ARGS+=(--disable-radix-cache --max-mamba-cache-size "${MAX_MAMBA_CACHE_SIZE}")
else
  CACHE_ARGS+=(--mamba-radix-cache-strategy extra_buffer_lazy --max-mamba-cache-size "${MAX_MAMBA_CACHE_SIZE}")
  if [[ "${ENABLE_HICACHE}" == "1" ]]; then
    CACHE_ARGS+=(
      --enable-hierarchical-cache
      --hicache-ratio "${HICACHE_RATIO}"
      --hicache-size 0
      --hicache-write-policy write_through
      --hicache-mem-layout page_first
      --hicache-io-backend kernel
    )
  fi
fi

SPEC_ARGS=()
if [[ "${IS_MTP}" == "1" ]]; then
  SPEC_ARGS+=(
    --speculative-algorithm NEXTN
    --speculative-num-steps "${MTP_STEPS}"
    --speculative-eagle-topk 1
    --speculative-num-draft-tokens "$((MTP_STEPS + 1))"
  )
else
  SPEC_ARGS+=(
    --speculative-algorithm DFLASH
    --speculative-draft-model-path "${DRAFT_MODEL_PATH}"
    --speculative-num-draft-tokens 8
    --speculative-draft-kv-cache-dtype "${DRAFT_KV_DTYPE}"
  )
fi

exec python3 -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --trust-remote-code \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host "${HOST}" --port "${PORT}" \
  --context-length 1048576 \
  --max-running-requests "${MAX_REQS}" \
  --kv-cache-dtype fp4_e4m3_block16 \
  --qsa-indexer-dtype fp8_e4m3 \
  --mamba-ssm-dtype bfloat16 \
  --linear-attn-backend triton \
  --attention-backend triton \
  --moe-runner-backend triton \
  --ple-offload-embedding \
  --ple-offload-backend pinned \
  --mem-fraction-static "${MEM_FRAC}" \
  --chunked-prefill-size "${CHUNK_SIZE}" \
  --enable-linear-replayssm-spec \
  --linear-replayssm-cache-len "${REPLAYSSM_CACHE_LEN:-32}" \
  "${CACHE_ARGS[@]}" \
  --cuda-graph-backend-prefill disabled \
  --cuda-graph-backend-decode full \
  --cuda-graph-bs-decode "${CG_BS_DECODE[@]}" \
  "${SPEC_ARGS[@]}" \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 \
  --enable-metrics \
  "$@"
