"""SM89 P5 custom kernel loaders and FP8 helpers for Qwen4-35B-A3B."""
import importlib.util
import logging
import os
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

from sglang.srt.layers.sm89_qwen4_ext import load_sm89_ext


def _load_ext(key: str, mod_name: str, rel_path: str):
    return load_sm89_ext(key)


def get_p4_ext():
    return _load_ext("p4", "sm89_qwen4_p4", "build_p4/sm89_qwen4_p4.so")


def get_p5_ext():
    return _load_ext("p5", "sm89_qwen4_p5", "build_p5/sm89_qwen4_p5.so")


def get_p5t_ext():
    return _load_ext("p5t", "sm89_qwen4_p5t", "build_p5t/sm89_qwen4_p5t.so")


def get_p5_hc_ext():
    return _load_ext("p5_hc", "sm89_qwen4_p5_hc", "build_p5_hc/sm89_qwen4_p5_hc.so")


# SM89-P6-EXT
def get_p6_ext():
    mod = _load_ext("p6_dec", "sm89_qwen4_p6_decode", "build_p6_dec/sm89_qwen4_p6_decode.so")
    if mod is not None and hasattr(mod, "init_decode_tc_scratch") and not torch.cuda.is_current_stream_capturing():
        mod.init_decode_tc_scratch()
    return mod


# SM89-P7-EXT
def get_p7_ext():
    return _load_ext("p7_turbo", "sm89_qwen4_p7_turbo", "build_p7/sm89_qwen4_p7_turbo.so")


# SM89-P8-EXT (Unlocked 4090 Tuned BF16 cuBLASLt + FlashQLA-style Fused GDN Chunked Prefill)
def get_p8_bf16_ext():
    return _load_ext("p8_bf16", "sm89_qwen4_p8_bf16", "build_p8_bf16/sm89_qwen4_p8_bf16.so")


def get_p8_gdn_ext():
    return _load_ext("p8_gdn", "sm89_qwen4_p8_gdn", "build_p8_gdn/sm89_qwen4_p8_gdn.so")


# SM89-FP8-P0P3-EXT (P0-P5 Hardware-Audit Optimized Extensions)
def _load_p0p3_ext(key: str):
    mod = load_sm89_ext(key)
    if (
        not getattr(_load_p0p3_ext, "_preloaded", False)
        and torch.cuda.is_available()
        and not torch.cuda.is_current_stream_capturing()
    ):
        _load_p0p3_ext._preloaded = True
        for _k in ("fp8_moe_pf", "bf16_lt_v2", "p2_final", "p2_tc", "replayssm", "fast_logits", "p6_dec"):
            try:
                load_sm89_ext(_k)
            except Exception as _exc:
                logger.warning("[SM89-P0P5] Preload %s failed: %s", _k, _exc)
    return mod


def get_fp8_moe_pf_ext():
    return _load_p0p3_ext("fp8_moe_pf")


def get_bf16_lt_v2_ext():
    return _load_p0p3_ext("bf16_lt_v2")


def get_p2_final_ext():
    return _load_p0p3_ext("p2_final")


def get_p2_tc_ext():
    return _load_p0p3_ext("p2_tc")


def get_replayssm_ext():
    return _load_p0p3_ext("replayssm")


def get_fast_logits_ext():
    return _load_p0p3_ext("fast_logits")


@torch.no_grad()
def quantize_per_channel_mse_fp8(
    weight: torch.Tensor,
    max_val: float = 448.0,
    chunk_rows: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast vectorized GPU Per-Channel MSE FP8 E4M3 quantization.

    Guarantees |q| <= max_val (e.g. max_val=16.0 for f16-accum MMA).
    Returns (w_fp8 [N, K] contiguous float8_e4m3fn, scales [N] contiguous float32).
    """
    n_rows, k_cols = weight.shape
    dev = weight.device
    w_fp8 = torch.empty((n_rows, k_cols), device=dev, dtype=torch.float8_e4m3fn)
    scales = torch.empty((n_rows,), device=dev, dtype=torch.float32)
    alphas = (0.76, 0.82, 0.88, 0.92, 0.96, 1.00)
    inv_max = 1.0 / float(max_val)

    for start in range(0, n_rows, chunk_rows):
        end = min(n_rows, start + chunk_rows)
        wf = weight[start:end].float()
        amax = wf.abs().amax(dim=1).clamp(min=1e-12)
        best_sc = amax * inv_max
        best_err = torch.full_like(amax, float("inf"))
        for a in alphas:
            sc = amax * (a * inv_max)
            q = (wf / sc[:, None]).clamp(-max_val, max_val).to(torch.float8_e4m3fn)
            diff = wf - q.float() * sc[:, None]
            err = (diff * diff).mean(dim=1)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_sc = torch.where(better, sc, best_sc)
        w_fp8[start:end] = (
            (wf / best_sc[:, None]).clamp(-max_val, max_val).to(torch.float8_e4m3fn)
        )
        scales[start:end] = best_sc

    return w_fp8.contiguous(), scales.contiguous()


@torch.no_grad()
def prepare_sm89_fp8_lm_head(lm_head: nn.Module, mode: str) -> bool:
    """Quantize lm_head weight to Per-Channel MSE FP8 before KV pool sizing.

    mode == 'draft': keeps BF16 lm_head.weight untouched (Target 100% BF16),
                     caches FP8 copy for DFlash2 draft logits (-0.52 ms/step, lossless).
    mode == 'both':  replaces lm_head.weight with FP8 weight (+508 MB VRAM freed!)
                     and runs FP8 for BOTH Target and Draft (-1.04 ms/step).
    """
    if mode not in ("draft", "both"):
        return False
    if get_p5_ext() is None:
        return False
    w = getattr(lm_head, "weight", None)
    if (
        w is None
        or not w.is_cuda
        or w.dtype != torch.bfloat16
        or w.dim() != 2
        or w.shape[0] % 16 != 0
        or w.shape[1] % 128 != 0
    ):
        return False

    w_fp8, sc = quantize_per_channel_mse_fp8(w.data, max_val=448.0, chunk_rows=16384)
    lm_head._sm89_fp8_w = w_fp8
    lm_head._sm89_fp8_s = sc
    lm_head._sm89_fp8_w_t = w_fp8.t()
    lm_head._sm89_fp8_s_col = sc.view(1, -1)
    lm_head._sm89_fp8_mode = mode
    if mode == "both":
        bf16_mb = w.numel() * w.element_size() / (1024 * 1024)
        fp8_mb = w_fp8.numel() / (1024 * 1024)
        lm_head.weight = nn.Parameter(w_fp8, requires_grad=False)
        logger.info(
            "[SM89-P5] lm_head quantized to Per-Channel MSE FP8 (mode=both, shape=%s, saved=%.1f MB)",
            tuple(w_fp8.shape),
            bf16_mb - fp8_mb,
        )
    else:
        logger.info(
            "[SM89-P5] lm_head cached Per-Channel MSE FP8 copy for Draft (mode=draft, shape=%s)",
            tuple(w_fp8.shape),
        )
    return True


def sm89_fp8_lm_head_forward(
    hidden: torch.Tensor,
    lm_head: nn.Module,
    bias: Optional[torch.Tensor] = None,
    num_org: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fast SM89 FP8 lm_head projection (0.542ms at M<=8, 0.549-0.589ms at M=16..80)."""
    orig_shape = hidden.shape
    hs = hidden if hidden.dim() == 2 else hidden.reshape(-1, orig_shape[-1])
    if hs.dtype != torch.bfloat16:
        hs = hs.to(torch.bfloat16)
    if not hs.is_contiguous():
        hs = hs.contiguous()

    w = lm_head._sm89_fp8_w
    s = lm_head._sm89_fp8_s
    if num_org is not None and num_org < w.shape[0]:
        w = w[:num_org]
        s = s[:num_org]
        w_t = w.t()
        s_col = s.view(1, -1)
    else:
        w_t = lm_head._sm89_fp8_w_t
        s_col = lm_head._sm89_fp8_s_col

    m = hs.shape[0]
    n = w.shape[0]
    if m == 0:
        res = torch.empty((0, n), device=hs.device, dtype=torch.bfloat16)
    elif m <= 8 and (n % 16 == 0) and (w.shape[1] % 128 == 0):
        res = get_p5_ext().dense_decode_tc_pc_v2(hs, w, s, bias)
    else:
        from sgl_kernel import fp8_scaled_mm, sgl_per_token_quant_fp8

        q = torch.empty(hs.shape, device=hs.device, dtype=torch.float8_e4m3fn)
        qs = torch.empty((m, 1), device=hs.device, dtype=torch.float32)
        sgl_per_token_quant_fp8(hs, q, qs)
        res = fp8_scaled_mm(q, w_t, qs, s_col, torch.bfloat16, bias)

    if len(orig_shape) != 2:
        res = res.view(*orig_shape[:-1], n)
    if out is not None and out.dtype == torch.bfloat16 and out.shape == res.shape:
        out.copy_(res)
        return out
    return res

# Opt-2C pending [shared_out, shared_gate_w, consumed_flag] for FP8 MoE prefill
_SM89_PENDING_SHARED_ADD = None
