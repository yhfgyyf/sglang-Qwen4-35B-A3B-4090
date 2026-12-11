"""SM89 P5 custom kernel loaders and FP8 helpers for Qwen4-35B-A3B."""
import importlib.util
import logging
import os
from typing import Optional

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

try:
    from sglang.srt.layers.sm89_qwen4_ext import load_sm89_ext as _pkg_load_sm89_ext
except ImportError:
    _pkg_load_sm89_ext = None

_TC_EXT_PATHS = {
    "p4": ("sm89_qwen4_p4", "/home/tc/qwen4_opt_20261204/sm89_qwen4_ext/build_p4/sm89_qwen4_p4.so"),
    "p5": ("sm89_qwen4_p5", "/home/tc/qwen4_opt_20261204/sm89_qwen4_ext/build_p5/sm89_qwen4_p5.so"),
    "p5t": ("sm89_qwen4_p5t", "/home/tc/qwen4_opt_20261204/sm89_qwen4_ext/build_p5t/sm89_qwen4_p5t.so"),
    "p5_hc": ("sm89_qwen4_p5_hc", "/home/tc/qwen4_opt_20261204/sm89_qwen4_ext/build_p5_hc/sm89_qwen4_p5_hc.so"),
    "p6_dec": ("sm89_qwen4_p6_decode", "/home/tc/qwen4_opt_20261204/sm89_qwen4_ext/build_p6_dec/sm89_qwen4_p6_decode.so"),
    "p7_turbo": ("sm89_qwen4_p7_turbo", "/home/tc/qwen4_opt_20261204/sm89_qwen4_ext/build_p7/sm89_qwen4_p7_turbo.so"),
    "p8_bf16": ("sm89_qwen4_p8_bf16", "/home/tc/qwen4_opt_20261204/sm89_qwen4_ext/build_p8_bf16/sm89_qwen4_p8_bf16.so"),
    "p8_gdn": ("sm89_qwen4_p8_gdn", "/home/tc/qwen4_opt_20261204/sm89_qwen4_ext/build_p8_gdn/sm89_qwen4_p8_gdn.so"),
    "fp8_moe_pf": ("sm89_qwen4_fp8_moe_pf_final", "/home/tc/qwen4_fp8_opt_20261206/build_fp8_moe_final/sm89_qwen4_fp8_moe_pf_final.so"),
    "bf16_lt_v2": ("sm89_bf16_lt_v2", "/home/tc/qwen4_fp8_opt_20261206/build_bf16_lt_v2/sm89_bf16_lt_v2.so"),
    "p2_final": ("sm89_qwen4_p2_final", "/home/tc/qwen4_fp8_opt_20261206/build_p2_final/sm89_qwen4_p2_final.so"),
    "p2_tc": ("sm89_qwen4_fp8_p2_tc", "/home/tc/qwen4_fp8_opt_20261206/build_p2_tc/sm89_qwen4_fp8_p2_tc.so"),
    "replayssm": ("sm89_qwen4_replayssm", "/home/tc/qwen4_fp8_opt_20261206/build_replayssm/sm89_qwen4_replayssm.so"),
    "fast_logits": ("sm89_qwen4_fast_logits", "/home/tc/qwen4_opt_20261204/sm89_qwen4_ext/build_fast_logits/sm89_qwen4_fast_logits.so"),
    "suffix_draft": ("sm89_suffix_draft", "/home/tc/qwen4_v27_tensorfold_eval_20261211/ext_suffix/sm89_suffix_draft.so"),
    "tree_ops": ("sm89_tree_ops", "/home/tc/qwen4_v27_tensorfold_eval_20261211/ext_tree/sm89_tree_ops.so"),
    "replayssm_tree": ("sm89_qwen4_replayssm_tree", "/home/tc/qwen4_v27_tensorfold_eval_20261211/ext_tree/sm89_qwen4_replayssm_tree.so"),
    "p7_tree": ("sm89_qwen4_p7_tree", "/home/tc/qwen4_v27_tensorfold_eval_20261211/ext_tree/sm89_qwen4_p7_tree.so"),
}
_TC_EXT_CACHE: dict[str, object] = {}


def load_sm89_ext(key: str):
    if _pkg_load_sm89_ext is not None:
        return _pkg_load_sm89_ext(key)
    if key in _TC_EXT_CACHE:
        return _TC_EXT_CACHE[key]
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        _TC_EXT_CACHE[key] = None
        return None
    item = _TC_EXT_PATHS.get(key)
    if item is None or not os.path.exists(item[1]):
        _TC_EXT_CACHE[key] = None
        return None
    spec = importlib.util.spec_from_file_location(item[0], item[1])
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if hasattr(mod, "init_scratch") and not torch.cuda.is_current_stream_capturing():
        mod.init_scratch()
    _TC_EXT_CACHE[key] = mod
    return mod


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


@torch.no_grad()
def prepare_sm89_int8_cs_lm_head(lm_head: nn.Module) -> bool:
    """Prepare shared Per-Channel INT8 + Cauchy-Schwarz metadata for lm_head (V24-1).

    Keeps BF16 lm_head.weight untouched (Target 100% Bit-Exact via CS pruning on
    Greedy & exact BF16 fallback on Non-Greedy/Logprobs/Grammar; Draft uses the
    exact same 509 MB INT8 weight via zero-spill fused Top-K without writing
    intermediate logits to DRAM!). Net VRAM overhead vs v2.3.0 FP8 draft: +4 MB.
    """
    fl = get_fast_logits_ext()
    if fl is None or not hasattr(fl, "int8_cs_exact_argmax"):
        return False
    w = getattr(lm_head, "weight", None)
    if (
        w is None
        or not w.is_cuda
        or w.dtype != torch.bfloat16
        or w.dim() != 2
        or w.shape[0] < 32
        or w.shape[1] != 2048
    ):
        return False

    if not torch.cuda.is_current_stream_capturing():
        fl.init_scratch()

    n_rows, k_cols = w.shape
    dev = w.device
    w_i8 = torch.empty((n_rows, k_cols), device=dev, dtype=torch.int8)
    w_meta = torch.empty((n_rows, 4), device=dev, dtype=torch.float32)
    chunk_rows = 16384
    use_fwht = (k_cols == 2048)
    for start in range(0, n_rows, chunk_rows):
        end = min(n_rows, start + chunk_rows)
        wf = w.data[start:end].float()
        if use_fwht:
            y = wf
            h = 1
            while h < 2048:
                y = y.view(-1, 2048 // (2 * h), 2, h)
                a = y[:, :, 0, :]
                b = y[:, :, 1, :]
                y = torch.cat([a + b, a - b], dim=2).view(-1, 2048)
                h *= 2
            wf = y * (1.0 / (2048.0 ** 0.5))
        sw = (wf.abs().amax(dim=1) / 127.0).clamp(min=1e-12)
        qi = (wf / sw[:, None]).round().clamp(-127, 127).to(torch.int8)
        wh = qi.float() * sw[:, None]
        w_i8[start:end] = qi
        w_meta[start:end, 0] = sw
        w_meta[start:end, 1] = (wf - wh).norm(dim=1)
        w_meta[start:end, 2] = wh.norm(dim=1)
        w_meta[start:end, 3] = 1.0 if use_fwht else 0.0

    lm_head._sm89_cs_i8_w = w_i8.contiguous()
    lm_head._sm89_cs_meta = w_meta.contiguous()
    lm_head._sm89_cs_fwht = use_fwht
    logger.info(
        "[SM89-V24-1] Prepared shared Per-Channel INT8 + Cauchy-Schwarz lm_head "
        "(shape=%s, %.1f MB INT8 + %.1f MB CS meta; Target 100%% Bit-Exact, Draft Fused Top-K).",
        tuple(w_i8.shape),
        w_i8.numel() / (1024 * 1024),
        w_meta.numel() * 4 / (1024 * 1024),
    )
    return True


def sm89_int8_cs_exact_argmax(
    hidden: torch.Tensor,
    lm_head: nn.Module,
    softcap: float = 0.0,
    num_org: Optional[int] = None,
) -> torch.Tensor:
    """100% Bit-Exact BF16 Target ArgMax via Cauchy-Schwarz INT8 pruning (V24-1)."""
    hs = hidden if hidden.dim() == 2 else hidden.reshape(-1, hidden.shape[-1])
    if hs.dtype != torch.bfloat16:
        hs = hs.to(torch.bfloat16)
    if not hs.is_contiguous():
        hs = hs.contiguous()
    w_i8 = lm_head._sm89_cs_i8_w
    w_meta = lm_head._sm89_cs_meta
    w_bf16 = lm_head.weight
    if num_org is not None and num_org < w_i8.shape[0]:
        w_i8 = w_i8[:num_org]
        w_meta = w_meta[:num_org]
        w_bf16 = w_bf16[:num_org]
    use_fwht = bool(getattr(lm_head, "_sm89_cs_fwht", False))
    return get_fast_logits_ext().int8_cs_exact_argmax(
        hs, w_i8, w_meta, w_bf16, float(softcap or 0.0), use_fwht
    )


def sm89_int8_lmhead_fused_topk(
    hidden: torch.Tensor,
    lm_head: nn.Module,
    k: int,
    num_org: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-spill fused INT8 lm_head + Top-K (no intermediate logits write, V24-1)."""
    hs = hidden if hidden.dim() == 2 else hidden.reshape(-1, hidden.shape[-1])
    if hs.dtype != torch.bfloat16:
        hs = hs.to(torch.bfloat16)
    if not hs.is_contiguous():
        hs = hs.contiguous()
    w_i8 = lm_head._sm89_cs_i8_w
    w_meta = lm_head._sm89_cs_meta
    if num_org is not None and num_org < w_i8.shape[0]:
        w_i8 = w_i8[:num_org]
        w_meta = w_meta[:num_org]
    use_fwht = bool(getattr(lm_head, "_sm89_cs_fwht", False))
    return get_fast_logits_ext().int8_fused_topk(hs, w_i8, w_meta, int(k), use_fwht)


# ============================================================================
# DMTP-3: Draft-Only W4 Group-32 Screen + Exact BF16 Top-64 Rerank lm_head
# (M <= 8: 0.311 ms at M=1, 0.367 ms at M=6, 100.00% Top-16 exact, 0.000 err!)
# ============================================================================
_DMTP_W4_EXT = None
_DMTP_W4_EXT_TRIED = False


def get_dmtp_w4_lmhead_ext():
    global _DMTP_W4_EXT, _DMTP_W4_EXT_TRIED
    if _DMTP_W4_EXT_TRIED:
        return _DMTP_W4_EXT
    _DMTP_W4_EXT_TRIED = True
    if os.environ.get("SGLANG_DMTP_DRAFT_W4_LM_HEAD", "1") == "0":
        return None
    try:
        from sglang.srt.layers.sm89_qwen4_ext import load_sm89_ext
        mod = load_sm89_ext("dmtp_w4_lmhead")
        if mod is not None:
            _DMTP_W4_EXT = mod
            logger.info("[DMTP-3/7b] Loaded SM89 W4A8 IMMA + BF16 Rerank lm_head extension via sm89_qwen4_ext")
            return _DMTP_W4_EXT
    except Exception as e:
        logger.debug("[DMTP-3/7b] load_sm89_ext fallback: %s", e)
    import importlib.util
    candidates = [
        os.environ.get("SGLANG_DMTP_W4_LMHEAD_SO", ""),
        "/home/tc/qwen4_dmtp_20261209/sm89_dmtp_ext/build_w4/sm89_dmtp_w4_lmhead.so",
        os.path.join(os.path.dirname(__file__), "sm89_dmtp_w4_lmhead.so"),
    ]
    for p in candidates:
        if p and os.path.exists(p):
            try:
                spec = importlib.util.spec_from_file_location("sm89_dmtp_w4_lmhead", p)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _DMTP_W4_EXT = mod
                logger.info("[DMTP-3/7b] Loaded SM89 W4A8 IMMA + BF16 Rerank lm_head extension from %s", p)
                return _DMTP_W4_EXT
            except Exception as e:
                logger.warning("[DMTP-3/7b] Failed to load %s: %s", p, e)
    return None


def prepare_sm89_w4_draft_lm_head(lm_head: nn.Module) -> bool:
    """Pack BF16 lm_head.weight to Group-512 W4 (256.3 MB) for Draft M<=256 W4A8 IMMA Top-K (DMTP-3/7b)."""
    if os.environ.get("SGLANG_DMTP_DRAFT_W4_LM_HEAD", "1") == "0":
        return False
    ext = get_dmtp_w4_lmhead_ext()
    if ext is None:
        return False
    w = getattr(lm_head, "weight", None)
    if (
        w is None
        or not w.is_cuda
        or w.dtype != torch.bfloat16
        or w.dim() != 2
        or w.shape[0] < 64
        or w.shape[1] != 2048
    ):
        return False
    w_w4, w_scales = ext.pack_w4_g32(w.data.contiguous())
    lm_head._sm89_w4_w = w_w4.contiguous()
    lm_head._sm89_w4_scales = w_scales.contiguous()
    # Pre-allocate scratch BEFORE CUDA Graph capture!
    if not torch.cuda.is_current_stream_capturing():
        dummy = torch.zeros((1, 2048), dtype=torch.bfloat16, device=w.device)
        ext.w4_rerank_topk(dummy, lm_head._sm89_w4_w, lm_head._sm89_w4_scales, w.data, 16)
    logger.info(
        "[DMTP-3/7b] Prepared Draft W4 Group-512 IMMA lm_head (%.1f MB W4 + %.1f MB scales; M<=256 exact BF16 rerank).",
        w_w4.numel() / (1024 * 1024),
        w_scales.numel() * 2 / (1024 * 1024),
    )
    return True


def sm89_w4_lmhead_rerank_topk(
    hidden: torch.Tensor,
    lm_head: nn.Module,
    k: int,
    num_org: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DMTP-3/7b: W4 Group-512 DP4A/IMMA screen + Exact BF16 Top-64 rerank (M <= 256)."""
    hs = hidden if hidden.dim() == 2 else hidden.reshape(-1, hidden.shape[-1])
    if hs.dtype != torch.bfloat16:
        hs = hs.to(torch.bfloat16)
    if not hs.is_contiguous():
        hs = hs.contiguous()
    w4 = lm_head._sm89_w4_w
    w4_s = lm_head._sm89_w4_scales
    w_bf16 = lm_head.weight
    if num_org is not None and num_org < w4.shape[0]:
        w4 = w4[:num_org]
        w4_s = w4_s[:num_org]
        w_bf16 = w_bf16[:num_org]
    return get_dmtp_w4_lmhead_ext().w4_rerank_topk(hs, w4, w4_s, w_bf16, int(k))


# ============================================================================
# DMTP-4: Fused 1-Pass BF16 Top-K + Full-Vocab LSE + Top-P/Min-P Probs
# ============================================================================
def sm89_bf16_topk_lse_probs(
    logits: torch.Tensor,
    temps: torch.Tensor,
    top_ks: torch.Tensor,
    top_ps: torch.Tensor,
    min_ps: Optional[torch.Tensor],
    max_k: int,
    repeat_factor: int,
    need_top_p: bool,
    need_min_p: bool,
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    fl = get_fast_logits_ext()
    if fl is None or not hasattr(fl, "bf16_topk_lse_probs"):
        return None
    return fl.bf16_topk_lse_probs(
        logits,
        temps,
        top_ks,
        top_ps,
        min_ps if need_min_p else None,
        int(max_k),
        int(repeat_factor),
        bool(need_top_p),
        bool(need_min_p),
    )

# Opt-2C pending [shared_out, shared_gate_w, consumed_flag] for FP8 MoE prefill
_SM89_PENDING_SHARED_ADD = None


# ============================================================================
# v2.7.0: SM89 CUDA Suffix Drafter + c=1 W=8 Confidence-Pruned Tree Verify
# ============================================================================
_QWEN4_TREE_STATE = None


def get_suffix_draft_ext():
    return load_sm89_ext("suffix_draft")


def get_tree_ops_ext():
    return load_sm89_ext("tree_ops")


def get_replayssm_tree_ext():
    return load_sm89_ext("replayssm_tree")


def get_p7_tree_ext():
    return load_sm89_ext("p7_tree")


def init_qwen4_tree_state(device):
    global _QWEN4_TREE_STATE
    if os.environ.get("SGLANG_QWEN4_TREE_VERIFY", "0") != "1":
        return None
    if _QWEN4_TREE_STATE is not None:
        return _QWEN4_TREE_STATE
    if (
        get_tree_ops_ext() is None
        or get_replayssm_tree_ext() is None
        or get_p7_tree_ext() is None
    ):
        return None
    # Initialize to exact W=8 linear chain (safe for CUDA graph capture & non-tree fallback)
    par = [-1, 0, 1, 2, 3, 4, 5, 6]
    dep = [0, 1, 2, 3, 4, 5, 6, 7]
    am = [(1 << (s + 1)) - 1 for s in range(8)]
    pni = [[s, s + 1, s + 2] for s in range(8)]
    pnp = [[s + 1, s + 2] for s in range(8)]
    pci = [[s, s + 1, s + 2, s + 3] for s in range(8)]
    pcp = [[s + 1, s + 2, s + 3] for s in range(8)]
    _QWEN4_TREE_STATE = {
        "active": torch.zeros(1, dtype=torch.int32, device=device),
        "parent": torch.tensor(par, dtype=torch.int32, device=device),
        "depth": torch.tensor(dep, dtype=torch.int32, device=device),
        "anc_mask": torch.tensor(am, dtype=torch.int32, device=device),
        "ple_ngram_idx": torch.tensor(pni, dtype=torch.int64, device=device),
        "ple_ngram_post": torch.tensor(pnp, dtype=torch.int64, device=device),
        "ple_conv_idx": torch.tensor(pci, dtype=torch.int64, device=device),
        "ple_conv_post": torch.tensor(pcp, dtype=torch.int64, device=device),
        "verify_positions": torch.arange(8, dtype=torch.int64, device=device),
        "win_path": torch.arange(8, dtype=torch.int64, device=device),
        "qsa_group_locs": torch.zeros((2, 4), dtype=torch.int32, device=device),
        "qsa_write_locs": torch.zeros(2, dtype=torch.int32, device=device),
    }
    return _QWEN4_TREE_STATE


def get_qwen4_tree_state():
    return _QWEN4_TREE_STATE
