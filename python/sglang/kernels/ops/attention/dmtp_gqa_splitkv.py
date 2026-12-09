"""DMTP-5a: SM89 GQA-8 x Block-8 Grouped Non-Causal Split-KV Attention (Triton).

Eliminates the #1 GPU bottleneck in DMTP Draft 5-layer decoding:
  - Previously, all 5 Draft layers (is_causal=False, h_q=16, h_kv=2, head_dim=256,
    block_size=8) fell back to serial `extend_attention_fwd` (grid=(B, 16, 1)),
    reading every KV token 8x redundantly with zero Split-KV parallelism:
      * B=32 (~2K ctx):  11.75 ms/step (30.6% of total GPU time!)
      * B=1  (~2.5K ctx): 1.76 ms/step (12.5% SM util!)
      * B=1  (240K ctx): ~22.0 ms/step!

This kernel packs (G=8 Q heads x L_ext=8 block tokens) = BLOCK_M=64 queries per CTA
against a single KV head, reading each prefix KV token ONCE across all 64 queries
via BF16 Tensor Cores (tl.dot), with CUDA-Graph-safe Split-KV across prefix length!
Supports BF16 & FP8 (e4m3fn) KV cache, k_scale/v_scale, PAGE_SIZE>=1, sliding_window,
and ragged cur_seq_len_extend <= 8.
"""

from typing import Dict, Optional, Tuple

import os
import torch
import triton
import triton.language as tl

_SCRATCH_CACHE: Dict[Tuple[int, int, int], Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_splitkv_scratch(
    device: torch.device,
    total_slots: int,
    group_size: int,
    max_ext: int,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Static CUDA-Graph-safe scratch buffers for Split-KV partial outputs & LSE."""
    dev_idx = device.index if device.index is not None else 0
    # Round capacity up to 512 so CUDA-Graph capture across bs=1..64 never reallocates.
    cap_slots = max(512, triton.next_power_of_2(total_slots))
    key = (dev_idx, group_size * max_ext, head_dim)
    cached = _SCRATCH_CACHE.get(key)
    if cached is not None and cached[0].shape[0] >= cap_slots:
        return cached[0][:total_slots], cached[1][:total_slots]
    if cached is not None:
        cap_slots = max(cap_slots, cached[0].shape[0] * 2)
    mid_o = torch.empty(
        (cap_slots, group_size * max_ext, head_dim),
        dtype=torch.float32,
        device=device,
    )
    mid_lse = torch.empty(
        (cap_slots, group_size * max_ext),
        dtype=torch.float32,
        device=device,
    )
    _SCRATCH_CACHE[key] = (mid_o, mid_lse)
    return mid_o[:total_slots], mid_lse[:total_slots]


def choose_num_splits(bs: int, h_kv: int) -> int:
    """Pure-shape deterministic Split-KV count (0 D2H sync, 100% CUDA-Graph safe)."""
    bh = max(1, bs * h_kv)
    if bh <= 4:
        return 32
    if bh <= 8:
        return 16
    if bh <= 32:
        return 8
    if bh <= 64:
        return 4
    if bh <= 128:
        return 2
    return 1


@triton.jit
def _dmtp_gqa_splitkv_stage1_kernel(
    Q_Extend,           # [total_q, H_Q, D]
    K_Extend,           # [total_q, H_KV, D]
    V_Extend,           # [total_q, H_KV, D]
    K_Buffer,           # [num_slots, H_KV, D] or [num_pages, PAGE_SIZE, H_KV, D]
    V_Buffer,           # [num_slots, H_KV, D] or [num_pages, PAGE_SIZE, H_KV, D]
    QO_Indptr,          # [B + 1] int32
    KV_Indptr,          # [B + 1] int32
    KV_Indices,         # [total_kv] int32/int64 (unused if USE_REQ_TO_TOKEN)
    Req_To_Token,       # [max_reqs, stride_r2t] int32 (used if USE_REQ_TO_TOKEN)
    Req_Pool_Indices,   # [B] int32/int64 (used if USE_REQ_TO_TOKEN)
    Mid_O,              # [B * H_KV * NUM_SPLITS, BLOCK_M, D] fp32
    Mid_LSE,            # [B * H_KV * NUM_SPLITS, BLOCK_M] fp32
    # Strides
    stride_q_tok, stride_q_h,
    stride_ke_tok, stride_ke_h,
    stride_ve_tok, stride_ve_h,
    stride_kb_page, stride_kb_tok, stride_kb_h,
    stride_vb_page, stride_vb_tok, stride_vb_h,
    stride_mo_slot, stride_mo_m,
    stride_ml_slot,
    stride_r2t,
    # Runtime scalars
    sm_scale,
    k_scale,
    v_scale,
    H_KV,
    NUM_SPLITS,
    SLIDING_WINDOW_SIZE: tl.constexpr,
    G_SIZE: tl.constexpr,        # 8 (Q heads per KV head)
    L_EXT_CAP: tl.constexpr,     # 8 (max block size)
    BLOCK_M: tl.constexpr,       # G_SIZE * L_EXT_CAP = 64
    HEAD_DIM: tl.constexpr,      # 256
    BLOCK_N: tl.constexpr,       # 32 or 64
    PAGE_SIZE: tl.constexpr,
    IS_FP8_KV: tl.constexpr,
    USE_REQ_TO_TOKEN: tl.constexpr,
):
    cur_seq = tl.program_id(0)
    cur_kv_head = tl.program_id(1)
    split_id = tl.program_id(2)

    LOG2E: tl.constexpr = 1.4426950408889634
    slot_id = (cur_seq * H_KV + cur_kv_head) * NUM_SPLITS + split_id

    q_start = tl.load(QO_Indptr + cur_seq)
    q_len = tl.load(QO_Indptr + cur_seq + 1) - q_start
    kv_start = tl.load(KV_Indptr + cur_seq)
    prefix_len = tl.load(KV_Indptr + cur_seq + 1) - kv_start

    # Compute active prefix window [win_start, prefix_len)
    if SLIDING_WINDOW_SIZE > 0:
        win_start = tl.maximum(0, prefix_len - SLIDING_WINDOW_SIZE)
    else:
        win_start = 0
    active_prefix = prefix_len - win_start

    # Partition [win_start, prefix_len) evenly across NUM_SPLITS in BLOCK_N multiples
    per_split_raw = tl.cdiv(active_prefix, NUM_SPLITS)
    per_split = tl.cdiv(per_split_raw, BLOCK_N) * BLOCK_N
    sp_start = win_start + split_id * per_split
    sp_end = tl.minimum(prefix_len, sp_start + per_split)

    has_prefix = sp_start < sp_end
    has_extend = (split_id == 0) & (q_len > 0)

    offs_m = tl.arange(0, BLOCK_M)
    # Row m encodes (g = m // L_EXT_CAP, t = m % L_EXT_CAP)
    offs_g = offs_m // L_EXT_CAP
    offs_t = offs_m % L_EXT_CAP
    mask_t = offs_t < q_len

    if (not has_prefix) and (not has_extend):
        tl.store(Mid_LSE + slot_id * stride_ml_slot + offs_m, float("-inf"))
        return

    offs_d = tl.arange(0, HEAD_DIM)
    cur_q_heads = cur_kv_head * G_SIZE + offs_g
    q_ptrs = (
        Q_Extend
        + (q_start + offs_t[:, None]) * stride_q_tok
        + cur_q_heads[:, None] * stride_q_h
        + offs_d[None, :]
    )
    q = tl.load(q_ptrs, mask=mask_t[:, None], other=0.0)

    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)

    offs_n = tl.arange(0, BLOCK_N)
    qk_scale_prefix = sm_scale * k_scale * LOG2E

    # Stage 1A: Prefix KV slice [sp_start, sp_end)
    if has_prefix:
        if USE_REQ_TO_TOKEN:
            req_slot = tl.load(Req_Pool_Indices + cur_seq).to(tl.int64)
        for start_n in range(sp_start, sp_end, BLOCK_N):
            n_idx = start_n + offs_n
            mask_n = n_idx < sp_end
            if USE_REQ_TO_TOKEN:
                kv_loc = tl.load(
                    Req_To_Token + req_slot * stride_r2t + n_idx,
                    mask=mask_n,
                    other=0,
                ).to(tl.int64)
            else:
                kv_loc = tl.load(KV_Indices + kv_start + n_idx, mask=mask_n, other=0).to(tl.int64)

            if PAGE_SIZE == 1:
                k_ptrs = (
                    K_Buffer
                    + kv_loc[None, :] * stride_kb_tok
                    + cur_kv_head * stride_kb_h
                    + offs_d[:, None]
                )
            else:
                page_id = kv_loc // PAGE_SIZE
                tok_in_p = kv_loc % PAGE_SIZE
                k_ptrs = (
                    K_Buffer
                    + page_id[None, :] * stride_kb_page
                    + tok_in_p[None, :] * stride_kb_tok
                    + cur_kv_head * stride_kb_h
                    + offs_d[:, None]
                )
            k = tl.load(k_ptrs, mask=mask_n[None, :], other=0.0)
            if IS_FP8_KV:
                k = k.to(q.dtype)
            qk = tl.dot(q, k, out_dtype=tl.float32) * qk_scale_prefix

            if SLIDING_WINDOW_SIZE > 0:
                valid = mask_t[:, None] & mask_n[None, :] & (
                    (prefix_len + offs_t[:, None]) <= (n_idx[None, :] + SLIDING_WINDOW_SIZE)
                )
            else:
                valid = mask_t[:, None] & mask_n[None, :]
            qk = tl.where(valid, qk, float("-inf"))

            row_max = tl.max(qk, 1)
            row_max_fixed = tl.where(row_max == float("-inf"), -1e20, row_max)
            n_e_max = tl.maximum(row_max_fixed, e_max)
            re_scale = tl.exp2(e_max - n_e_max)
            p = tl.exp2(qk - n_e_max[:, None])
            deno = deno * re_scale + tl.sum(p, 1)

            if PAGE_SIZE == 1:
                v_ptrs = (
                    V_Buffer
                    + kv_loc[:, None] * stride_vb_tok
                    + cur_kv_head * stride_vb_h
                    + offs_d[None, :]
                )
            else:
                v_ptrs = (
                    V_Buffer
                    + page_id[:, None] * stride_vb_page
                    + tok_in_p[:, None] * stride_vb_tok
                    + cur_kv_head * stride_vb_h
                    + offs_d[None, :]
                )
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)
            if IS_FP8_KV:
                v = v.to(q.dtype)
            dot = tl.dot(p.to(q.dtype), v, out_dtype=tl.float32)
            if IS_FP8_KV:
                acc = acc * re_scale[:, None] + dot * v_scale
            else:
                acc = acc * re_scale[:, None] + dot * v_scale
            e_max = n_e_max

    # Stage 1B: Non-causal Extend Block [0, q_len) handled once by split_id == 0
    if has_extend:
        # Pad 8 -> 16 for m16n8k16 tl.dot compatibility!
        offs_ne = tl.arange(0, 16)
        mask_ne = offs_ne < q_len
        ke_ptrs = (
            K_Extend
            + (q_start + offs_ne[None, :]) * stride_ke_tok
            + cur_kv_head * stride_ke_h
            + offs_d[:, None]
        )
        ke = tl.load(ke_ptrs, mask=mask_ne[None, :], other=0.0)
        qke = tl.dot(q, ke, out_dtype=tl.float32) * (sm_scale * LOG2E)
        valid_e = mask_t[:, None] & mask_ne[None, :]
        qke = tl.where(valid_e, qke, float("-inf"))

        row_max = tl.max(qke, 1)
        row_max_fixed = tl.where(row_max == float("-inf"), -1e20, row_max)
        n_e_max = tl.maximum(row_max_fixed, e_max)
        re_scale = tl.exp2(e_max - n_e_max)
        pe = tl.exp2(qke - n_e_max[:, None])
        deno = deno * re_scale + tl.sum(pe, 1)

        ve_ptrs = (
            V_Extend
            + (q_start + offs_ne[:, None]) * stride_ve_tok
            + cur_kv_head * stride_ve_h
            + offs_d[None, :]
        )
        ve = tl.load(ve_ptrs, mask=mask_ne[:, None], other=0.0)
        acc = acc * re_scale[:, None] + tl.dot(pe.to(q.dtype), ve, out_dtype=tl.float32)
        e_max = n_e_max

    # Normalize & emit partial output + log2 LSE
    no_kv = deno == 0.0
    deno_safe = tl.where(no_kv, 1.0, deno)
    lse = tl.where(no_kv, float("-inf"), e_max + tl.log2(deno_safe))
    tl.store(Mid_LSE + slot_id * stride_ml_slot + offs_m, lse)

    o_partial = acc / deno_safe[:, None]
    mo_ptrs = (
        Mid_O
        + slot_id * stride_mo_slot
        + offs_m[:, None] * stride_mo_m
        + offs_d[None, :]
    )
    tl.store(mo_ptrs, o_partial, mask=mask_t[:, None])


@triton.jit
def _dmtp_gqa_splitkv_stage2_kernel(
    Mid_O,              # [B * H_KV * NUM_SPLITS, BLOCK_M, D] fp32
    Mid_LSE,            # [B * H_KV * NUM_SPLITS, BLOCK_M] fp32
    QO_Indptr,          # [B + 1] int32
    O_Extend,           # [total_q, H_Q, D] bf16
    stride_mo_slot, stride_mo_m,
    stride_ml_slot,
    stride_o_tok, stride_o_h,
    H_KV,
    NUM_SPLITS: tl.constexpr,
    G_SIZE: tl.constexpr,
    L_EXT_CAP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    cur_seq = tl.program_id(0)
    cur_q_head = tl.program_id(1)
    t = tl.program_id(2)

    q_start = tl.load(QO_Indptr + cur_seq)
    q_len = tl.load(QO_Indptr + cur_seq + 1) - q_start
    if t >= q_len:
        return

    cur_kv_head = cur_q_head // G_SIZE
    g = cur_q_head % G_SIZE
    m_idx = g * L_EXT_CAP + t
    base_slot = (cur_seq * H_KV + cur_kv_head) * NUM_SPLITS

    offs_d = tl.arange(0, HEAD_DIM)
    acc = tl.zeros([HEAD_DIM], dtype=tl.float32)
    e_max = -float("inf")
    deno = 0.0

    for sp in range(0, NUM_SPLITS):
        slot = base_slot + sp
        lse_s = tl.load(Mid_LSE + slot * stride_ml_slot + m_idx)
        if lse_s > -1e20:
            n_max = tl.maximum(e_max, lse_s)
            old_scale = tl.exp2(e_max - n_max)
            new_w = tl.exp2(lse_s - n_max)
            o_s = tl.load(Mid_O + slot * stride_mo_slot + m_idx * stride_mo_m + offs_d)
            acc = acc * old_scale + o_s * new_w
            deno = deno * old_scale + new_w
            e_max = n_max

    o_final = tl.where(deno > 0.0, acc / tl.where(deno > 0.0, deno, 1.0), 0.0)
    tl.store(
        O_Extend + (q_start + t) * stride_o_tok + cur_q_head * stride_o_h + offs_d,
        o_final.to(O_Extend.dtype.element_ty),
    )


def dmtp_gqa_splitkv_fwd(
    q_extend: torch.Tensor,
    k_extend: torch.Tensor,
    v_extend: torch.Tensor,
    o_extend: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    custom_mask: Optional[torch.Tensor],
    is_causal: bool,
    mask_indptr: Optional[torch.Tensor],
    max_len_extend: int,
    k_scale=1.0,
    v_scale=1.0,
    sm_scale: Optional[float] = None,
    logit_cap: float = 0.0,
    sliding_window_size: int = -1,
    sinks: Optional[torch.Tensor] = None,
    window_kv_offsets: Optional[torch.Tensor] = None,
    xai_temperature_len: int = -1,
    page_size: int = 1,
    num_splits_override: Optional[int] = None,
    block_n_override: Optional[int] = None,
    num_warps_override: Optional[int] = None,
    num_stages_override: Optional[int] = None,
    req_to_token: Optional[torch.Tensor] = None,
    req_pool_indices: Optional[torch.Tensor] = None,
) -> bool:
    """Drop-in fast path for non-causal GQA-8 x Block<=8 (hd=256) DMTP Draft attention.

    Returns True if executed, False if unsupported (caller falls back to extend_attention_fwd).
    """
    if os.environ.get("SGLANG_DMTP_GQA_SPLITKV", "1") == "0":
        return False
    if (
        is_causal
        or custom_mask is not None
        or sinks is not None
        or (logit_cap is not None and float(logit_cap) > 0.0)
        or (xai_temperature_len is not None and int(xai_temperature_len) > 0)
        or not q_extend.is_cuda
        or q_extend.dtype != torch.bfloat16
        or k_extend.dtype != torch.bfloat16
        or v_extend.dtype != torch.bfloat16
    ):
        return False

    h_q = int(q_extend.shape[1])
    h_kv = int(k_extend.shape[1])
    head_dim = int(q_extend.shape[2])
    v_head_dim = int(v_extend.shape[2])
    l_ext = int(max_len_extend)
    if (
        head_dim != 256
        or v_head_dim != 256
        or h_kv <= 0
        or h_q != h_kv * 8
        or l_ext <= 0
        or l_ext > 8
        or q_extend.stride(-1) != 1
        or k_extend.stride(-1) != 1
        or v_extend.stride(-1) != 1
        or o_extend.stride(-1) != 1
        or k_buffer.stride(-1) != 1
        or v_buffer.stride(-1) != 1
    ):
        return False

    is_fp8_kv = k_buffer.dtype == torch.float8_e4m3fn and v_buffer.dtype == torch.float8_e4m3fn
    if not is_fp8_kv and (k_buffer.dtype != torch.bfloat16 or v_buffer.dtype != torch.bfloat16):
        return False

    bs = int(qo_indptr.shape[0]) - 1
    if bs <= 0:
        return True

    if sm_scale is None:
        sm_scale = 1.0 / (head_dim ** 0.5)
    try:
        k_scale_f = float(k_scale) if k_scale is not None else 1.0
    except (TypeError, ValueError):
        k_scale_f = 1.0
    try:
        v_scale_f = float(v_scale) if v_scale is not None else 1.0
    except (TypeError, ValueError):
        v_scale_f = 1.0

    # SGLang KV buffers are 3-D [max_slots, H_KV, D] even when page_size > 1
    ps = int(page_size)
    if k_buffer.ndim == 4:
        k_buf = k_buffer.view(-1, h_kv, head_dim)
        v_buf = v_buffer.view(-1, h_kv, head_dim)
    else:
        k_buf = k_buffer
        v_buf = v_buffer
    skb_tok, skb_h = k_buf.stride(0), k_buf.stride(1)
    svb_tok, svb_h = v_buf.stride(0), v_buf.stride(1)
    skb_page = skb_tok * ps if ps > 1 else 0
    svb_page = svb_tok * ps if ps > 1 else 0

    num_splits = num_splits_override if num_splits_override is not None else choose_num_splits(bs, h_kv)
    total_slots = bs * h_kv * num_splits
    g_size = 8
    l_ext_cap = 8
    block_m = g_size * l_ext_cap  # 64
    if block_n_override is not None:
        block_n = block_n_override
    elif (not is_fp8_kv) and bs >= 16:
        block_n = 16
    else:
        block_n = 32
    num_warps = num_warps_override if num_warps_override is not None else 4
    num_stages = num_stages_override if num_stages_override is not None else 3

    mid_o, mid_lse = _get_splitkv_scratch(
        q_extend.device, total_slots, g_size, l_ext_cap, head_dim
    )

    sw = int(sliding_window_size) if sliding_window_size is not None and int(sliding_window_size) > 0 else -1

    use_r2t = (kv_indices is None or kv_indices.numel() == 0)
    if use_r2t:
        if req_to_token is None or req_pool_indices is None:
            return False
        kv_indices_arg = req_pool_indices
        r2t_arg = req_to_token
        rpool_arg = req_pool_indices
        stride_r2t = req_to_token.stride(0)
    else:
        kv_indices_arg = kv_indices
        r2t_arg = kv_indices
        rpool_arg = kv_indptr
        stride_r2t = 0

    _dmtp_gqa_splitkv_stage1_kernel[(bs, h_kv, num_splits)](
        q_extend, k_extend, v_extend, k_buf, v_buf,
        qo_indptr, kv_indptr, kv_indices_arg,
        r2t_arg, rpool_arg,
        mid_o, mid_lse,
        q_extend.stride(0), q_extend.stride(1),
        k_extend.stride(0), k_extend.stride(1),
        v_extend.stride(0), v_extend.stride(1),
        skb_page, skb_tok, skb_h,
        svb_page, svb_tok, svb_h,
        mid_o.stride(0), mid_o.stride(1),
        mid_lse.stride(0),
        stride_r2t,
        float(sm_scale),
        k_scale_f,
        v_scale_f,
        h_kv,
        num_splits,
        SLIDING_WINDOW_SIZE=sw,
        G_SIZE=g_size,
        L_EXT_CAP=l_ext_cap,
        BLOCK_M=block_m,
        HEAD_DIM=head_dim,
        BLOCK_N=block_n,
        PAGE_SIZE=ps,
        IS_FP8_KV=is_fp8_kv,
        USE_REQ_TO_TOKEN=use_r2t,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    _dmtp_gqa_splitkv_stage2_kernel[(bs, h_q, l_ext)](
        mid_o, mid_lse, qo_indptr, o_extend,
        mid_o.stride(0), mid_o.stride(1),
        mid_lse.stride(0),
        o_extend.stride(0), o_extend.stride(1),
        h_kv,
        NUM_SPLITS=num_splits,
        G_SIZE=g_size,
        L_EXT_CAP=l_ext_cap,
        HEAD_DIM=head_dim,
        num_warps=4,
    )
    return True
