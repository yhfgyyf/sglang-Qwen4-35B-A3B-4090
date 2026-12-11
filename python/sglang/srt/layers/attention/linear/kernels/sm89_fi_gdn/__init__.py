# SPDX-License-Identifier: Apache-2.0
"""SM89 (RTX 4090) Extreme-Optimized FlashInfer Qwen4 GDN Prefill & Decode."""
from __future__ import annotations

from collections import OrderedDict
import logging
import os
from typing import Optional, Sequence, Tuple

import torch

from .consumer_bf16_pool import fused_forward_pool
from .consumer_bf16_pool_fused_norm import fused_forward_pool_gated_norm
from .precompute_gqa2 import precompute_gqa2
from .qk_norm_sm89 import qk_l2norm_sm89

logger = logging.getLogger(__name__)

_SM_COUNT_CACHE: dict[str, int] = {}


def _get_sm_count(device: torch.device) -> int:
    key = str(device)
    cnt = _SM_COUNT_CACHE.get(key)
    if cnt is None:
        cnt = int(torch.cuda.get_device_properties(device).multi_processor_count)
        _SM_COUNT_CACHE[key] = cnt
    return cnt

_PLAN_CACHE: OrderedDict[tuple, tuple[torch.Tensor, torch.Tensor, int, int]] = OrderedDict()
_PLAN_CACHE_MAX = 512

# Per-device grow-only workspace buffers: (a_buf, pref_buf, q_norm_buf, k_norm_buf)
_WORKSPACES: dict[tuple, dict[str, torch.Tensor]] = {}


def _get_plan(
    lengths: Tuple[int, ...],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, int, int]:
    """Return cached (indices [slots, 2], segments [nseg, 4], slots, nseg) on GPU."""
    key = (lengths, str(device))
    cached = _PLAN_CACHE.get(key)
    if cached is not None:
        _PLAN_CACHE.move_to_end(key)
        return cached

    segs = []
    idxs = []
    offset = 0
    for raw, L in enumerate(lengths):
        if L > 0:
            end = offset + L
            segs.append((offset, end, raw, 1))
            for pos in range(offset, end, 32):
                idxs.append((pos, end))
            offset = end

    nseg = len(segs)
    slots = len(idxs)
    if nseg == 0:
        seg_t = torch.empty((0, 4), dtype=torch.int64, device=device)
        idx_t = torch.empty((0, 2), dtype=torch.int64, device=device)
    else:
        seg_t = torch.tensor(segs, dtype=torch.int64, device=device)
        idx_t = torch.tensor(idxs, dtype=torch.int64, device=device)

    val = (idx_t, seg_t, slots, nseg)
    _PLAN_CACHE[key] = val
    if len(_PLAN_CACHE) > _PLAN_CACHE_MAX:
        _PLAN_CACHE.popitem(last=False)
    return val


def _get_workspace(
    device: torch.device,
    dtype: torch.dtype,
    g_dtype: torch.dtype,
    T: int,
    Hk: int,
    Hv: int,
    need_qk_buf: bool,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    key = (str(device), dtype, g_dtype, Hk, Hv)
    ws = _WORKSPACES.get(key)
    if ws is None:
        ws = {}
        _WORKSPACES[key] = ws

    a_buf = ws.get("a")
    if a_buf is None or a_buf.shape[0] < T:
        alloc_T = max(T, 8192)
        a_buf = torch.empty((alloc_T, Hv, 32), device=device, dtype=dtype)
        ws["a"] = a_buf
    pref_buf = ws.get("pref")
    if pref_buf is None or pref_buf.shape[0] < T:
        alloc_T = max(T, 8192)
        pref_buf = torch.empty((alloc_T, Hv), device=device, dtype=g_dtype)
        ws["pref"] = pref_buf

    q_buf = k_buf = None
    if need_qk_buf:
        q_buf = ws.get("q_norm")
        k_buf = ws.get("k_norm")
        if q_buf is None or q_buf.shape[0] < T:
            alloc_T = max(T, 2048)
            q_buf = torch.empty((alloc_T, Hk, 128), device=device, dtype=dtype)
            k_buf = torch.empty((alloc_T, Hk, 128), device=device, dtype=dtype)
            ws["q_norm"] = q_buf
            ws["k_norm"] = k_buf
        q_buf = q_buf[:T]
        k_buf = k_buf[:T]

    return a_buf[:T], pref_buf[:T], q_buf, k_buf


def can_run_sm89_fi_gdn_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: Optional[torch.Tensor],
    query_start_loc: Optional[torch.Tensor],
) -> bool:
    if (
        ssm_states is None
        or query_start_loc is None
        or not q.is_cuda
        or q.dtype != torch.bfloat16
        or k.dtype != torch.bfloat16
        or v.dtype != torch.bfloat16
        or ssm_states.dtype not in (torch.bfloat16, torch.float32)
        or q.dim() != 4
        or q.shape[0] != 1
        or q.shape[3] != 128
        or v.shape[3] != 128
        or v.shape[2] != 2 * q.shape[2]  # GQA-2 (Qwen4: Hk=16, Hv=32)
        or g.dtype not in (torch.float32, torch.bfloat16)
        or beta.dtype not in (torch.float32, torch.bfloat16)
    ):
        return False
    # Inner state layout must be contiguous [HV, 128, 128] (arbitrary outer slot pitch supported)
    if (
        ssm_states.dim() != 4
        or ssm_states.shape[1] != v.shape[2]
        or ssm_states.shape[2] != 128
        or ssm_states.shape[3] != 128
        or ssm_states.stride(-1) != 1
        or ssm_states.stride(-2) != 128
        or ssm_states.stride(-3) != 16384
        or not ssm_states.is_contiguous()
    ):
        return False
    return True


def sm89_fi_gdn_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    ssm_states: torch.Tensor,
    cache_indices: Optional[torch.Tensor],
    query_start_loc: torch.Tensor,
    *,
    scale: Optional[float] = None,
    use_qk_l2norm_in_kernel: bool = True,
    inplace_update: bool = True,
    extend_seq_lens_cpu: Optional[Sequence[int]] = None,
    output: Optional[torch.Tensor] = None,
    fused_norm_z: Optional[torch.Tensor] = None,
    fused_norm_weight: Optional[torch.Tensor] = None,
    fused_norm_eps: float = 1e-6,
    fused_norm_done: Optional[list] = None,
    fused_norm_activation: str = "silu",
) -> torch.Tensor:
    """Drop-in SM89 extreme-optimized FlashInfer Qwen4 GDN Chunked Prefill.

    Inputs follow SGLang GDNTritonKernel.extend convention:
      q, k: [1, T, Hk, 128] BF16
      v:    [1, T, Hv, 128] BF16  (Hv == 2 * Hk)
      g, beta: [1, T, Hv] FP32/BF16 (log-domain g)
      ssm_states: [pool, Hv, 128, 128] BF16/FP32 (V-first [V, K])
      cache_indices: [B] int32/int64 (negative values denote padding/skip)
      query_start_loc: [B + 1] int32/int64
    Returns:
      output: [1, T, Hv, 128] BF16
    """
    T = q.shape[1]
    Hk = q.shape[2]
    Hv = v.shape[2]

    if T == 0:
        return output if output is not None else torch.empty_like(v)

    # Resolve sequence lengths with ZERO GPU->CPU sync whenever possible
    if extend_seq_lens_cpu is not None and len(extend_seq_lens_cpu) == query_start_loc.numel() - 1:
        lengths = tuple(int(x) for x in extend_seq_lens_cpu)
        if sum(lengths) != T:
            cu = query_start_loc.tolist()
            lengths = tuple(int(cu[i + 1] - cu[i]) for i in range(len(cu) - 1))
    elif query_start_loc.numel() == 2:
        lengths = (T,)
    else:
        cu = query_start_loc.tolist()
        lengths = tuple(int(cu[i + 1] - cu[i]) for i in range(len(cu) - 1))

    indices, segments, slots, nseg = _get_plan(lengths, q.device)
    if nseg == 0:
        return output if output is not None else torch.empty_like(v)

    qf = q[0].contiguous()
    kf = k[0].contiguous()
    vf = v[0].contiguous()
    gf = g[0].contiguous()
    bf = beta[0].contiguous()
    sidx = cache_indices.contiguous() if cache_indices is not None else None
    out_3d = output[0].contiguous() if output is not None else torch.empty_like(vf)

    if scale is None:
        scale = 128.0 ** -0.5

    # SM89 Optimal Adaptive Dispatch Policy (verified via Gate G5/G6 across B=1..16, T=256..8192):
    # - B=1 (nseg==1): V32 fills all 128 SMs (Grid=(4,32,1)=128 CTAs, 0 spill, 0 BC_ld).
    #   For T<=2048 separate prealloc 1-pass qk_l2norm + V32(l2=F) is fastest (22-113us).
    #   For T>2048 fused in-SMEM L2-norm avoids 128MB HBM roundtrip (236-468us).
    # - B>=2 (nseg>=2): V64 fills 128+ SMs (Grid=(2,32,nseg)) with 2x less Q/K traffic,
    #   and Producer WG3 hides fused in-SMEM L2-norm completely (~310-343us = ~95% HBM roofline!).
    bdv = 32 if nseg == 1 else 64
    use_sep_norm = bool(use_qk_l2norm_in_kernel and nseg == 1 and T <= 2048)
    fused_l2 = bool(use_qk_l2norm_in_kernel and not use_sep_norm)

    a_buf, pref_buf, q_norm_buf, k_norm_buf = _get_workspace(
        q.device, qf.dtype, gf.dtype, T, Hk, Hv, need_qk_buf=use_sep_norm
    )

    if use_sep_norm:
        qk_l2norm_sm89(qf, kf, q_norm_buf, k_norm_buf)
        q_in, k_in = q_norm_buf, k_norm_buf
    else:
        q_in, k_in = qf, kf

    precompute_gqa2(k_in, bf, gf, indices, a=a_buf, prefix=pref_buf, do_l2norm=fused_l2)

    # V24-5: Fused Gated RMSNorm (SiLU) via WG3 overlapped cp.async(Z) + superblock L2 reduction.
    # Requires co-resident CTAs <= SM count (B=1 bdv=32 -> 128 CTAs; B=2 bdv=64 -> 128 CTAs).
    _v_blocks = 128 // bdv
    _can_fuse_norm = (
        fused_norm_z is not None
        and fused_norm_weight is not None
        and fused_norm_done is not None
        and os.environ.get("SGLANG_QWEN4_SM89_FI_GDN_FUSED_NORM", "1") == "1"
        and nseg in (1, 2)
        and ((nseg == 1 and T >= 1024) or (nseg == 2 and T >= 1024))
        and _v_blocks * Hv * nseg <= _get_sm_count(q.device)
        and not torch.cuda.is_current_stream_capturing()
        and fused_norm_z.is_cuda
        and fused_norm_z.dtype == qf.dtype
        and fused_norm_z.dim() == 3
        and fused_norm_z.shape == (T, Hv, 128)
        and fused_norm_z.stride(2) == 1
        and fused_norm_z.stride(1) == 128
        and fused_norm_z.stride(0) >= Hv * 128
        and (fused_norm_z.stride(0) % 8) == 0
        and (fused_norm_z.data_ptr() % 16) == 0
        and fused_norm_weight.is_cuda
        and fused_norm_weight.is_contiguous()
        and fused_norm_weight.shape == (128,)
        and fused_norm_weight.dtype in (torch.bfloat16, torch.float16, torch.float32)
    )
    if _can_fuse_norm:
        _sb_k = 16 if bdv == 32 else 8
        _max_grp = Hv if nseg == 1 else (2 * Hv)
        fused_forward_pool_gated_norm(
            q_in, k_in, vf, a_buf, pref_buf, bf, fused_norm_z, fused_norm_weight,
            segments, ssm_states, sidx,
            output=out_3d,
            bdv=bdv,
            sb_k=_sb_k,
            max_grp=_max_grp,
            scale=scale,
            eps=fused_norm_eps,
            state_v_first=True,
            inplace_update=inplace_update,
            do_l2norm=fused_l2,
            use_sigmoid=(fused_norm_activation == "sigmoid"),
        )
        fused_norm_done[0] = True
    else:
        fused_forward_pool(
            q_in, k_in, vf, a_buf, pref_buf, bf, segments, ssm_states, sidx,
            output=out_3d, bdv=bdv, scale=scale, state_v_first=True,
            inplace_update=inplace_update, do_l2norm=fused_l2,
        )
    if output is not None and output[0].data_ptr() != out_3d.data_ptr():
        output[0].copy_(out_3d)
        return output
    return out_3d.unsqueeze(0)


_PREWARMED_KEYS: set[tuple] = set()

def prewarm_sm89_fi_gdn(
    device: torch.device,
    hk: int = 16,
    hv: int = 32,
    state_dtype: torch.dtype = torch.bfloat16,
    beta_dtype: torch.dtype = torch.bfloat16,
    idx_dtype: torch.dtype = torch.int32,
) -> None:
    """Compile all 3 SM89 GDN variants once at startup (zero JIT stall on first request)."""
    pkey = (str(device), hk, hv, state_dtype, beta_dtype, idx_dtype)
    if pkey in _PREWARMED_KEYS:
        return
    _PREWARMED_KEYS.add(pkey)
    try:
        # Warmup small dummy tensors for all 3 dispatch paths:
        # 1) B=1 T<=2048 (sep l2norm + V32 l2=F)
        # 2) B=1 T>2048  (fused l2 + V32 l2=T)
        # 3) B>=2        (fused l2 + V64 l2=T)
        pool = torch.zeros((4, hv, 128, 128), dtype=state_dtype, device=device)
        for T_w, lens, use_l2, force_t in [
            (64, (64,), True, False),
            (64, (32, 32), True, False),
            (64, (32, 32), False, False),
        ]:
            q = torch.zeros((1, T_w, hk, 128), dtype=torch.bfloat16, device=device)
            k = torch.zeros((1, T_w, hk, 128), dtype=torch.bfloat16, device=device)
            v = torch.zeros((1, T_w, hv, 128), dtype=torch.bfloat16, device=device)
            g = torch.zeros((1, T_w, hv), dtype=torch.float32, device=device)
            b = torch.zeros((1, T_w, hv), dtype=beta_dtype, device=device)
            sidx = torch.arange(len(lens), dtype=idx_dtype, device=device)
            cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0).tolist()), dtype=torch.int64, device=device)
            sm89_fi_gdn_prefill(
                q, k, v, g, b, pool, sidx, cu,
                use_qk_l2norm_in_kernel=use_l2, inplace_update=True, extend_seq_lens_cpu=lens,
            )
        # Also compile V32 with do_l2norm=True (used for B=1, T>2048) without allocating T>2048
        q = torch.zeros((64, hk, 128), dtype=torch.bfloat16, device=device)
        k = torch.zeros((64, hk, 128), dtype=torch.bfloat16, device=device)
        v = torch.zeros((64, hv, 128), dtype=torch.bfloat16, device=device)
        g = torch.zeros((64, hv), dtype=torch.float32, device=device)
        b = torch.zeros((64, hv), dtype=beta_dtype, device=device)
        sidx = torch.zeros((1,), dtype=idx_dtype, device=device)
        indices, segments, _, _ = _get_plan((64,), device)
        a_buf, pref_buf, _, _ = _get_workspace(device, torch.bfloat16, torch.float32, 64, hk, hv, False)
        precompute_gqa2(k, b, g, indices, a=a_buf, prefix=pref_buf, do_l2norm=True)
        fused_forward_pool(
            q, k, v, a_buf, pref_buf, b, segments, pool, sidx,
            bdv=32, scale=128.0 ** -0.5, state_v_first=True, inplace_update=True, do_l2norm=True,
        )
        # V24-5: Prewarm fused Gated RMSNorm variants (bdv=32 sb_k=16 for B=1; bdv=64 sb_k=8 for B=2)
        if os.environ.get("SGLANG_QWEN4_SM89_FI_GDN_FUSED_NORM", "1") == "1":
            sm_cnt = _get_sm_count(device)
            nw_w = torch.ones((128,), dtype=torch.bfloat16, device=device)
            for _lens, _bdv, _sb_k, _max_grp in [
                ((64,), 32, 16, hv),
                ((32, 32), 64, 8, 2 * hv),
            ]:
                if (128 // _bdv) * hv * len(_lens) <= sm_cnt:
                    _Tw = sum(_lens)
                    _qkvz_w = torch.zeros((_Tw, 12288), dtype=torch.bfloat16, device=device)
                    _z_w = _qkvz_w[:, 8192:12288].view(_Tw, hv, 128)
                    _sidx_w = torch.arange(len(_lens), dtype=idx_dtype, device=device)
                    _ind_w, _seg_w, _, _ = _get_plan(_lens, device)
                    _ab_w, _pb_w, _, _ = _get_workspace(device, torch.bfloat16, torch.float32, _Tw, hk, hv, False)
                    for _b_dt in (torch.float32, beta_dtype) if beta_dtype != torch.float32 else (torch.float32,):
                        _bw = torch.zeros((_Tw, hv), dtype=_b_dt, device=device)
                        for _use_sig, _l2 in ((True, True), (True, False), (False, False)):
                            fused_forward_pool_gated_norm(
                                q, k, v, _ab_w, _pb_w, _bw, _z_w, nw_w,
                                _seg_w, pool, _sidx_w,
                                bdv=_bdv, sb_k=_sb_k, max_grp=_max_grp,
                                scale=128.0 ** -0.5, eps=1e-6,
                                state_v_first=True, inplace_update=True, do_l2norm=_l2,
                                use_sigmoid=_use_sig,
                            )
        torch.cuda.synchronize()
        logger.info("[SM89-FI-GDN] Prewarmed SM89 FlashInfer GDN kernels (V32/V64 + V24-5 Fused Gated Norm, %s state)", state_dtype)
    except Exception as e:
        logger.warning("[SM89-FI-GDN] Prewarm failed (will compile lazily): %s", e)
