#!/usr/bin/env python3
"""Unit parity + CUDA Graph changed-input replay tests for all SM89 Qwen4 kernels."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from sglang.srt.layers.sm89_qwen4_ext import load_sm89_ext


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0).item()


def test_dense_and_lmhead():
    p4 = load_sm89_ext("p4")
    p5 = load_sm89_ext("p5")
    assert p4 is not None and p5 is not None
    x = torch.randn(8, 2048, dtype=torch.bfloat16, device="cuda") * 0.2
    w_bf16 = torch.randn(4096, 2048, dtype=torch.bfloat16, device="cuda") * 0.1
    ws = w_bf16.abs().amax(dim=1).float().clamp(min=1e-6) / 448.0
    w_fp8 = (w_bf16.float() / ws[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    ref = F.linear(x.float(), w_fp8.float() * ws[:, None]).to(torch.bfloat16)

    o4 = p4.dense_decode_tc_pc(x, w_fp8, ws, None)
    o5 = p5.dense_decode_tc_pc_v2(x, w_fp8, ws, None)
    assert _cos(o4, ref) > 0.9999 and _cos(o5, ref) > 0.9999
    print(f"[PASS] Dense TC PC (p4={_cos(o4, ref):.6f}, p5_v2={_cos(o5, ref):.6f})")


def test_moe_v5():
    p1 = load_sm89_ext("p1")
    p5 = load_sm89_ext("p5")
    assert p1 is not None and p5 is not None
    x = torch.randn(8, 2048, dtype=torch.bfloat16, device="cuda") * 0.2
    w13 = torch.randint(0, 120, (256, 1024, 2048), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    w2 = torch.randint(0, 120, (256, 2048, 512), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    s13 = torch.full((256, 8, 16), 0.01, dtype=torch.float32, device="cuda")
    s2 = torch.full((256, 16, 4), 0.01, dtype=torch.float32, device="cuda")
    tids = torch.randint(0, 40, (8, 8), dtype=torch.int32, device="cuda")
    twts = torch.full((8, 8), 0.125, dtype=torch.float32, device="cuda")
    ref = p1.moe_decode_gemv_small_m(x, w13, s13, w2, s2, twts, tids)
    out = p5.moe_decode_v5(x, w13, s13, w2, s2, twts, tids)
    c = _cos(out, ref)
    assert c > 0.9999
    # Extreme outlier regression test: must never overflow FP16 / produce NaN
    x_big = x.clone() * 40.0
    x_big[0, :32] = 120.0
    w13_big = (torch.randn(256, 1024, 2048, device="cuda") * 200.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    w2_big = (torch.randn(256, 2048, 512, device="cuda") * 200.0).clamp(-448, 448).to(torch.float8_e4m3fn)
    out_big = p5.moe_decode_v5(x_big, w13_big, s13, w2_big, s2, twts, tids)
    assert torch.isfinite(out_big).all(), "NaN/Inf detected in MoE v5 under outlier activations!"
    for _ in range(10):
        assert torch.equal(out_big, p5.moe_decode_v5(x_big, w13_big, s13, w2_big, s2, twts, tids))
    print(f"[PASS] MoE Decode v5 parallel-scan (cos={c:.6f}, outlier finite=True, det=True)")


def test_dflash_splitkv_and_silu_quant():
    p6 = load_sm89_ext("p6_dec")
    assert p6 is not None
    # 1. DFlash2 Split-KV BF16 with int64 qo_indptr & kv_indices
    B, QL, L = 1, 8, 2048
    q = torch.randn(B * QL, 16, 128, dtype=torch.bfloat16, device="cuda") * 0.2
    ke = torch.randn(B * QL, 2, 128, dtype=torch.bfloat16, device="cuda") * 0.2
    ve = torch.randn(B * QL, 2, 128, dtype=torch.bfloat16, device="cuda") * 0.2
    kb = torch.randn(4096, 2, 128, dtype=torch.bfloat16, device="cuda") * 0.2
    vb = torch.randn(4096, 2, 128, dtype=torch.bfloat16, device="cuda") * 0.2
    qo = torch.tensor([0, QL], dtype=torch.int64, device="cuda")
    kvp = torch.tensor([0, L], dtype=torch.int32, device="cuda")
    kvi = torch.randperm(4096, dtype=torch.int64, device="cuda")[:L].contiguous()
    out = torch.empty_like(q)
    scale = 1.0 / math.sqrt(128.0)
    p6.dflash_draft_splitkv_bf16(q, ke, ve, out, kb, vb, qo, kvp, kvi, scale, 2047, True)

    k_full = torch.cat([kb[kvi], ke], dim=0).repeat_interleave(8, dim=1)
    v_full = torch.cat([vb[kvi], ve], dim=0).repeat_interleave(8, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q.float(), k_full.float()) * scale
    q_pos = torch.arange(L, L + QL, device="cuda")[:, None]
    k_pos = torch.arange(L + QL, device="cuda")[None, :]
    mask = (k_pos <= q_pos) & (q_pos <= k_pos + 2047)
    ref = torch.einsum("hqk,khd->qhd", torch.softmax(scores.masked_fill(~mask[None], float("-inf")), dim=-1), v_full.float()).to(torch.bfloat16)
    c1 = _cos(out, ref)
    assert c1 > 0.9999

    # 2. Fused silu_mul_quant_fp8_g128
    c1_in = torch.randn(4096, 1024, dtype=torch.bfloat16, device="cuda") * 0.5
    q_fp8, q_s = p6.silu_mul_quant_fp8_g128(c1_in)
    ref_mid = F.silu(c1_in[:, :512].float()) * c1_in[:, 512:].float()
    deq = (q_fp8.float().view(4096, 4, 128) * q_s[:, :, None]).view(4096, 512)
    c2 = _cos(deq, ref_mid)
    assert c2 > 0.9998
    print(f"[PASS] DFlash Split-KV (cos={c1:.6f}) & Fused SiLU-FP8 (cos={c2:.6f})")


def test_p7_qsa_and_hc_v4_cuda_graph():
    p2 = load_sm89_ext("p2")
    p6 = load_sm89_ext("p6_dec")
    p7 = load_sm89_ext("p7_turbo")
    assert p2 is not None and p6 is not None and p7 is not None

    # QSA NVFP4 TC Split-KV + CUDA Graph changed-input replay
    n_slots = 4096
    kc = torch.randint(0, 255, (n_slots, 2, 128), dtype=torch.uint8, device="cuda")
    ks = torch.randint(1, 120, (n_slots, 2, 16), dtype=torch.uint8, device="cuda")
    vc = torch.randint(0, 255, (n_slots, 2, 128), dtype=torch.uint8, device="cuda")
    vs = torch.randint(1, 120, (n_slots, 2, 16), dtype=torch.uint8, device="cuda")
    r2t = torch.arange(n_slots, dtype=torch.int32, device="cuda").unsqueeze(0).contiguous()
    q = torch.randn(8, 16, 256, dtype=torch.bfloat16, device="cuda") * 0.2
    req = torch.zeros(8, dtype=torch.int32, device="cuda")
    kvl = torch.full((8,), 4000, dtype=torch.int32, device="cuda")
    tk = torch.randint(0, 3900, (8, 2048), dtype=torch.int32, device="cuda")

    ref_q = p2.qsa_decode_nvfp4(q, kc, ks, vc, vs, r2t, req, tk, kvl, 1.0 / 16.0, 0, 0, 0, 0, n_slots)
    out_q = p7.qsa_decode_nvfp4_tc_split(q, kc, ks, vc, vs, r2t, req, tk, kvl, 1.0 / 16.0, 0, 0, 0, 0, n_slots, 0)
    cq = _cos(out_q, ref_q)
    assert cq > 0.9999

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        og = p7.qsa_decode_nvfp4_tc_split(q, kc, ks, vc, vs, r2t, req, tk, kvl, 1.0 / 16.0, 0, 0, 0, 0, n_slots, 0)
    q.copy_(torch.randn_like(q) * 0.2)
    tk.copy_(torch.randint(0, 3900, (8, 2048), dtype=torch.int32, device="cuda"))
    g.replay()
    assert torch.equal(og, p7.qsa_decode_nvfp4_tc_split(q, kc, ks, vc, vs, r2t, req, tk, kvl, 1.0 / 16.0, 0, 0, 0, 0, n_slots, 0))

    # HC Mix v4 512-CTA + CUDA Graph changed-input replay
    x = torch.randn(8, 8192, dtype=torch.bfloat16, device="cuda") * 0.2
    wd = torch.randint(0, 120, (256, 8192), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    wsd = torch.full((256,), 0.01, dtype=torch.float32, device="cuda")
    wu = torch.randint(0, 120, (8192, 256), dtype=torch.uint8, device="cuda").view(torch.float8_e4m3fn)
    wsu = torch.full((8192,), 0.01, dtype=torch.float32, device="cuda")
    ref_h = p6.hc_mix_fp8_tc_small_m_v2(x, wd, wsd, wu, wsu)
    out_h = p7.hc_mix_fp8_tc_small_m_v4(x, wd, wsd, wu, wsu, 0)
    ch = _cos(out_h, ref_h)
    assert ch > 0.99999

    g2 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g2):
        oh = p7.hc_mix_fp8_tc_small_m_v4(x, wd, wsd, wu, wsu, 0)
    x.copy_(torch.randn_like(x) * 0.2)
    g2.replay()
    assert torch.equal(oh, p7.hc_mix_fp8_tc_small_m_v4(x, wd, wsd, wu, wsu, 0))
    print(f"[PASS] P7 QSA TC Split-KV (cos={cq:.6f}, CG bit-exact) & HC v4 512-CTA (cos={ch:.6f}, CG bit-exact)")


def test_p8_bf16_lt_and_flashqla_gdn():
    p8_bf16 = load_sm89_ext("p8_bf16")
    p8_gdn = load_sm89_ext("p8_gdn")
    assert p8_bf16 is not None and p8_gdn is not None

    # 1. Unlocked-4090 large-tile BF16 cuBLASLt GEMM
    x = torch.randn(2048, 2048, dtype=torch.bfloat16, device="cuda") * 0.2
    w = torch.randn(12288, 2048, dtype=torch.bfloat16, device="cuda") * 0.02
    ref = F.linear(x, w)
    out = p8_bf16.bf16_lt_linear(x, w)
    assert (out - ref).abs().max().item() <= 0.015625 and _cos(out, ref) > 0.99999

    # 2. FlashQLA-style SM89 Fused GDN Chunked Prefill (parity vs FLA Triton)
    from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule

    T, Hk, Hv, D = 2048, 16, 32, 128
    q = torch.randn(1, T, Hk, D, dtype=torch.bfloat16, device="cuda") * 0.2
    k = torch.randn(1, T, Hk, D, dtype=torch.bfloat16, device="cuda") * 0.2
    v = torch.randn(1, T, Hv, D, dtype=torch.bfloat16, device="cuda") * 0.2
    g = -torch.rand(1, T, Hv, dtype=torch.float32, device="cuda") * 0.5
    beta = torch.sigmoid(torch.randn(1, T, Hv, dtype=torch.bfloat16, device="cuda"))
    cu = torch.tensor([0, T], dtype=torch.long, device="cuda")
    idx = torch.tensor([0], dtype=torch.int32, device="cuda")
    s_ref = torch.randn(1, Hv, D, D, dtype=torch.bfloat16, device="cuda") * 0.1
    s_new = s_ref.clone()
    o_ref = chunk_gated_delta_rule(
        q, k, v, g=g, beta=beta, initial_state=s_ref, initial_state_indices=idx,
        cu_seqlens=cu, use_qk_l2norm_in_kernel=True, inplace_update=True,
    )[0]
    o_new = p8_gdn.flashqla_gdn_prefill_v3(
        q, k, v, g, beta, s_new, idx, cu, 1.0 / math.sqrt(D), True, True, 0
    )
    co = _cos(o_new, o_ref)
    cs = _cos(s_new, s_ref)
    assert co > 0.9999 and cs > 0.9999
    print(f"[PASS] P8 BF16-LT (max_err={(out-ref).abs().max().item():.5f}) & FlashQLA-GDN (O cos={co:.6f}, S cos={cs:.6f})")


def test_nvfp4_hicache_roundtrip():
    from sglang.srt.mem_cache.device_pool_info import (
        KVBufferLayout,
        KVBuffers,
        KVScaleBuffers,
        KVScaleLayout,
        MHABufferInfo,
    )
    from sglang.srt.mem_cache.pool_host.mha import get_mha_host_pool_cls

    num_layers, page_size, dev_pages = 10, 64, 32
    num_slots, H, D_packed, D_sf = dev_pages * page_size, 2, 128, 16
    k_bufs = [torch.randint(0, 256, (num_slots, H, D_packed), dtype=torch.uint8, device="cuda") for _ in range(num_layers)]
    v_bufs = [torch.randint(0, 256, (num_slots, H, D_packed), dtype=torch.uint8, device="cuda") for _ in range(num_layers)]
    ks_bufs = [torch.randint(0, 256, (num_slots, H, D_sf), dtype=torch.uint8, device="cuda") for _ in range(num_layers)]
    vs_bufs = [torch.randint(0, 256, (num_slots, H, D_sf), dtype=torch.uint8, device="cuda") for _ in range(num_layers)]
    info = MHABufferInfo(
        buffers=KVBuffers(
            k=tuple(k_bufs),
            v=tuple(v_bufs),
            k_data_ptrs=torch.tensor([b.data_ptr() for b in k_bufs], dtype=torch.uint64, device="cuda"),
            v_data_ptrs=torch.tensor([b.data_ptr() for b in v_bufs], dtype=torch.uint64, device="cuda"),
            layout=KVBufferLayout.NHD,
        ),
        page_size=page_size,
        head_num=H,
        head_dim=D_packed,
        v_head_dim=D_packed,
        dtype=torch.uint8,
        device=torch.device("cuda:0"),
        scales=KVScaleBuffers(k=tuple(ks_bufs), v=tuple(vs_bufs), layout=KVScaleLayout.TOKEN),
    )
    host_pool = get_mha_host_pool_cls(info)(
        info,
        host_to_device_ratio=2.0,
        host_size=0,
        page_size=page_size,
        layout="page_first",
        pin_memory=True,
        device="cpu",
        device_capacity_tokens=num_slots - page_size,
        start_layer=0,
        end_layer=num_layers,
    )
    dev_idx = torch.cat([torch.arange(p * page_size, (p + 1) * page_size, dtype=torch.int64, device="cuda") for p in (3, 7, 15, 29)])
    host_idx = torch.cat([torch.arange(p * page_size, (p + 1) * page_size, dtype=torch.int64, device="cpu") for p in (1, 5, 10, 20)])
    gt = [(k_bufs[l][dev_idx].clone(), v_bufs[l][dev_idx].clone(), ks_bufs[l][dev_idx].clone(), vs_bufs[l][dev_idx].clone()) for l in range(num_layers)]
    host_pool.backup_from_device_all_layer(None, host_idx, dev_idx, io_backend="kernel")
    torch.cuda.synchronize()
    dst_idx = torch.cat([torch.arange(p * page_size, (p + 1) * page_size, dtype=torch.int64, device="cuda") for p in (2, 8, 12, 25)])
    for l in range(num_layers):
        k_bufs[l][dst_idx] = v_bufs[l][dst_idx] = ks_bufs[l][dst_idx] = vs_bufs[l][dst_idx] = 0
        host_pool.load_to_device_per_layer(None, host_idx.cuda(), dst_idx, l, io_backend="kernel")
    torch.cuda.synchronize()
    for l in range(num_layers):
        gk, gv, gks, gvs = gt[l]
        assert torch.equal(k_bufs[l][dst_idx], gk) and torch.equal(v_bufs[l][dst_idx], gv)
        assert torch.equal(ks_bufs[l][dst_idx], gks) and torch.equal(vs_bufs[l][dst_idx], gvs)
    host_pool.destroy()
    print("[PASS] NVFP4 (fp4_e4m3_block16 + TOKEN scales) HiCache GPU<->Host bit-exact roundtrip")


if __name__ == "__main__":
    torch.manual_seed(0)
    test_dense_and_lmhead()
    test_moe_v5()
    test_dflash_splitkv_and_silu_quant()
    test_p7_qsa_and_hc_v4_cuda_graph()
    test_p8_bf16_lt_and_flashqla_gdn()
    test_nvfp4_hicache_roundtrip()
    print("ALL SM89 KERNEL TESTS PASSED!")
