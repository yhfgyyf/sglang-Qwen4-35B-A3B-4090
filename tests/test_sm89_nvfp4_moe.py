#!/usr/bin/env python3
"""3-Reference Parity, CUDA Graph Safety, and Micro-Benchmark for SM89 NVFP4 MoE Kernels.

Compares on real Qwen4-35B-A3B-NVFP4 Layer 0 weights (E=256, H=2048, I=512, topk=8):
  1. Exact FP32 reference (dequant E2M1 * e4m3_scale * scale2 -> FP32 GEMM/SwiGLU)
  2. Stock SGLang Marlin W4A16 (moe_wna16_marlin_gemm)
  3. Our SM89 Decode W4A16/FP32 GEMV (nvfp4_moe_decode)
  4. Our SM89 Prefill W4A8 FP8 QMMA.16832 (nvfp4_moe_prefill_w4a8_fp8, BM=32 & BM=64)
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import struct
import time

import torch
import torch.nn.functional as F

E2M1_LUT = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float32,
)


def load_real_layer_nvfp4(model_dir: str, layer_id: int = 0, device: str = "cuda"):
    """Load real Layer `layer_id` NVFP4 routed expert weights from safetensors."""
    idx = json.load(open(f"{model_dir}/model.safetensors.index.json"))["weight_map"]
    prefix = f"model.language_model.layers.{layer_id}.mlp.experts."
    needed_shards = sorted({idx[k] for k in idx if k.startswith(prefix)})

    E, I, H = 256, 512, 2048
    w13 = torch.empty((E, 2 * I, H // 2), dtype=torch.uint8)
    w13_s = torch.empty((E, 2 * I, H // 16), dtype=torch.float8_e4m3fn)
    w13_s2 = torch.empty((E, 2), dtype=torch.float32)
    w2 = torch.empty((E, H, I // 2), dtype=torch.uint8)
    w2_s = torch.empty((E, H, I // 16), dtype=torch.float8_e4m3fn)
    w2_s2 = torch.empty((E,), dtype=torch.float32)

    from safetensors import safe_open

    for sh in needed_shards:
        with safe_open(os.path.join(model_dir, sh), framework="pt", device="cpu") as f:
            for k in f.keys():
                if not k.startswith(prefix):
                    continue
                parts = k[len(prefix) :].split(".")
                e = int(parts[0])
                proj, field = parts[1], parts[2]
                t = f.get_tensor(k)
                if proj == "gate_proj":
                    if field == "weight":
                        w13[e, :I].copy_(t)
                    elif field == "weight_scale":
                        w13_s[e, :I].copy_(t)
                    elif field == "weight_scale_2":
                        w13_s2[e, 0] = t.float().item()
                elif proj == "up_proj":
                    if field == "weight":
                        w13[e, I:].copy_(t)
                    elif field == "weight_scale":
                        w13_s[e, I:].copy_(t)
                    elif field == "weight_scale_2":
                        w13_s2[e, 1] = t.float().item()
                elif proj == "down_proj":
                    if field == "weight":
                        w2[e].copy_(t)
                    elif field == "weight_scale":
                        w2_s[e].copy_(t)
                    elif field == "weight_scale_2":
                        w2_s2[e] = t.float().item()

    return (
        w13.to(device),
        w13_s.to(device),
        w13_s2.to(device),
        w2.to(device),
        w2_s.to(device),
        w2_s2.to(device),
    )


def dequant_nvfp4_expert_f32(w_u8: torch.Tensor, ws_fp8: torch.Tensor, ws2: float) -> torch.Tensor:
    lut = E2M1_LUT.to(w_u8.device)
    lo = lut[(w_u8 & 0xF).long()]
    hi = lut[((w_u8 >> 4) & 0xF).long()]
    w = torch.stack([lo, hi], dim=-1).reshape(w_u8.shape[0], w_u8.shape[1] * 2)
    sf = ws_fp8.float().repeat_interleave(16, dim=1)
    return w * sf * ws2


def moe_ref_fp32(x, w13, w13_s, w13_s2, w2, w2_s, w2_s2, topk_w, topk_i):
    M, H = x.shape
    I = w2.shape[2] * 2
    x_f = x.float()
    out = torch.zeros((M, H), dtype=torch.float32, device=x.device)
    active = topk_i.unique().tolist()
    for e in active:
        wg = dequant_nvfp4_expert_f32(w13[e, :I], w13_s[e, :I], w13_s2[e, 0].item())
        wu = dequant_nvfp4_expert_f32(w13[e, I:], w13_s[e, I:], w13_s2[e, 1].item())
        wd = dequant_nvfp4_expert_f32(w2[e], w2_s[e], w2_s2[e].item())
        mask = topk_i == e
        tok_idx, slot_idx = mask.nonzero(as_tuple=True)
        xe = x_f[tok_idx]
        mid = F.silu(xe @ wg.t()) * (xe @ wu.t())
        ye = (mid @ wd.t()) * topk_w[tok_idx, slot_idx].unsqueeze(-1)
        out.index_add_(0, tok_idx, ye)
    return out


def metrics(ref: torch.Tensor, cand: torch.Tensor):
    r, c = ref.float().flatten(), cand.float().flatten()
    cos = F.cosine_similarity(r, c, dim=0).item()
    rel = (c - r).norm().item() / (r.norm().item() + 1e-12)
    max_abs = (c - r).abs().max().item()
    has_nan = bool(torch.isnan(c).any() or torch.isinf(c).any())
    return cos, rel, max_abs, has_nan


def bench_us(fn, warmup=10, iters=40):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(iters):
        s.record()
        fn()
        e.record()
        e.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)
    times.sort()
    return times[len(times) // 2], times[0], times[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="./models/Qwen4-35B-A3B-NVFP4")
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--skip-marlin", action="store_true")
    args = ap.parse_args()

    from sglang.srt.layers.sm89_qwen4_ext import load_sm89_ext

    ext = load_sm89_ext("nvfp4_moe")
    assert ext is not None, "Failed to load nvfp4_moe extension"
    print(f"[LOADED] nvfp4_moe ext: {ext.__file__}")

    t0 = time.perf_counter()
    w13, w13_s, w13_s2, w2, w2_s, w2_s2 = load_real_layer_nvfp4(args.model_dir, args.layer)
    print(f"[WEIGHTS] Loaded Layer {args.layer} real NVFP4 experts in {time.perf_counter()-t0:.2f}s "
          f"({(w13.nbytes+w13_s.nbytes+w2.nbytes+w2_s.nbytes)/1e6:.1f} MB)")

    torch.manual_seed(42)
    H, I, E, topk = 2048, 512, 256, 8

    # Optional Marlin reference arm
    marlin_fn = None
    if not args.skip_marlin:
        try:
            from types import SimpleNamespace
            from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import fused_marlin_moe
            from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin

            m_layer = torch.nn.Module()
            m_layer.register_parameter("w13_weight", torch.nn.Parameter(w13.clone(), requires_grad=False))
            m_layer.register_parameter("w2_weight", torch.nn.Parameter(w2.clone(), requires_grad=False))
            m_layer.register_parameter("w13_weight_scale", torch.nn.Parameter(w13_s.clone(), requires_grad=False))
            m_layer.register_parameter("w2_weight_scale", torch.nn.Parameter(w2_s.clone(), requires_grad=False))
            m_layer.register_parameter("w13_weight_scale_2", torch.nn.Parameter(w13_s2[:, 0].contiguous().clone(), requires_grad=False))
            m_layer.register_parameter("w2_weight_scale_2", torch.nn.Parameter(w2_s2.clone(), requires_grad=False))
            m_layer.intermediate_size_per_partition = I
            m_layer.params_dtype = torch.bfloat16
            m_layer.quant_config = SimpleNamespace(group_size=16)
            m_layer.moe_runner_config = SimpleNamespace(is_gated=True)
            prepare_moe_nvfp4_layer_for_marlin(m_layer, group_size=16)

            def _run_marlin(x, logits, tw, ti):
                return fused_marlin_moe(
                    hidden_states=x,
                    w1=m_layer.w13_weight,
                    w2=m_layer.w2_weight,
                    w1_scale=m_layer.w13_weight_scale,
                    w2_scale=m_layer.w2_weight_scale,
                    gating_output=logits,
                    topk_weights=tw,
                    topk_ids=ti,
                    w1_global_scale=m_layer.w13_weight_scale_2,
                    w2_global_scale=m_layer.w2_weight_scale_2,
                    workspace=m_layer.workspace,
                    num_bits=4,
                    is_k_full=True,
                    inplace=False,
                    activation="silu",
                    is_gated=True,
                )

            marlin_fn = _run_marlin
            print("[MARLIN] Repacked real layer weights for Marlin W4A16 baseline arm.")
        except Exception as e:
            print(f"[MARLIN] Skipped baseline ({e})")

    # Repack once into unified zero-extra-VRAM SM89 MMA-strip layout
    t_rep = time.perf_counter()
    w13_m, w13_sm = ext.repack_nvfp4_weights(w13, w13_s)
    w2_m, w2_sm = ext.repack_nvfp4_weights(w2, w2_s)
    torch.cuda.synchronize()
    print(f"[REPACK] Unified MMA-strip layout in {(time.perf_counter()-t_rep)*1000:.2f} ms (0 extra bytes)")
    assert w13_m.shape == w13.shape and w13_sm.shape == w13_s.shape
    assert w2_m.shape == w2.shape and w2_sm.shape == w2_s.shape

    # 1. Parity Check
    print("\n=== 1. 3-REFERENCE PARITY CHECK (vs Exact FP32 Reference) ===")
    for M in [1, 8, 32, 80, 128, 512]:
        x = (torch.randn(M, H, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
        logits = torch.randn(M, E, device="cuda", dtype=torch.float32)
        tw, ti = torch.topk(logits, topk, dim=-1)
        tw = F.softmax(tw, dim=-1).contiguous()
        ti = ti.to(torch.int32).contiguous()

        ref = moe_ref_fp32(x, w13, w13_s, w13_s2, w2, w2_s, w2_s2, tw, ti)

        if M <= 128:
            y_dec = ext.nvfp4_moe_decode(x, w13_m, w13_sm, w13_s2, w2_m, w2_sm, w2_s2, tw, ti)
            cos, rel, mx, nan = metrics(ref, y_dec)
            print(f"  M={M:4d} [SM89 Decode W4A16 ] cos={cos:.6f} rel_l2={rel:.5f} max_abs={mx:.5f} nan={nan}")
            assert not nan and cos > 0.999, f"Decode parity failed at M={M}!"

        for bm in [16, 32, 64]:
            y_p = ext.nvfp4_moe_w4a8_fp8(x, w13_m, w13_sm, w13_s2, w2_m, w2_sm, w2_s2, tw, ti, bm)
            cos, rel, mx, nan = metrics(ref, y_p)
            print(f"  M={M:4d} [SM89 W4A8 BM={bm:2d}   ] cos={cos:.6f} rel_l2={rel:.5f} max_abs={mx:.5f} nan={nan}")
            assert not nan and cos > 0.994, f"W4A8 BM={bm} parity failed at M={M}!"

        if marlin_fn is not None:
            y_mar = marlin_fn(x, logits, tw, ti)
            cos, rel, mx, nan = metrics(ref, y_mar)
            print(f"  M={M:4d} [Stock Marlin W4A16] cos={cos:.6f} rel_l2={rel:.5f} max_abs={mx:.5f} nan={nan}")

    # 2. CUDA Graph Changed-Input Replay Check (Decode M=8, M=64 & W4A8 M=80, M=192)
    print("\n=== 2. CUDA GRAPH CHANGED-INPUT REPLAY CHECK ===")
    for M in [8, 64, 80, 192]:
        x_buf = torch.randn(M, H, device="cuda", dtype=torch.bfloat16) * 0.5
        tw_buf = F.softmax(torch.randn(M, topk, device="cuda", dtype=torch.float32), dim=-1)
        ti_buf = torch.randint(0, E, (M, topk), device="cuda", dtype=torch.int32)
        # Warmup
        _ = ext.nvfp4_moe_forward(x_buf, w13_m, w13_sm, w13_s2, w2_m, w2_sm, w2_s2, tw_buf, ti_buf, 32)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out_buf = ext.nvfp4_moe_forward(x_buf, w13_m, w13_sm, w13_s2, w2_m, w2_sm, w2_s2, tw_buf, ti_buf, 32)
        # Mutate inputs completely!
        x_buf.copy_(torch.randn(M, H, device="cuda", dtype=torch.bfloat16) * 0.7)
        tw_buf.copy_(F.softmax(torch.randn(M, topk, device="cuda", dtype=torch.float32), dim=-1))
        ti_buf.copy_(torch.topk(torch.randn(M, E, device="cuda"), topk, dim=-1).indices.to(torch.int32))
        g.replay()
        torch.cuda.synchronize()
        eager = ext.nvfp4_moe_forward(x_buf, w13_m, w13_sm, w13_s2, w2_m, w2_sm, w2_s2, tw_buf, ti_buf, 32)
        max_diff = (out_buf - eager).abs().max().item()
        mode = "Decode" if M <= 32 else "W4A8-RED"
        print(f"  M={M:3d} ({mode:8s}) CUDA Graph changed-input replay max_diff={max_diff:.6f}")
        assert max_diff < (1e-5 if M <= 32 else 0.05), f"CUDA Graph replay mismatch: {max_diff}"

    # 3. Performance Sweep (Bandwidth & TFLOPS vs Stock Marlin!)
    print("\n=== 3. PERFORMANCE SWEEP (Single Layer: Decode GB/s & Prefill TFLOPS) ===")
    print(f"{'M':>5s} | {'ActE':>4s} | {'Decode(us)':>10s} {'BW(GB/s)':>8s} | {'W4A8(us)':>9s} {'TFLOPS':>6s} | {'Fwd(us)':>8s} | {'Marlin(us)':>10s} {'Spd':>6s}")
    print("-" * 92)
    for M in [1, 8, 16, 32, 48, 64, 80, 96, 128, 192, 256, 512, 1024, 2048, 4096, 8192]:
        x = (torch.randn(M, H, device="cuda", dtype=torch.bfloat16) * 0.5).contiguous()
        logits = torch.randn(M, E, device="cuda", dtype=torch.float32)
        tw, ti = torch.topk(logits, topk, dim=-1)
        tw = F.softmax(tw, dim=-1).contiguous()
        ti = ti.to(torch.int32).contiguous()
        act_e = int(ti.unique().numel())
        flops = M * topk * 3 * (2 * H * I)
        w_bytes = act_e * 3 * H * I * (0.5 + 1.0 / 16.0)

        dec_us = float("nan")
        dec_bw = float("nan")
        if M <= 128:
            dec_us, _, _ = bench_us(lambda: ext.nvfp4_moe_decode(x, w13_m, w13_sm, w13_s2, w2_m, w2_sm, w2_s2, tw, ti))
            dec_bw = (w_bytes / (dec_us * 1e-6)) / 1e9

        p_us, _, _ = bench_us(lambda: ext.nvfp4_moe_w4a8_fp8(x, w13_m, w13_sm, w13_s2, w2_m, w2_sm, w2_s2, tw, ti, 0))
        p_tf = (flops / (p_us * 1e-6)) / 1e12
        fwd_us, _, _ = bench_us(lambda: ext.nvfp4_moe_forward(x, w13_m, w13_sm, w13_s2, w2_m, w2_sm, w2_s2, tw, ti, 32))

        mar_us = float("nan")
        spd = float("nan")
        if marlin_fn is not None:
            mar_us, _, _ = bench_us(lambda: marlin_fn(x, logits, tw, ti))
            spd = mar_us / fwd_us

        print(f"{M:5d} | {act_e:4d} | {dec_us:10.1f} {dec_bw:8.1f} | {p_us:9.1f} {p_tf:6.1f} | {fwd_us:8.1f} | {mar_us:10.1f} {spd:5.2f}x")


if __name__ == "__main__":
    main()
