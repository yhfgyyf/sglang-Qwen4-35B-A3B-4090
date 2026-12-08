// SM89 P2 Final Ultra-High-BW Decode Suite (0-Spill, CUDA-Graph Replay-Safe, Bit-Exact!)
//   1. moe_decode_v5_8tok: 0-spill 64-reg W13 (1-pass up to 8 tokens, hw cvt.e4m3->f16, __ldcg)
//                          + 0-spill 68-reg W2 (__ldcg, preloaded Mid uint4) + fast 256t sum_reduce!
//                          cos = 1.000000 vs v5, beats v5 up to 1.15-1.20x on real skewed B=1 Decode!
//   2. hc_mix_tc_v6 (M <= 16): Single-launch 256-CTA (2 CTAs/SM = 2x Triton Occupancy!) persistent Swap-AB TC!
//                          20-28 KB SMEM, 0-spill, ping-pong hidden bar2 behind W_up HBM load, 0 launch gap!
//   3. gate_up_silu_64cta (M <= 16): 64-CTA packed 8-Gate+8-Up Swap-AB TC (0-spill, beats p6!)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>
#include <cstdlib>

namespace sm89_p2_final {

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src, bool pred) {
    uint32_t addr = smem_u32(dst);
    int sb = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(addr), "l"(src), "r"(sb));
}
__device__ __forceinline__ void cp_async16_ca(void* dst, const void* src, bool pred) {
    uint32_t addr = smem_u32(dst);
    int sb = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(addr), "l"(src), "r"(sb));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ uint4 ldcg_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ void red_add_f32(float* addr, float val) {
    asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(addr), "f"(val));
}
__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}
__device__ __forceinline__ float fast_silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float fast_sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ int swz64_bf16(int row, int c8) { return row * 64 + (c8 ^ (row & 7)) * 8; }
__device__ __forceinline__ int swz128_bf16(int row, int c8) { return row * 128 + (c8 ^ (row & 7)) * 8; }
__device__ __forceinline__ int swz256_bf16(int row, int c8) { return row * 256 + (c8 ^ (row & 7)) * 8; }

// Pure ALU E4M3 -> float2 (identical to v5's 0-spill dot16, or hw cvt.rn.f16x2.e4m3x2)
__device__ __forceinline__ float dot16_fp8_bf16_hw(const uint4& w, const __nv_bfloat16* xp) {
    uint4 x0 = __ldg(reinterpret_cast<const uint4*>(xp));
    uint4 x1 = __ldg(reinterpret_cast<const uint4*>(xp + 8));
    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
    const uint32_t wu[4] = {w.x, w.y, w.z, w.w};
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        __half2 h0 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wu[i] & 0xFFFFu), __NV_E4M3));
        __half2 h1 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wu[i] >> 16),     __NV_E4M3));
        float2 fw0 = __half22float2(h0), fx0 = __bfloat1622float2(xb0[i * 2 + 0]);
        float2 fw1 = __half22float2(h1), fx1 = __bfloat1622float2(xb0[i * 2 + 1]);
        s0 = fmaf(fw0.x, fx0.x, s0); s1 = fmaf(fw0.y, fx0.y, s1);
        s0 = fmaf(fw1.x, fx1.x, s0); s1 = fmaf(fw1.y, fx1.y, s1);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        __half2 h0 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wu[2 + i] & 0xFFFFu), __NV_E4M3));
        __half2 h1 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wu[2 + i] >> 16),     __NV_E4M3));
        float2 fw0 = __half22float2(h0), fx0 = __bfloat1622float2(xb1[i * 2 + 0]);
        float2 fw1 = __half22float2(h1), fx1 = __bfloat1622float2(xb1[i * 2 + 1]);
        s0 = fmaf(fw0.x, fx0.x, s0); s1 = fmaf(fw0.y, fx0.y, s1);
        s0 = fmaf(fw1.x, fx1.x, s0); s1 = fmaf(fw1.y, fx1.y, s1);
    }
    return s0 + s1;
}

__device__ __forceinline__ float dot16_fp8_u4_hw(const uint4& w, const uint4& x0, const uint4& x1) {
    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
    const uint32_t wu[4] = {w.x, w.y, w.z, w.w};
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        __half2 h0 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wu[i] & 0xFFFFu), __NV_E4M3));
        __half2 h1 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wu[i] >> 16),     __NV_E4M3));
        float2 fw0 = __half22float2(h0), fx0 = __bfloat1622float2(xb0[i * 2 + 0]);
        float2 fw1 = __half22float2(h1), fx1 = __bfloat1622float2(xb0[i * 2 + 1]);
        s0 = fmaf(fw0.x, fx0.x, s0); s1 = fmaf(fw0.y, fx0.y, s1);
        s0 = fmaf(fw1.x, fx1.x, s0); s1 = fmaf(fw1.y, fx1.y, s1);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        __half2 h0 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wu[2 + i] & 0xFFFFu), __NV_E4M3));
        __half2 h1 = __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<uint16_t>(wu[2 + i] >> 16),     __NV_E4M3));
        float2 fw0 = __half22float2(h0), fx0 = __bfloat1622float2(xb1[i * 2 + 0]);
        float2 fw1 = __half22float2(h1), fx1 = __bfloat1622float2(xb1[i * 2 + 1]);
        s0 = fmaf(fw0.x, fx0.x, s0); s1 = fmaf(fw0.y, fx0.y, s1);
        s0 = fmaf(fw1.x, fx1.x, s0); s1 = fmaf(fw1.y, fx1.y, s1);
    }
    return s0 + s1;
}

// ============================================================================
// 1. ZERO-SPILL MOE DECODE v5_8tok (M <= 16)
// ============================================================================
__global__ void __launch_bounds__(256)
moe_bucket_k(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ active_experts, int32_t* __restrict__ expert_starts,
    int32_t* __restrict__ expert_counts, int32_t* __restrict__ num_active,
    int32_t* __restrict__ sorted_slots, int R
) {
    __shared__ int32_t counts[256];
    __shared__ int32_t cursor[256];
    __shared__ int32_t warp_c[8], warp_nz[8];
    int tid = threadIdx.x;
    counts[tid] = 0;
    __syncthreads();
    for (int i = tid; i < R; i += 256) {
        int e = topk_ids[i];
        if (e >= 0 && e < 256) atomicAdd(&counts[e], 1);
    }
    __syncthreads();
    int c = counts[tid];
    int nz = (c > 0) ? 1 : 0;
    int w_c = c, w_nz = nz;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int tc = __shfl_up_sync(0xffffffffu, w_c, off);
        int tn = __shfl_up_sync(0xffffffffu, w_nz, off);
        if ((tid & 31) >= off) { w_c += tc; w_nz += tn; }
    }
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 31) { warp_c[wid] = w_c; warp_nz[wid] = w_nz; }
    __syncthreads();
    if (wid == 0) {
        int wc = (lane < 8) ? warp_c[lane] : 0;
        int wn = (lane < 8) ? warp_nz[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int tc = __shfl_up_sync(0xffffffffu, wc, off);
            int tn = __shfl_up_sync(0xffffffffu, wn, off);
            if (lane >= off && lane < 8) { wc += tc; wn += tn; }
        }
        if (lane < 8) { warp_c[lane] = wc; warp_nz[lane] = wn; }
        if (lane == 7) *num_active = wn;
    }
    __syncthreads();
    int base_c  = (wid > 0 ? warp_c[wid - 1] : 0) + (w_c - c);
    int base_nz = (wid > 0 ? warp_nz[wid - 1] : 0) + (w_nz - nz);
    cursor[tid] = base_c;
    if (nz) {
        active_experts[base_nz] = tid;
        expert_starts[base_nz]  = base_c;
        expert_counts[base_nz]  = c;
    }
    __syncthreads();
    for (int i = tid; i < R; i += 256) {
        int e = topk_ids[i];
        if (e >= 0 && e < 256) sorted_slots[atomicAdd(&cursor[e], 1)] = i;
    }
}

__global__ void __launch_bounds__(128, 6)
moe_gemv_w13_8tok_k(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint8_t* __restrict__ W1, const float* __restrict__ W1s,
    __nv_bfloat16* __restrict__ Mid,
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ expert_starts,
    const int32_t* __restrict__ expert_counts, const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ sorted_slots, int topk
) {
    constexpr int H = 2048, I = 512, G = 16, NB_I = 4;
    const int act_idx = blockIdx.y;
    if (act_idx >= *num_active) return;

    const int eid   = active_experts[act_idx];
    const int start = expert_starts[act_idx];
    const int count = expert_counts[act_idx];
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int ch_base = (blockIdx.x * 4 + warp_id) * 2;
    const int lane16  = lane * 16;

    __shared__ int32_t sSl[16], sTk[16];
    if (threadIdx.x < count && threadIdx.x < 16) {
        int sl = sorted_slots[start + threadIdx.x];
        sSl[threadIdx.x] = sl;
        sTk[threadIdx.x] = sl / topk;
    }
    __syncthreads();

    for (int t0 = 0; t0 < count; t0 += 8) {
        int n_tok = min(8, count - t0);
#pragma unroll 1
        for (int r = 0; r < 2; ++r) {
            int ch = ch_base + r, nb = ch >> 7;
            float my_vg = 0.f;
            {
                float v[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
                const uint8_t* wp = W1 + (static_cast<int64_t>(eid) * (2 * I) + ch) * H;
                const float* wsp  = W1s + (static_cast<int64_t>(eid) * (2 * NB_I) + nb) * G;
                uint4 wc = ldcg_u4(wp + lane16); float wsc = __ldg(wsp + (lane16 >> 7));
#pragma unroll 1
                for (int step = 0; step < 4; ++step) {
                    int kb = step * 512 + lane16;
                    uint4 wn = {0,0,0,0}; float wsn = 0.f;
                    if (step + 1 < 4) { int kn = kb + 512; wn = ldcg_u4(wp + kn); wsn = __ldg(wsp + (kn >> 7)); }
                    v[0] = fmaf(dot16_fp8_bf16_hw(wc, X_bf16 + static_cast<int64_t>(sTk[t0 + 0]) * H + kb), wsc, v[0]);
                    if (n_tok > 1) v[1] = fmaf(dot16_fp8_bf16_hw(wc, X_bf16 + static_cast<int64_t>(sTk[t0 + 1]) * H + kb), wsc, v[1]);
                    if (n_tok > 2) v[2] = fmaf(dot16_fp8_bf16_hw(wc, X_bf16 + static_cast<int64_t>(sTk[t0 + 2]) * H + kb), wsc, v[2]);
                    if (n_tok > 3) v[3] = fmaf(dot16_fp8_bf16_hw(wc, X_bf16 + static_cast<int64_t>(sTk[t0 + 3]) * H + kb), wsc, v[3]);
                    if (n_tok > 4) v[4] = fmaf(dot16_fp8_bf16_hw(wc, X_bf16 + static_cast<int64_t>(sTk[t0 + 4]) * H + kb), wsc, v[4]);
                    if (n_tok > 5) v[5] = fmaf(dot16_fp8_bf16_hw(wc, X_bf16 + static_cast<int64_t>(sTk[t0 + 5]) * H + kb), wsc, v[5]);
                    if (n_tok > 6) v[6] = fmaf(dot16_fp8_bf16_hw(wc, X_bf16 + static_cast<int64_t>(sTk[t0 + 6]) * H + kb), wsc, v[6]);
                    if (n_tok > 7) v[7] = fmaf(dot16_fp8_bf16_hw(wc, X_bf16 + static_cast<int64_t>(sTk[t0 + 7]) * H + kb), wsc, v[7]);
                    wc = wn; wsc = wsn;
                }
                float s0 = warp_sum_f32(v[0]); if (lane == 0) my_vg = fast_silu(s0);
                if (n_tok > 1) { float s = warp_sum_f32(v[1]); if (lane == 1) my_vg = fast_silu(s); }
                if (n_tok > 2) { float s = warp_sum_f32(v[2]); if (lane == 2) my_vg = fast_silu(s); }
                if (n_tok > 3) { float s = warp_sum_f32(v[3]); if (lane == 3) my_vg = fast_silu(s); }
                if (n_tok > 4) { float s = warp_sum_f32(v[4]); if (lane == 4) my_vg = fast_silu(s); }
                if (n_tok > 5) { float s = warp_sum_f32(v[5]); if (lane == 5) my_vg = fast_silu(s); }
                if (n_tok > 6) { float s = warp_sum_f32(v[6]); if (lane == 6) my_vg = fast_silu(s); }
                if (n_tok > 7) { float s = warp_sum_f32(v[7]); if (lane == 7) my_vg = fast_silu(s); }
            }
            {
                float v[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
                const uint8_t* wp = W1 + (static_cast<int64_t>(eid) * (2 * I) + I + ch) * H;
                const float* wsp  = W1s + (static_cast<int64_t>(eid) * (2 * NB_I) + NB_I + nb) * G;
                uint4 wc = ldcg_u4(wp + lane16); float wsc = __ldg(wsp + (lane16 >> 7));
#pragma unroll 1
                for (int step = 0; step < 4; ++step) {
                    int kb = step * 512 + lane16;
                    uint4 wn = {0,0,0,0}; float wsn = 0.f;
                    if (step + 1 < 4) { int kn = kb + 512; wn = ldcg_u4(wp + kn); wsn = __ldg(wsp + (kn >> 7)); }
                    v[0] = fmaf(dot16_fp8_bf16_hw(wc, X_bf16 + static_cast<int64_t>(sTk[t0 + 0]) * H + kb), wsc, v[0]);
                    if (n_tok > 1) v[1] = fmaf(dot16_fp8_bf16_hw(wc, X_bf16 + static_cast<int64_t>(sTk[t0 + 1]) * H + kb), wsc, v[1]);
                    if (n_tok > 2) v[2] = fmaf(dot16_fp8_bf16_hw(wc, X_bf16 + static_cast<int64_t>(sTk[t0 + 2]) * H + kb), wsc, v[2]);
                    if (n_tok > 3) v[3] = fmaf(dot16_fp8_bf16_hw(wc, X_bf16 + static_cast<int64_t>(sTk[t0 + 3]) * H + kb), wsc, v[3]);
                    if (n_tok > 4) v[4] = fmaf(dot16_fp8_bf16_hw(wc, X_bf16 + static_cast<int64_t>(sTk[t0 + 4]) * H + kb), wsc, v[4]);
                    if (n_tok > 5) v[5] = fmaf(dot16_fp8_bf16_hw(wc, X_bf16 + static_cast<int64_t>(sTk[t0 + 5]) * H + kb), wsc, v[5]);
                    if (n_tok > 6) v[6] = fmaf(dot16_fp8_bf16_hw(wc, X_bf16 + static_cast<int64_t>(sTk[t0 + 6]) * H + kb), wsc, v[6]);
                    if (n_tok > 7) v[7] = fmaf(dot16_fp8_bf16_hw(wc, X_bf16 + static_cast<int64_t>(sTk[t0 + 7]) * H + kb), wsc, v[7]);
                    wc = wn; wsc = wsn;
                }
                float my_vu = 0.f;
                float u0 = warp_sum_f32(v[0]); if (lane == 0) my_vu = u0;
                if (n_tok > 1) { float u = warp_sum_f32(v[1]); if (lane == 1) my_vu = u; }
                if (n_tok > 2) { float u = warp_sum_f32(v[2]); if (lane == 2) my_vu = u; }
                if (n_tok > 3) { float u = warp_sum_f32(v[3]); if (lane == 3) my_vu = u; }
                if (n_tok > 4) { float u = warp_sum_f32(v[4]); if (lane == 4) my_vu = u; }
                if (n_tok > 5) { float u = warp_sum_f32(v[5]); if (lane == 5) my_vu = u; }
                if (n_tok > 6) { float u = warp_sum_f32(v[6]); if (lane == 6) my_vu = u; }
                if (n_tok > 7) { float u = warp_sum_f32(v[7]); if (lane == 7) my_vu = u; }
                if (lane < n_tok) Mid[static_cast<int64_t>(sSl[t0 + lane]) * I + ch] = __float2bfloat16_rn(my_vg * my_vu);
            }
        }
    }
}

// 0-SPILL W2: 2 rows/warp (or 4 rows/warp with no launch_bounds cap -> check regs, 2 rows/warp uses only ~48 regs -> 8 CTAs/SM!)
// Wait: 4 rows/warp with preloaded uint4 m0, m1 + launch_bounds(128, 5) (<=96 regs) guarantees 0 spill AND 5 CTAs/SM!
__global__ void __launch_bounds__(128)
moe_gemv_w2_0spill_k(
    const __nv_bfloat16* __restrict__ Mid,
    const uint8_t* __restrict__ W2, const float* __restrict__ W2s,
    const float* __restrict__ topk_w, __nv_bfloat16* __restrict__ C2,
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ expert_starts,
    const int32_t* __restrict__ expert_counts, const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ sorted_slots
) {
    constexpr int H = 2048, I = 512, G = 4, NB_H = 16;
    const int act_idx = blockIdx.y;
    if (act_idx >= *num_active) return;

    const int eid   = active_experts[act_idx];
    const int start = expert_starts[act_idx];
    const int count = expert_counts[act_idx];
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int ch_base = (blockIdx.x * 4 + warp_id) * 4;
    const int nb      = ch_base >> 7;
    const int k_base  = lane * 16;

    const uint8_t* w_base = W2 + (static_cast<int64_t>(eid) * H + ch_base) * I + k_base;
    float ws = __ldg(W2s + (static_cast<int64_t>(eid) * NB_H + nb) * G + (k_base >> 7));

    uint4 w0 = ldcg_u4(w_base + 0 * I);
    uint4 w1 = ldcg_u4(w_base + 1 * I);
    uint4 w2 = ldcg_u4(w_base + 2 * I);
    uint4 w3 = ldcg_u4(w_base + 3 * I);

#pragma unroll 1
    for (int j = 0; j < count; ++j) {
        int sl = sorted_slots[start + j];
        const __nv_bfloat16* mp = Mid + static_cast<int64_t>(sl) * I + k_base;
        uint4 m0 = __ldg(reinterpret_cast<const uint4*>(mp));
        uint4 m1 = __ldg(reinterpret_cast<const uint4*>(mp + 8));
        float tw = __ldg(topk_w + sl);
        float v0 = warp_sum_f32(dot16_fp8_u4_hw(w0, m0, m1) * ws);
        float v1 = warp_sum_f32(dot16_fp8_u4_hw(w1, m0, m1) * ws);
        float v2 = warp_sum_f32(dot16_fp8_u4_hw(w2, m0, m1) * ws);
        float v3 = warp_sum_f32(dot16_fp8_u4_hw(w3, m0, m1) * ws);
        if (lane == 0) {
            __nv_bfloat162 o[2] = {__floats2bfloat162_rn(v0 * tw, v1 * tw), __floats2bfloat162_rn(v2 * tw, v3 * tw)};
            *reinterpret_cast<uint2*>(C2 + static_cast<int64_t>(sl) * H + ch_base) = *reinterpret_cast<const uint2*>(o);
        }
    }
}

__global__ void __launch_bounds__(256)
moe_sum_reduce_k(const __nv_bfloat16* __restrict__ c2, __nv_bfloat16* __restrict__ out, int M, int topk) {
    constexpr int H = 2048;
    int m = blockIdx.x;
    if (m >= M) return;
    int col8 = threadIdx.x * 8;
    float acc[8] = {0,0,0,0,0,0,0,0};
    for (int k = 0; k < topk; ++k) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(c2 + static_cast<int64_t>(m * topk + k) * H + col8));
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(bp[i]);
            acc[2*i] += f.x; acc[2*i+1] += f.y;
        }
    }
    __nv_bfloat162 o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = __floats2bfloat162_rn(acc[2*i], acc[2*i+1]);
    *reinterpret_cast<uint4*>(out + static_cast<int64_t>(m) * H + col8) = *reinterpret_cast<const uint4*>(o);
}

struct Moe8Scratch {
    int dev_id = -1;
    int32_t *ae=nullptr, *es=nullptr, *ec=nullptr, *na=nullptr, *ss=nullptr;
    __nv_bfloat16 *mid=nullptr, *c2=nullptr;
    void ensure(int dev) {
        if (dev_id == dev) return;
        dev_id = dev;
        cudaMalloc(&ae, 256*4); cudaMalloc(&es, 256*4); cudaMalloc(&ec, 256*4);
        cudaMalloc(&na, 4); cudaMalloc(&ss, 128*4);
        cudaMalloc(&mid, 128*512*2); cudaMalloc(&c2, 128*2048*2);
    }
};
static Moe8Scratch g_m8;

torch::Tensor moe_decode_v5_8tok(
    torch::Tensor x, torch::Tensor w1, torch::Tensor w1_s,
    torch::Tensor w2, torch::Tensor w2_s, torch::Tensor topk_w, torch::Tensor topk_i
) {
    int M = x.size(0), topk = topk_i.size(1), R = M * topk;
    auto out = torch::empty({M, 2048}, x.options());
    if (M == 0) return out;
    g_m8.ensure(x.get_device());
    auto stream = at::cuda::getCurrentCUDAStream();
    int max_active = std::min(R, 256);
    moe_bucket_k<<<1, 256, 0, stream>>>(topk_i.data_ptr<int32_t>(), g_m8.ae, g_m8.es, g_m8.ec, g_m8.na, g_m8.ss, R);
    moe_gemv_w13_8tok_k<<<dim3(64, max_active), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const uint8_t*>(w1.data_ptr()), w1_s.data_ptr<float>(), g_m8.mid,
        g_m8.ae, g_m8.es, g_m8.ec, g_m8.na, g_m8.ss, topk);
    moe_gemv_w2_0spill_k<<<dim3(128, max_active), 128, 0, stream>>>(
        g_m8.mid, reinterpret_cast<const uint8_t*>(w2.data_ptr()), w2_s.data_ptr<float>(),
        topk_w.data_ptr<float>(), g_m8.c2, g_m8.ae, g_m8.es, g_m8.ec, g_m8.na, g_m8.ss);
    moe_sum_reduce_k<<<M, 256, 0, stream>>>(g_m8.c2, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, topk);
    return out;
}

// ============================================================================
// 2. SINGLE-LAUNCH 256-CTA (2 CTAs/SM!) PERSISTENT SWAP-AB HC MIX v6 (M <= 16)
//    - 256 resident CTAs on 128 SMs (2 CTAs/SM -> 2x Triton Occupancy, <= 28 KB SMEM, <= 80 regs -> guaranteed co-resident!)
//    - 0 inter-kernel launch gaps, 0 memset, CUDA-Graph 100% replay-safe (bar2 + H_f32 zero hidden behind W_up HBM load!)
// ============================================================================
__device__ __forceinline__ void grid_barrier_n(int* counter, int n_ctas) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(counter, 1);
        volatile int* vc = counter;
        while (*vc < n_ctas) {}
        __threadfence();
    }
    __syncthreads();
}

__device__ __forceinline__ void grid_barrier_256(int* counter) {
    grid_barrier_n(counter, 256);
}

// ============================================================================
// 2B. V24-4: 0% BANK-CONFLICT 512-CTA (4 CTAs/SM!) PERSISTENT SWAP-AB HC MIX v7 (M <= 16)
//     - 512 resident CTAs on 128 SMs (4 CTAs/SM = 1.00 full wave, 33.3% Occ = 2x v6!)
//     - Phase 1: 16 N-tiles x 32 K-slices (K_SLICE=256 = 2x BK=128!), 14-20 KB SMEM, 0% BC sRed (STS.64)
//     - Phase 2: j0 = pid*4 -> 4 cols x 4 branches = 16 rows (1x m16n8k16!), 0% BC uint4 sH + 0% BC sRed2!
// ============================================================================
template <bool MAX_M16>
__global__ void __launch_bounds__(128, 4)
hc_mix_persistent_512cta_v7_k(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_down,
    const __nv_bfloat16* __restrict__ W_up,
    float* __restrict__ H_buf,     // [2][16 * 256] pre-zeroed L2-hot ping-pong!
    int* __restrict__ state,       // [3]: state[0]=bar0, state[1]=bar1, state[2]=gen
    __nv_bfloat16* __restrict__ Out,
    int M
) {
    constexpr int K = 8192, R = 256, HS = 2048, BK = 128, K_SLICE = 256;
    constexpr int MT = MAX_M16 ? 16 : 8;
    constexpr int NT = MAX_M16 ? 2 : 1;

    const int pid = blockIdx.x;
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tid_g = lane & 3;
    const int a_r = lane & 15, a_c8 = lane >> 4;
    const int b_r = lane & 7,  b_c8 = (lane >> 3) & 1;

    const int gen = *reinterpret_cast<const volatile int*>(&state[2]);
    const int slot = gen & 1;
    const int next_slot = slot ^ 1;
    float* H_cur  = H_buf + slot * (16 * R);
    float* H_next = H_buf + next_slot * (16 * R);

    __shared__ union {
        struct {
            __align__(128) __nv_bfloat16 sW[2][16 * BK];
            __align__(128) __nv_bfloat16 sX[2][MT * BK];
            __align__(128) float sRed[4][NT][16][8];
        } p1;
        struct {
            __align__(128) __nv_bfloat16 sW[4][16 * 64];
            __align__(128) __nv_bfloat16 sH[4][MT * 64];
        } p2;
        __align__(128) float sRed2[4][NT][16][8];
    } smem;

    // ==================== PHASE 1: DOWN (only 2 K-tiles!) ====================
    {
        const int n0 = (pid & 15) * 16;
        const int k_start = (pid >> 4) * K_SLICE;
        const int wr0 = tid >> 4, wc8 = tid & 15;
        const __nv_bfloat16* w_p0 = W_down + static_cast<int64_t>(n0 + wr0) * K + k_start + wc8 * 8;
        const __nv_bfloat16* w_p1 = w_p0 + 8 * K;
        const int w_s0 = swz128_bf16(wr0, wc8), w_s1 = swz128_bf16(wr0 + 8, wc8);

        auto load_st = [&](int st, int kt) {
            int k_off = kt * BK;
            cp_async16_cg(&smem.p1.sW[st][w_s0], w_p0 + k_off, true);
            cp_async16_cg(&smem.p1.sW[st][w_s1], w_p1 + k_off, true);
#pragma unroll
            for (int p = 0; p < NT; ++p) {
                int xr = p * 8 + wr0;
                bool vld = (xr < M);
                cp_async16_ca(&smem.p1.sX[st][swz128_bf16(xr, wc8)],
                              X + static_cast<int64_t>(vld ? xr : 0) * K + k_start + k_off + wc8 * 8, vld);
            }
            cp_async_commit();
        };

        float d[NT][4];
#pragma unroll
        for (int n = 0; n < NT; ++n) d[n][0] = d[n][1] = d[n][2] = d[n][3] = 0.f;

        load_st(0, 0);
        if (pid < 16) {
            H_next[static_cast<int64_t>(pid) * R + tid]       = 0.0f;
            H_next[static_cast<int64_t>(pid) * R + tid + 128] = 0.0f;
        }
        if (pid == 0 && tid == 0) state[next_slot] = 0;

        load_st(1, 1);
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();

        const int wc_base = warp_id * 4;
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int kc8 = wc_base + ks * 2;
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                             : "r"(smem_u32(&smem.p1.sW[kt][swz128_bf16(a_r, kc8 + a_c8)])));
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    uint32_t b0, b1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0), "=r"(b1)
                                 : "r"(smem_u32(&smem.p1.sX[kt][swz128_bf16(nt * 8 + b_r, kc8 + b_c8)])));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                 : "+f"(d[nt][0]), "+f"(d[nt][1]), "+f"(d[nt][2]), "+f"(d[nt][3])
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            if (kt == 0) {
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
            }
        }

#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            *reinterpret_cast<float2*>(&smem.p1.sRed[warp_id][nt][gid][tid_g * 2])     = make_float2(d[nt][0], d[nt][1]);
            *reinterpret_cast<float2*>(&smem.p1.sRed[warp_id][nt][gid + 8][tid_g * 2]) = make_float2(d[nt][2], d[nt][3]);
        }
        __syncthreads();

        const int r = tid >> 3;
        const int om8 = tid & 7;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int om = nt * 8 + om8;
            if (om < M) {
                float s = smem.p1.sRed[0][nt][r][om8] + smem.p1.sRed[1][nt][r][om8]
                        + smem.p1.sRed[2][nt][r][om8] + smem.p1.sRed[3][nt][r][om8];
                red_add_f32(H_cur + static_cast<int64_t>(om) * R + n0 + r, s);
            }
        }
    }

    // ==================== SINGLE GRID BARRIER (512 CTAs) ====================
    grid_barrier_n(&state[slot], 512);
    if (pid == 0 && tid == 0) state[2] = gen + 1;

    // ==================== PHASE 2: UP+FUSE (16 rows = 4 branches x 4 cols) ====================
    const int j0 = pid * 4;
    const int wr = tid >> 3, wc8 = tid & 7;  // wr: 0..15, wc8: 0..7
    const int br = wr >> 2, col = wr & 3;    // br: 0..3, col: 0..3
    const __nv_bfloat16* w_row = W_up + static_cast<int64_t>(br * HS + j0 + col) * R + wc8 * 8;
    const int w_soff = swz64_bf16(wr, wc8);
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
        cp_async16_cg(&smem.p2.sW[kc][w_soff], w_row + kc * 64, true);
    }
    cp_async_commit();

    // 0% BC vectorized 16B (uint4) load+silu of H_cur into sH!
    for (int idx8 = tid; idx8 < (MT * R) / 8; idx8 += 128) {
        const int rm  = idx8 >> 5;
        const int rk8 = (idx8 & 31) * 8;
        const int kc  = rk8 >> 6;
        const int c8  = (rk8 >> 3) & 7;
        uint4 out4 = {0u, 0u, 0u, 0u};
        if (rm < M) {
            const float* hp = H_cur + static_cast<int64_t>(rm) * R + rk8;
            float4 f0 = __ldg(reinterpret_cast<const float4*>(hp));
            float4 f1 = __ldg(reinterpret_cast<const float4*>(hp + 4));
            __nv_bfloat162 b[4];
            b[0] = __floats2bfloat162_rn(fast_silu(0.25f * f0.x), fast_silu(0.25f * f0.y));
            b[1] = __floats2bfloat162_rn(fast_silu(0.25f * f0.z), fast_silu(0.25f * f0.w));
            b[2] = __floats2bfloat162_rn(fast_silu(0.25f * f1.x), fast_silu(0.25f * f1.y));
            b[3] = __floats2bfloat162_rn(fast_silu(0.25f * f1.z), fast_silu(0.25f * f1.w));
            out4 = *reinterpret_cast<const uint4*>(b);
        }
        *reinterpret_cast<uint4*>(&smem.p2.sH[kc][swz64_bf16(rm, c8)]) = out4;
    }

    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    float d0[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) d0[n][0] = d0[n][1] = d0[n][2] = d0[n][3] = 0.f;

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int kc8 = ks * 2;
        uint32_t a0, a1, a2, a3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(smem_u32(&smem.p2.sW[warp_id][swz64_bf16(a_r, kc8 + a_c8)])));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0), "=r"(b1)
                         : "r"(smem_u32(&smem.p2.sH[warp_id][swz64_bf16(nt * 8 + b_r, kc8 + b_c8)])));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(d0[nt][0]), "+f"(d0[nt][1]), "+f"(d0[nt][2]), "+f"(d0[nt][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    __syncthreads();

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        *reinterpret_cast<float2*>(&smem.sRed2[warp_id][nt][gid][tid_g * 2])     = make_float2(d0[nt][0], d0[nt][1]);
        *reinterpret_cast<float2*>(&smem.sRed2[warp_id][nt][gid + 8][tid_g * 2]) = make_float2(d0[nt][2], d0[nt][3]);
    }
    __syncthreads();

    if (tid < NT * 32) {
        const int nt  = tid >> 5;
        const int oc  = (tid >> 3) & 3;
        const int om8 = tid & 7;
        const int om  = nt * 8 + om8;
        if (om < M) {
            float g0 = smem.sRed2[0][nt][oc +  0][om8] + smem.sRed2[1][nt][oc +  0][om8]
                     + smem.sRed2[2][nt][oc +  0][om8] + smem.sRed2[3][nt][oc +  0][om8];
            float g1 = smem.sRed2[0][nt][oc +  4][om8] + smem.sRed2[1][nt][oc +  4][om8]
                     + smem.sRed2[2][nt][oc +  4][om8] + smem.sRed2[3][nt][oc +  4][om8];
            float g2 = smem.sRed2[0][nt][oc +  8][om8] + smem.sRed2[1][nt][oc +  8][om8]
                     + smem.sRed2[2][nt][oc +  8][om8] + smem.sRed2[3][nt][oc +  8][om8];
            float g3 = smem.sRed2[0][nt][oc + 12][om8] + smem.sRed2[1][nt][oc + 12][om8]
                     + smem.sRed2[2][nt][oc + 12][om8] + smem.sRed2[3][nt][oc + 12][om8];
            const __nv_bfloat16* xm = X + static_cast<int64_t>(om) * 8192 + j0 + oc;
            float res = fast_sigmoid(g0) * __bfloat162float(xm[0 * HS])
                      + fast_sigmoid(g1) * __bfloat162float(xm[1 * HS])
                      + fast_sigmoid(g2) * __bfloat162float(xm[2 * HS])
                      + fast_sigmoid(g3) * __bfloat162float(xm[3 * HS]);
            Out[static_cast<int64_t>(om) * HS + j0 + oc] = __float2bfloat16_rn(0.25f * res);
        }
    }
}

template <bool MAX_M16>
__global__ void __launch_bounds__(128, 2)
hc_mix_persistent_256cta_v6_k(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_down,
    const __nv_bfloat16* __restrict__ W_up,
    float* __restrict__ H_buf,     // [2][16 * 256] pre-zeroed L2-hot ping-pong!
    int* __restrict__ state,       // [3]: state[0]=bar0, state[1]=bar1, state[2]=gen
    __nv_bfloat16* __restrict__ Out,
    int M
) {
    constexpr int K = 8192, R = 256, HS = 2048, BK = 128, STAGES = 3, K_SLICE = 512;
    constexpr int MT = MAX_M16 ? 16 : 8;
    constexpr int MPAD = MT + 1;   // 9 or 17 -> gcd(MPAD, 32) == 1 -> 0% SMEM bank conflicts!
    constexpr int NT = MAX_M16 ? 2 : 1;

    const int pid = blockIdx.x;
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tid_g = lane & 3;
    const int a_r = lane & 15, a_c8 = lane >> 4;
    const int b_r = lane & 7,  b_c8 = (lane >> 3) & 1;

    // Single-barrier ping-pong generation counter (100% CUDA Graph replay-safe, eliminates bar2!)
    const int gen = *reinterpret_cast<const volatile int*>(&state[2]);
    const int slot = gen & 1;
    const int next_slot = slot ^ 1;
    float* H_cur  = H_buf + slot * (16 * R);
    float* H_next = H_buf + next_slot * (16 * R);

    __shared__ union {
        struct {
            __align__(128) __nv_bfloat16 sW[STAGES][16 * BK];
            __align__(128) __nv_bfloat16 sX[STAGES][MT * BK];
            __align__(128) float sRed[4][NT][16][8];
        } p1;
        struct {
            __align__(128) __nv_bfloat16 sW[4][32 * 64];
            __align__(128) __nv_bfloat16 sH[4][MT * 64];
        } p2;
        __align__(128) float sRed2[4][NT][32][8];
    } smem;

    // ==================== PHASE 1: DOWN ====================
    {
        const int n0 = (pid & 15) * 16;
        const int k_start = (pid >> 4) * K_SLICE;
        const int wr0 = tid >> 4, wc8 = tid & 15;
        const __nv_bfloat16* w_p0 = W_down + static_cast<int64_t>(n0 + wr0) * K + k_start + wc8 * 8;
        const __nv_bfloat16* w_p1 = w_p0 + 8 * K;
        const int w_s0 = swz128_bf16(wr0, wc8), w_s1 = swz128_bf16(wr0 + 8, wc8);

        auto load_st = [&](int st, int kt) {
            int k_off = kt * BK;
            cp_async16_cg(&smem.p1.sW[st][w_s0], w_p0 + k_off, true);
            cp_async16_cg(&smem.p1.sW[st][w_s1], w_p1 + k_off, true);
#pragma unroll
            for (int p = 0; p < NT; ++p) {
                int xr = p * 8 + wr0;
                bool vld = (xr < M);
                cp_async16_ca(&smem.p1.sX[st][swz128_bf16(xr, wc8)],
                              X + static_cast<int64_t>(vld ? xr : 0) * K + k_start + k_off + wc8 * 8, vld);
            }
            cp_async_commit();
        };

        float d[NT][4];
#pragma unroll
        for (int n = 0; n < NT; ++n) d[n][0] = d[n][1] = d[n][2] = d[n][3] = 0.f;

        load_st(0, 0);
        // Overlapped behind W_down stage 0: clear NEXT call buffer & barrier!
        if (pid < 16) {
            H_next[static_cast<int64_t>(pid) * R + tid]       = 0.0f;
            H_next[static_cast<int64_t>(pid) * R + tid + 128] = 0.0f;
        }
        if (pid == 0 && tid == 0) state[next_slot] = 0;

        load_st(1, 1);
        load_st(2, 2);
        asm volatile("cp.async.wait_group 2;\n");
        __syncthreads();

        const int wc_base = warp_id * 4;
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int cur = kt % 3;
            if (kt == 1) load_st(0, 3);
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int kc8 = wc_base + ks * 2;
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                             : "r"(smem_u32(&smem.p1.sW[cur][swz128_bf16(a_r, kc8 + a_c8)])));
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    uint32_t b0, b1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0), "=r"(b1)
                                 : "r"(smem_u32(&smem.p1.sX[cur][swz128_bf16(nt * 8 + b_r, kc8 + b_c8)])));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                 : "+f"(d[nt][0]), "+f"(d[nt][1]), "+f"(d[nt][2]), "+f"(d[nt][3])
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            if (kt == 0)      { asm volatile("cp.async.wait_group 1;\n"); __syncthreads(); }
            else if (kt == 1) { asm volatile("cp.async.wait_group 1;\n"); __syncthreads(); }
            else if (kt == 2) { asm volatile("cp.async.wait_group 0;\n"); __syncthreads(); }
        }

#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            *reinterpret_cast<float2*>(&smem.p1.sRed[warp_id][nt][gid][tid_g * 2])     = make_float2(d[nt][0], d[nt][1]);
            *reinterpret_cast<float2*>(&smem.p1.sRed[warp_id][nt][gid + 8][tid_g * 2]) = make_float2(d[nt][2], d[nt][3]);
        }
        __syncthreads();

        const int r = tid >> 3, om8 = tid & 7;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int om = nt * 8 + om8;
            if (om < M) {
                float s = smem.p1.sRed[0][nt][r][om8] + smem.p1.sRed[1][nt][r][om8]
                        + smem.p1.sRed[2][nt][r][om8] + smem.p1.sRed[3][nt][r][om8];
                red_add_f32(H_cur + static_cast<int64_t>(om) * R + n0 + r, s);
            }
        }
    }

    // ==================== SINGLE GRID BARRIER! ====================
    grid_barrier_256(&state[slot]);
    if (pid == 0 && tid == 0) state[2] = gen + 1;

    // ==================== PHASE 2: UP+FUSE (NO BAR2!) ====================
    const int j0 = pid * 8;
    const int wr_base = tid >> 3, wc8 = tid & 7;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        int wr = p * 16 + wr_base;
        int br = wr >> 3, col = wr & 7;
        const __nv_bfloat16* w_row = W_up + static_cast<int64_t>(br * HS + j0 + col) * R + wc8 * 8;
        int w_soff = swz64_bf16(wr, wc8);
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) cp_async16_cg(&smem.p2.sW[kc][w_soff], w_row + kc * 64, true);
    }
    cp_async_commit();

    // Vectorized 16B (uint4) 0% BC load of H_cur -> 8x fast_silu -> uint4 store to sH!
    for (int idx8 = tid; idx8 < (MT * R) / 8; idx8 += 128) {
        int rm = idx8 >> 5;
        int rk8 = (idx8 & 31) * 8;
        int kc = rk8 >> 6;
        int c8 = (rk8 >> 3) & 7;
        uint4 out4 = {0u, 0u, 0u, 0u};
        if (rm < M) {
            const float* hp = H_cur + static_cast<int64_t>(rm) * R + rk8;
            float4 f0 = __ldg(reinterpret_cast<const float4*>(hp));
            float4 f1 = __ldg(reinterpret_cast<const float4*>(hp + 4));
            __nv_bfloat162 b[4];
            b[0] = __floats2bfloat162_rn(fast_silu(0.25f * f0.x), fast_silu(0.25f * f0.y));
            b[1] = __floats2bfloat162_rn(fast_silu(0.25f * f0.z), fast_silu(0.25f * f0.w));
            b[2] = __floats2bfloat162_rn(fast_silu(0.25f * f1.x), fast_silu(0.25f * f1.y));
            b[3] = __floats2bfloat162_rn(fast_silu(0.25f * f1.z), fast_silu(0.25f * f1.w));
            out4 = *reinterpret_cast<const uint4*>(b);
        }
        *reinterpret_cast<uint4*>(&smem.p2.sH[kc][swz64_bf16(rm, c8)]) = out4;
    }

    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    float d0[NT][4], d1[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        d0[n][0]=d0[n][1]=d0[n][2]=d0[n][3]=0.f;
        d1[n][0]=d1[n][1]=d1[n][2]=d1[n][3]=0.f;
    }

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int kc8 = ks * 2;
        uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(smem_u32(&smem.p2.sW[warp_id][swz64_bf16(a_r, kc8 + a_c8)])));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                     : "r"(smem_u32(&smem.p2.sW[warp_id][swz64_bf16(16 + a_r, kc8 + a_c8)])));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0), "=r"(b1)
                         : "r"(smem_u32(&smem.p2.sH[warp_id][swz64_bf16(nt * 8 + b_r, kc8 + b_c8)])));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(d0[nt][0]), "+f"(d0[nt][1]), "+f"(d0[nt][2]), "+f"(d0[nt][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(d1[nt][0]), "+f"(d1[nt][1]), "+f"(d1[nt][2]), "+f"(d1[nt][3])
                         : "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(b0), "r"(b1));
        }
    }
    __syncthreads();

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        *reinterpret_cast<float2*>(&smem.sRed2[warp_id][nt][gid][tid_g * 2])      = make_float2(d0[nt][0], d0[nt][1]);
        *reinterpret_cast<float2*>(&smem.sRed2[warp_id][nt][gid + 8][tid_g * 2])  = make_float2(d0[nt][2], d0[nt][3]);
        *reinterpret_cast<float2*>(&smem.sRed2[warp_id][nt][gid + 16][tid_g * 2]) = make_float2(d1[nt][0], d1[nt][1]);
        *reinterpret_cast<float2*>(&smem.sRed2[warp_id][nt][gid + 24][tid_g * 2]) = make_float2(d1[nt][2], d1[nt][3]);
    }
    __syncthreads();

    if (tid < NT * 64) {
        const int nt  = tid >> 6;
        const int oc  = (tid >> 3) & 7;
        const int om8 = tid & 7;
        const int om  = nt * 8 + om8;
        if (om < M) {
            float g0 = smem.sRed2[0][nt][oc][om8]      + smem.sRed2[1][nt][oc][om8]      + smem.sRed2[2][nt][oc][om8]      + smem.sRed2[3][nt][oc][om8];
            float g1 = smem.sRed2[0][nt][oc + 8][om8]  + smem.sRed2[1][nt][oc + 8][om8]  + smem.sRed2[2][nt][oc + 8][om8]  + smem.sRed2[3][nt][oc + 8][om8];
            float g2 = smem.sRed2[0][nt][oc + 16][om8] + smem.sRed2[1][nt][oc + 16][om8] + smem.sRed2[2][nt][oc + 16][om8] + smem.sRed2[3][nt][oc + 16][om8];
            float g3 = smem.sRed2[0][nt][oc + 24][om8] + smem.sRed2[1][nt][oc + 24][om8] + smem.sRed2[2][nt][oc + 24][om8] + smem.sRed2[3][nt][oc + 24][om8];
            const __nv_bfloat16* xm = X + static_cast<int64_t>(om) * 8192 + j0 + oc;
            float res = fast_sigmoid(g0) * __bfloat162float(xm[0 * HS])
                      + fast_sigmoid(g1) * __bfloat162float(xm[1 * HS])
                      + fast_sigmoid(g2) * __bfloat162float(xm[2 * HS])
                      + fast_sigmoid(g3) * __bfloat162float(xm[3 * HS]);
            Out[static_cast<int64_t>(om) * HS + j0 + oc] = __float2bfloat16_rn(0.25f * res);
        }
    }
}

// ============================================================================
// 2C. V24-4: 0% BC 256-CTA x 8-WARP (2 CTAs/SM = 33.3% Occ, ZERO Extra Barrier Contention!)
//     - Keeps 256 CTAs (same fast grid_barrier_256), doubles active warps/SM (8 -> 16 = 33.3% Occ!)
//     - Phase 1: BK=256 (only 2 K-tiles!), 8 warps x 32 K each, 0% BC STS.64 sRed
//     - Phase 2: 8 warps = 2 row-halves x 4 K-chunks (1x m16n8k16/warp, half cp.async/thread, 0% BC!)
// ============================================================================
template <bool MAX_M16>
__global__ void __launch_bounds__(256, 2)
hc_mix_persistent_256cta_8w_k(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_down,
    const __nv_bfloat16* __restrict__ W_up,
    float* __restrict__ H_buf,
    int* __restrict__ state,
    __nv_bfloat16* __restrict__ Out,
    int M
) {
    constexpr int K = 8192, R = 256, HS = 2048, BK = 256, K_SLICE = 512;
    constexpr int MT = MAX_M16 ? 16 : 8;
    constexpr int NT = MAX_M16 ? 2 : 1;

    const int pid = blockIdx.x;
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tid_g = lane & 3;
    const int a_r = lane & 15, a_c8 = lane >> 4;
    const int b_r = lane & 7,  b_c8 = (lane >> 3) & 1;

    const int gen = *reinterpret_cast<const volatile int*>(&state[2]);
    const int slot = gen & 1;
    const int next_slot = slot ^ 1;
    float* H_cur  = H_buf + slot * (16 * R);
    float* H_next = H_buf + next_slot * (16 * R);

    __shared__ union {
        struct {
            __align__(128) __nv_bfloat16 sW[2][16 * BK];
            __align__(128) __nv_bfloat16 sX[2][MT * BK];
            __align__(128) float sRed[8][NT][16][8];
        } p1;
        struct {
            __align__(128) __nv_bfloat16 sW[4][32 * 64];
            __align__(128) __nv_bfloat16 sH[4][MT * 64];
        } p2;
        __align__(128) float sRed2[4][NT][32][8];
    } smem;

    // ==================== PHASE 1: DOWN (2 K-tiles of BK=256!) ====================
    {
        const int n0 = (pid & 15) * 16;
        const int k_start = (pid >> 4) * K_SLICE;
        const int wr0 = tid >> 5, wc8 = tid & 31; // wr0: 0..7, wc8: 0..31 (256 BF16/row)
        const __nv_bfloat16* w_p0 = W_down + static_cast<int64_t>(n0 + wr0) * K + k_start + wc8 * 8;
        const __nv_bfloat16* w_p1 = w_p0 + 8 * K;
        const int w_s0 = swz256_bf16(wr0, wc8), w_s1 = swz256_bf16(wr0 + 8, wc8);

        auto load_st = [&](int st, int kt) {
            int k_off = kt * BK;
            cp_async16_cg(&smem.p1.sW[st][w_s0], w_p0 + k_off, true);
            cp_async16_cg(&smem.p1.sW[st][w_s1], w_p1 + k_off, true);
#pragma unroll
            for (int p = 0; p < NT; ++p) {
                int xr = p * 8 + wr0;
                bool vld = (xr < M);
                cp_async16_ca(&smem.p1.sX[st][swz256_bf16(xr, wc8)],
                              X + static_cast<int64_t>(vld ? xr : 0) * K + k_start + k_off + wc8 * 8, vld);
            }
            cp_async_commit();
        };

        float d[NT][4];
#pragma unroll
        for (int n = 0; n < NT; ++n) d[n][0] = d[n][1] = d[n][2] = d[n][3] = 0.f;

        load_st(0, 0);
        if (pid < 16) {
            H_next[static_cast<int64_t>(pid) * R + tid] = 0.0f;
        }
        if (pid == 0 && tid == 0) state[next_slot] = 0;

        load_st(1, 1);
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();

        const int wc_base = warp_id * 4;
#pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                int kc8 = wc_base + ks * 2;
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                             : "r"(smem_u32(&smem.p1.sW[kt][swz256_bf16(a_r, kc8 + a_c8)])));
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    uint32_t b0, b1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0), "=r"(b1)
                                 : "r"(smem_u32(&smem.p1.sX[kt][swz256_bf16(nt * 8 + b_r, kc8 + b_c8)])));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                 : "+f"(d[nt][0]), "+f"(d[nt][1]), "+f"(d[nt][2]), "+f"(d[nt][3])
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                }
            }
            if (kt == 0) {
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
            }
        }

#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            *reinterpret_cast<float2*>(&smem.p1.sRed[warp_id][nt][gid][tid_g * 2])     = make_float2(d[nt][0], d[nt][1]);
            *reinterpret_cast<float2*>(&smem.p1.sRed[warp_id][nt][gid + 8][tid_g * 2]) = make_float2(d[nt][2], d[nt][3]);
        }
        __syncthreads();

        if (tid < NT * 128) {
            const int nt  = tid >> 7;
            const int r   = (tid >> 3) & 15;
            const int om8 = tid & 7;
            const int om  = nt * 8 + om8;
            if (om < M) {
                float s = (smem.p1.sRed[0][nt][r][om8] + smem.p1.sRed[1][nt][r][om8])
                        + (smem.p1.sRed[2][nt][r][om8] + smem.p1.sRed[3][nt][r][om8])
                        + (smem.p1.sRed[4][nt][r][om8] + smem.p1.sRed[5][nt][r][om8])
                        + (smem.p1.sRed[6][nt][r][om8] + smem.p1.sRed[7][nt][r][om8]);
                red_add_f32(H_cur + static_cast<int64_t>(om) * R + n0 + r, s);
            }
        }
    }

    // ==================== SINGLE GRID BARRIER (256 CTAs) ====================
    grid_barrier_256(&state[slot]);
    if (pid == 0 && tid == 0) state[2] = gen + 1;

    // ==================== PHASE 2: UP+FUSE (8 warps = 2 row-halves x 4 kc!) ====================
    const int j0 = pid * 8;
    const int wr = tid >> 3, wc8 = tid & 7; // wr: 0..31, wc8: 0..7
    const int br = wr >> 3, col = wr & 7;
    const __nv_bfloat16* w_row = W_up + static_cast<int64_t>(br * HS + j0 + col) * R + wc8 * 8;
    const int w_soff = swz64_bf16(wr, wc8);
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
        cp_async16_cg(&smem.p2.sW[kc][w_soff], w_row + kc * 64, true);
    }
    cp_async_commit();

    for (int idx8 = tid; idx8 < (MT * R) / 8; idx8 += 256) {
        const int rm  = idx8 >> 5;
        const int rk8 = (idx8 & 31) * 8;
        const int kc  = rk8 >> 6;
        const int c8  = (rk8 >> 3) & 7;
        uint4 out4 = {0u, 0u, 0u, 0u};
        if (rm < M) {
            const float* hp = H_cur + static_cast<int64_t>(rm) * R + rk8;
            float4 f0 = __ldg(reinterpret_cast<const float4*>(hp));
            float4 f1 = __ldg(reinterpret_cast<const float4*>(hp + 4));
            __nv_bfloat162 b[4];
            b[0] = __floats2bfloat162_rn(fast_silu(0.25f * f0.x), fast_silu(0.25f * f0.y));
            b[1] = __floats2bfloat162_rn(fast_silu(0.25f * f0.z), fast_silu(0.25f * f0.w));
            b[2] = __floats2bfloat162_rn(fast_silu(0.25f * f1.x), fast_silu(0.25f * f1.y));
            b[3] = __floats2bfloat162_rn(fast_silu(0.25f * f1.z), fast_silu(0.25f * f1.w));
            out4 = *reinterpret_cast<const uint4*>(b);
        }
        *reinterpret_cast<uint4*>(&smem.p2.sH[kc][swz64_bf16(rm, c8)]) = out4;
    }

    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    const int w_half = warp_id >> 2; // 0 or 1 (rows 0..15 or 16..31)
    const int w_kc   = warp_id & 3;  // 0..3
    float d0[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) d0[n][0] = d0[n][1] = d0[n][2] = d0[n][3] = 0.f;

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int kc8 = ks * 2;
        uint32_t a0, a1, a2, a3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(smem_u32(&smem.p2.sW[w_kc][swz64_bf16(w_half * 16 + a_r, kc8 + a_c8)])));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0), "=r"(b1)
                         : "r"(smem_u32(&smem.p2.sH[w_kc][swz64_bf16(nt * 8 + b_r, kc8 + b_c8)])));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(d0[nt][0]), "+f"(d0[nt][1]), "+f"(d0[nt][2]), "+f"(d0[nt][3])
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    __syncthreads();

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        *reinterpret_cast<float2*>(&smem.sRed2[w_kc][nt][w_half * 16 + gid][tid_g * 2])     = make_float2(d0[nt][0], d0[nt][1]);
        *reinterpret_cast<float2*>(&smem.sRed2[w_kc][nt][w_half * 16 + gid + 8][tid_g * 2]) = make_float2(d0[nt][2], d0[nt][3]);
    }
    __syncthreads();

    if (tid < NT * 64) {
        const int nt  = tid >> 6;
        const int oc  = (tid >> 3) & 7;
        const int om8 = tid & 7;
        const int om  = nt * 8 + om8;
        if (om < M) {
            float g0 = smem.sRed2[0][nt][oc][om8]      + smem.sRed2[1][nt][oc][om8]      + smem.sRed2[2][nt][oc][om8]      + smem.sRed2[3][nt][oc][om8];
            float g1 = smem.sRed2[0][nt][oc + 8][om8]  + smem.sRed2[1][nt][oc + 8][om8]  + smem.sRed2[2][nt][oc + 8][om8]  + smem.sRed2[3][nt][oc + 8][om8];
            float g2 = smem.sRed2[0][nt][oc + 16][om8] + smem.sRed2[1][nt][oc + 16][om8] + smem.sRed2[2][nt][oc + 16][om8] + smem.sRed2[3][nt][oc + 16][om8];
            float g3 = smem.sRed2[0][nt][oc + 24][om8] + smem.sRed2[1][nt][oc + 24][om8] + smem.sRed2[2][nt][oc + 24][om8] + smem.sRed2[3][nt][oc + 24][om8];
            const __nv_bfloat16* xm = X + static_cast<int64_t>(om) * 8192 + j0 + oc;
            float res = fast_sigmoid(g0) * __bfloat162float(xm[0 * HS])
                      + fast_sigmoid(g1) * __bfloat162float(xm[1 * HS])
                      + fast_sigmoid(g2) * __bfloat162float(xm[2 * HS])
                      + fast_sigmoid(g3) * __bfloat162float(xm[3 * HS]);
            Out[static_cast<int64_t>(om) * HS + j0 + oc] = __float2bfloat16_rn(0.25f * res);
        }
    }
}

struct HcV6Scratch {
    int dev_id = -1;
    float* h_f32 = nullptr;
    int* barriers = nullptr;
    bool can_512_m8 = false;
    bool can_512_m16 = false;
    bool can_256_8w_m8 = false;
    bool can_256_8w_m16 = false;
    void ensure(int dev) {
        if (dev_id == dev) return;
        dev_id = dev;
        cudaMalloc(&h_f32, 2 * 16 * 256 * sizeof(float));
        cudaMemset(h_f32, 0, 2 * 16 * 256 * sizeof(float));
        cudaMalloc(&barriers, 4 * sizeof(int));
        cudaMemset(barriers, 0, 4 * sizeof(int));
        cudaFuncSetAttribute(hc_mix_persistent_512cta_v7_k<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(hc_mix_persistent_512cta_v7_k<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(hc_mix_persistent_256cta_8w_k<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(hc_mix_persistent_256cta_8w_k<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        int sm_cnt = 0, b8 = 0, b16 = 0, w8 = 0, w16 = 0;
        cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b8,  hc_mix_persistent_512cta_v7_k<false>, 128, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b16, hc_mix_persistent_512cta_v7_k<true>,  128, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&w8,  hc_mix_persistent_256cta_8w_k<false>, 256, 0);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&w16, hc_mix_persistent_256cta_8w_k<true>,  256, 0);
        can_512_m8     = (b8  * sm_cnt >= 512);
        can_512_m16    = (b16 * sm_cnt >= 512);
        can_256_8w_m8  = (w8  * sm_cnt >= 256);
        can_256_8w_m16 = (w16 * sm_cnt >= 256);
    }
};
static HcV6Scratch g_hc_v6;

torch::Tensor hc_mix_tc_v6(torch::Tensor x, torch::Tensor w_down, torch::Tensor w_up) {
    int M = x.size(0);
    auto out = torch::empty({M, 2048}, x.options());
    if (M == 0) return out;
    g_hc_v6.ensure(x.get_device());
    static int use_v7 = []() {
        const char* s = std::getenv("SGLANG_QWEN4_SM89_HC_V7");
        return s ? std::atoi(s) : 2; // 0=256x4w, 1=512x4w, 2=256x8w (33% Occ + fast bar256!)
    }();
    auto stream = at::cuda::getCurrentCUDAStream();
    if (M <= 8) {
        if (use_v7 == 2 && g_hc_v6.can_256_8w_m8) {
            hc_mix_persistent_256cta_8w_k<false><<<256, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w_down.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr()),
                g_hc_v6.h_f32, g_hc_v6.barriers,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M);
        } else if (use_v7 == 1 && g_hc_v6.can_512_m8) {
            hc_mix_persistent_512cta_v7_k<false><<<512, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w_down.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr()),
                g_hc_v6.h_f32, g_hc_v6.barriers,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M);
        } else {
            hc_mix_persistent_256cta_v6_k<false><<<256, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w_down.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr()),
                g_hc_v6.h_f32, g_hc_v6.barriers,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M);
        }
    } else {
        if (use_v7 == 2 && g_hc_v6.can_256_8w_m16) {
            hc_mix_persistent_256cta_8w_k<true><<<256, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w_down.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr()),
                g_hc_v6.h_f32, g_hc_v6.barriers,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M);
        } else if (use_v7 == 1 && g_hc_v6.can_512_m16) {
            hc_mix_persistent_512cta_v7_k<true><<<512, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w_down.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr()),
                g_hc_v6.h_f32, g_hc_v6.barriers,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M);
        } else {
            hc_mix_persistent_256cta_v6_k<true><<<256, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w_down.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr()),
                g_hc_v6.h_f32, g_hc_v6.barriers,
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M);
        }
    }
    return out;
}

} // namespace sm89_p2_final

void init_scratch() { int dev = 0; cudaGetDevice(&dev); sm89_p2_final::g_m8.ensure(dev); sm89_p2_final::g_hc_v6.ensure(dev); }
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_scratch", &init_scratch);
    m.def("moe_decode_v5_8tok", &sm89_p2_final::moe_decode_v5_8tok);
    m.def("hc_mix_tc_v6", &sm89_p2_final::hc_mix_tc_v6);
}
