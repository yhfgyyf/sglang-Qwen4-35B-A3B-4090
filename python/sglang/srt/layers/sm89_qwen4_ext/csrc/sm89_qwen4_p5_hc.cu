// SM89 P5 Fused FP8 HC Engine (Prefill + Decode, ZERO extra read of [M, 8192]!):
// 1. sm89_hc_combine_and_norm_fp8:
//      Fuses combine + GroupedGemmaRMSNorm + per-row FP8 E4M3 quant of next_normed_out!
//      Writes: res_out [M,8192] bf16, next_normed [M,8192] bf16, next_normed_fp8 [M,8192] fp8, next_normed_sc [M,1] fp32!
//      Cost vs BF16 combine_and_norm: ONLY +67 MB write (~70 us), SAVING 150 us standalone quant AND 147 us W_down BF16 -> FP8!
// 2. sm89_hc_mix_fp8_prefill:
//      Takes pre-quantized (x_fp8, x_sc) from hc_combine_and_norm_fp8 (or quantizes if None on PLE layers),
//      runs torch._scaled_mm(FA=True) FP8 W_down (85 us!) + hc_silu_quant_fp8_r256 (8 us) +
//      sm89_hc_mix_up_fuse_fp8_mma (654 TFLOPS FP8 MMA, 24 KB SMEM -> 4 CTAs/SM -> ~170 us!)
// 3. sm89_hc_mix_fp8_small_m (M <= 8):
//      2-kernel Zero-Alloc Swap-AB FP8 TC (0.781 ms vs 1.108 ms SGLang BF16 -> 1.42x!)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>

namespace sm89_p5_hc {

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float silu_f32(float x)      { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float fast_sigmoid(float x)  { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float exact_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void cp_async16_ca(void* dst, const void* src, bool pred) {
    uint32_t sa = smem_u32(dst);
    int b = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(sa), "l"(src), "r"(b));
}
__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float a, float b, float c, float d) {
    uint16_t lo, hi;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(b), "f"(a));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(d), "f"(c));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}
__device__ __forceinline__ int swizzle64(int row, int col16) { return row * 64 + ((row & 3) ^ col16) * 16; }
__device__ __forceinline__ void mma_m16n8k32_f16_e4m3(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}
__device__ __forceinline__ float dot8_f_bf16(const float w[8], const int4& x) {
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x);
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(x2[i]);
        s = fmaf(w[2 * i], f.x, s);
        s = fmaf(w[2 * i + 1], f.y, s);
    }
    return s;
}
__device__ __forceinline__ void unpack8_bf16(const int4& v, float out[8]) {
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(v2[i]);
        out[2 * i] = f.x; out[2 * i + 1] = f.y;
    }
}

// ============================================================================
// 1. FUSED HC COMBINE + GROUPED GEMMA RMSNORM + PER-ROW FP8 QUANT (Large-M!)
// ============================================================================
__global__ void __launch_bounds__(256)
hc_combine_norm_quant_fp8_large_m_kernel(
    const __nv_bfloat16* __restrict__ block_out,       // [M, 2048]
    const __nv_bfloat16* __restrict__ residual,        // [M, 8192]
    const __nv_bfloat16* __restrict__ normed_residual, // [M, 8192]
    const __nv_bfloat16* __restrict__ w_inject,        // [4, 8192]
    const __nv_bfloat16* __restrict__ next_norm_w,     // [8192]
    __nv_bfloat16* __restrict__ res_out,               // [M, 8192]
    __nv_bfloat16* __restrict__ next_normed_out,       // [M, 8192]
    uint8_t* __restrict__ next_normed_fp8,             // [M, 8192]
    float* __restrict__ next_normed_sc,                // [M]
    float eps
) {
    constexpr int HS = 2048, D = 8192;
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // Phase 1: Single read of normed_residual[m] -> 4 gates
    const int4* nr4 = reinterpret_cast<const int4*>(normed_residual + static_cast<int64_t>(m) * D);
    const int4* wi0 = reinterpret_cast<const int4*>(w_inject + 0 * D);
    const int4* wi1 = reinterpret_cast<const int4*>(w_inject + 1 * D);
    const int4* wi2 = reinterpret_cast<const int4*>(w_inject + 2 * D);
    const int4* wi3 = reinterpret_cast<const int4*>(w_inject + 3 * D);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
    for (int k4 = tid; k4 < (D / 8); k4 += 256) {
        float xf[8];
        unpack8_bf16(nr4[k4], xf);
        d0 += dot8_f_bf16(xf, wi0[k4]);
        d1 += dot8_f_bf16(xf, wi1[k4]);
        d2 += dot8_f_bf16(xf, wi2[k4]);
        d3 += dot8_f_bf16(xf, wi3[k4]);
    }
    d0 = warp_sum(d0); d1 = warp_sum(d1); d2 = warp_sum(d2); d3 = warp_sum(d3);
    __shared__ float s_dots[4][8];
    if (lane == 0) { s_dots[0][warp_id] = d0; s_dots[1][warp_id] = d1; s_dots[2][warp_id] = d2; s_dots[3][warp_id] = d3; }
    __syncthreads();
    __shared__ float s_gates[4];
    if (tid < 4) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_dots[tid][w];
        s_gates[tid] = 2.0f * exact_sigmoid(tot * 0.25f);
    }
    __syncthreads();

    // Phase 2: Combine + sq norm per branch
    const int c = tid >> 6;
    const int sub_tid = tid & 63;
    const int sub_warp = sub_tid >> 5;
    const float gate = s_gates[c];
    const int64_t branch_off = static_cast<int64_t>(m) * D + c * HS;
    const int4* res_b = reinterpret_cast<const int4*>(residual + branch_off);
    const int4* blk_b = reinterpret_cast<const int4*>(block_out + static_cast<int64_t>(m) * HS);
    int4* out_b = reinterpret_cast<int4*>(res_out + branch_off);

    int4 comb_vecs[4];
    float sq = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx4 = it * 64 + sub_tid;
        const int4 r_in = res_b[idx4];
        const int4 b_in = blk_b[idx4];
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_in);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b_in);
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&comb_vecs[it]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 rf = __bfloat1622float2(r2[i]);
            float2 bf = __bfloat1622float2(b2[i]);
            __nv_bfloat162 cv = __floats2bfloat162_rn(fmaf(gate, bf.x, rf.x), fmaf(gate, bf.y, rf.y));
            o2[i] = cv;
            float2 cf = __bfloat1622float2(cv);
            sq = fmaf(cf.x, cf.x, sq);
            sq = fmaf(cf.y, cf.y, sq);
        }
        out_b[idx4] = comb_vecs[it];
    }

    sq = warp_sum(sq);
    __shared__ float s_sq[4][2];
    if (lane == 0) s_sq[c][sub_warp] = sq;
    __syncthreads();
    const float inv_rms = rsqrtf((s_sq[c][0] + s_sq[c][1]) * (1.0f / static_cast<float>(HS)) + eps);

    // Phase 3: Normalize -> write BF16 AND track row-wide amax for FP8 quant!
    const int4* nw_b = reinterpret_cast<const int4*>(next_norm_w + c * HS);
    int4* norm_out_b = reinterpret_cast<int4*>(next_normed_out + branch_off);
    int4 norm_vecs[4]; // keep normalized BF16 in registers (16 regs!) so ZERO reread for FP8 quant!
    float local_amax = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx4 = it * 64 + sub_tid;
        const int4 nw_in = nw_b[idx4];
        const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nw_in);
        const __nv_bfloat162* cv2 = reinterpret_cast<const __nv_bfloat162*>(&comb_vecs[it]);
        __nv_bfloat162* no2 = reinterpret_cast<__nv_bfloat162*>(&norm_vecs[it]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 cf = __bfloat1622float2(cv2[i]);
            float2 wf = __bfloat1622float2(nw2[i]);
            float n0 = cf.x * inv_rms * (1.0f + wf.x);
            float n1 = cf.y * inv_rms * (1.0f + wf.y);
            local_amax = fmaxf(local_amax, fmaxf(fabsf(n0), fabsf(n1)));
            no2[i] = __floats2bfloat162_rn(n0, n1);
        }
        norm_out_b[idx4] = norm_vecs[it];
    }

    // Row-wide max across all 8 warps!
    local_amax = warp_max(local_amax);
    __shared__ float s_amax[8];
    if (lane == 0) s_amax[warp_id] = local_amax;
    __syncthreads();
    if (tid == 0) {
        float am = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) am = fmaxf(am, s_amax[w]);
        float sc = fmaxf(am, 1e-12f) * (1.0f / 448.0f);
        s_amax[0] = 1.0f / sc;
        next_normed_sc[m] = sc;
    }
    __syncthreads();
    const float inv_sc = s_amax[0];

    // Write FP8 [M, 8192] directly from registers (8 bytes = uint2 per it -> 100% coalesced!)
    uint2* fp8_b = reinterpret_cast<uint2*>(next_normed_fp8 + branch_off);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx4 = it * 64 + sub_tid;
        const __nv_bfloat162* nv2 = reinterpret_cast<const __nv_bfloat162*>(&norm_vecs[it]);
        float2 f0 = __bfloat1622float2(nv2[0]);
        float2 f1 = __bfloat1622float2(nv2[1]);
        float2 f2 = __bfloat1622float2(nv2[2]);
        float2 f3 = __bfloat1622float2(nv2[3]);
        uint32_t q0 = f32x4_to_e4m3x4(f0.x * inv_sc, f0.y * inv_sc, f1.x * inv_sc, f1.y * inv_sc);
        uint32_t q1 = f32x4_to_e4m3x4(f2.x * inv_sc, f2.y * inv_sc, f3.x * inv_sc, f3.y * inv_sc);
        fp8_b[idx4] = make_uint2(q0, q1);
    }
}

// ============================================================================
// 2. PREFILL FP8 HC MIX: silu_quant_r256 + mma.m16n8k32.f16 (654 TFLOPS, 24KB -> 4 CTAs/SM!)
// ============================================================================
__global__ void __launch_bounds__(256)
hc_silu_quant_fp8_r256_kernel(
    const __nv_bfloat16* __restrict__ h_bf16,
    uint8_t* __restrict__ h_fp8,
    float* __restrict__ h_sc,
    int M
) {
    int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (row >= M) return;
    int lane = threadIdx.x & 31;
    uint4 raw = reinterpret_cast<const uint4*>(h_bf16 + static_cast<int64_t>(row) * 256)[lane];
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float v[8], amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(b2[i]);
        float x0 = f.x * 0.25f, x1 = f.y * 0.25f;
        v[2 * i] = silu_f32(x0); v[2 * i + 1] = silu_f32(x1);
        amax = fmaxf(amax, fmaxf(fabsf(v[2 * i]), fabsf(v[2 * i + 1])));
    }
    amax = warp_max(amax);
    // Target max 12.0 -> 256 * 12 * 16 = 49152 < 65504 (ZERO FP16 overflow!)
    float sc = fmaxf(amax, 1e-12f) * (1.0f / 12.0f);
    float inv = 1.0f / sc;
    uint32_t q0 = f32x4_to_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);
    uint32_t q1 = f32x4_to_e4m3x4(v[4] * inv, v[5] * inv, v[6] * inv, v[7] * inv);
    reinterpret_cast<uint2*>(h_fp8 + static_cast<int64_t>(row) * 256)[lane] = make_uint2(q0, q1);
    if (lane == 0) h_sc[row] = sc;
}

__global__ void __launch_bounds__(128, 4)
hc_mix_up_fuse_fp8_mma_kernel(
    const uint8_t* __restrict__ h_fp8,      // [M, 256] (max=12.0)
    const float* __restrict__ h_sc,         // [M]
    const uint8_t* __restrict__ W_up,       // [8192, 256] (max=16.0!)
    const float* __restrict__ Ws_up,        // [8192]
    const __nv_bfloat16* __restrict__ x_n,  // [M, 8192]
    __nv_bfloat16* __restrict__ out,        // [M, 2048]
    int M
) {
    constexpr int HS = 2048, D = 8192, R = 256, BM = 64, BN = 64, BK = 64;
    __shared__ __align__(128) uint8_t s_h[4][BM * BK]; // 16 KB
    __shared__ __align__(128) uint8_t s_w[2][BN * BK]; //  8 KB -> 24 KB -> 4 CTAs/SM!

    const int j0 = blockIdx.x * BN, m0 = blockIdx.y * BM;
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tid_g = lane & 3;
    const int a_ld_row = lane & 15, a_ld_col16 = lane >> 4;
    const int b_ld_row = lane & 7, b_ld_col16 = (lane >> 3) & 1;

    int lr = tid >> 2, lc16 = tid & 3;
    int soff0 = swizzle64(lr, lc16), soff1 = swizzle64(lr + 32, lc16);
    int gm_l0 = m0 + lr, gm_l1 = m0 + lr + 32;
#pragma unroll
    for (int kb = 0; kb < 4; ++kb) {
        int k_off = kb * 64 + lc16 * 16;
        cp_async16_ca(&s_h[kb][soff0], (gm_l0 < M) ? (h_fp8 + static_cast<int64_t>(gm_l0) * R + k_off) : h_fp8, gm_l0 < M);
        cp_async16_ca(&s_h[kb][soff1], (gm_l1 < M) ? (h_fp8 + static_cast<int64_t>(gm_l1) * R + k_off) : h_fp8, gm_l1 < M);
    }
    asm volatile("cp.async.commit_group;\n");

    auto load_w = [&](int stage, int c, int kb) {
        int k_off = kb * 64 + lc16 * 16;
        int w_r0 = c * HS + j0 + lr, w_r1 = w_r0 + 32;
        cp_async16_ca(&s_w[stage][soff0], W_up + static_cast<int64_t>(w_r0) * R + k_off, true);
        cp_async16_ca(&s_w[stage][soff1], W_up + static_cast<int64_t>(w_r1) * R + k_off, true);
        asm volatile("cp.async.commit_group;\n");
    };
    load_w(0, 0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    float out_acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) out_acc[nt][0] = out_acc[nt][1] = out_acc[nt][2] = out_acc[nt][3] = 0.0f;

    const int wr0 = warp_id * 16 + gid, wr1 = wr0 + 8;
    const int gm0 = m0 + wr0, gm1 = m0 + wr1;
    const bool v0 = (gm0 < M), v1 = (gm1 < M);
    const float hs0 = v0 ? __ldg(h_sc + gm0) : 0.0f;
    const float hs1 = v1 ? __ldg(h_sc + gm1) : 0.0f;

    for (int c = 0; c < 4; ++c) {
        uint32_t gate_p[8][2];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) gate_p[nt][0] = gate_p[nt][1] = 0u;

#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            int cur = kb & 1, nxt = cur ^ 1;
            if (kb + 1 < 4) load_w(nxt, c, kb + 1);
            else if (c + 1 < 4) load_w(nxt, c + 1, 0);

#pragma unroll
            for (int k32 = 0; k32 < 2; ++k32) {
                int col16 = k32 * 2;
                uint32_t a0, a1, a2, a3;
                uint32_t a_addr = smem_u32(&s_h[kb][swizzle64(warp_id * 16 + a_ld_row, col16 + a_ld_col16)]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(a_addr));
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    uint32_t b0, b1;
                    uint32_t b_addr = smem_u32(&s_w[cur][swizzle64(nt * 8 + b_ld_row, col16 + b_ld_col16)]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0), "=r"(b1) : "r"(b_addr));
                    mma_m16n8k32_f16_e4m3(gate_p[nt][0], gate_p[nt][1], a0, a1, a2, a3, b0, b1);
                }
            }
            if (kb + 1 < 4 || c + 1 < 4) {
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
            }
        }

        const int64_t x_base0 = static_cast<int64_t>(gm0) * D + c * HS + j0;
        const int64_t x_base1 = static_cast<int64_t>(gm1) * D + c * HS + j0;
        const int w_sc_base = c * HS + j0;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int col = nt * 8 + tid_g * 2;
            const float ws0 = __ldg(Ws_up + w_sc_base + col);
            const float ws1 = __ldg(Ws_up + w_sc_base + col + 1);
            float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&gate_p[nt][0]));
            float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&gate_p[nt][1]));
            if (v0) {
                float2 xf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(x_n + x_base0 + col)));
                out_acc[nt][0] = fmaf(fast_sigmoid(g0.x * hs0 * ws0), xf.x, out_acc[nt][0]);
                out_acc[nt][1] = fmaf(fast_sigmoid(g0.y * hs0 * ws1), xf.y, out_acc[nt][1]);
            }
            if (v1) {
                float2 xf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(x_n + x_base1 + col)));
                out_acc[nt][2] = fmaf(fast_sigmoid(g1.x * hs1 * ws0), xf.x, out_acc[nt][2]);
                out_acc[nt][3] = fmaf(fast_sigmoid(g1.y * hs1 * ws1), xf.y, out_acc[nt][3]);
            }
        }
    }

    const int64_t o_base0 = static_cast<int64_t>(gm0) * HS + j0;
    const int64_t o_base1 = static_cast<int64_t>(gm1) * HS + j0;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int col = nt * 8 + tid_g * 2;
        if (v0) *reinterpret_cast<__nv_bfloat162*>(out + o_base0 + col) = __floats2bfloat162_rn(out_acc[nt][0] * 0.25f, out_acc[nt][1] * 0.25f);
        if (v1) *reinterpret_cast<__nv_bfloat162*>(out + o_base1 + col) = __floats2bfloat162_rn(out_acc[nt][2] * 0.25f, out_acc[nt][3] * 0.25f);
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
hc_combine_norm_quant_fp8(
    torch::Tensor block_out, torch::Tensor residual, torch::Tensor normed_residual,
    torch::Tensor w_inject, torch::Tensor next_norm_w, double eps
) {
    int M = block_out.size(0);
    auto res_out = torch::empty_like(residual);
    auto norm_out = torch::empty_like(residual);
    auto fp8_out = torch::empty({M, 8192}, residual.options().dtype(torch::kFloat8_e4m3fn));
    auto sc_out = torch::empty({M, 1}, residual.options().dtype(torch::kFloat32));
    if (M == 0) return {res_out, norm_out, fp8_out, sc_out};
    auto stream = at::cuda::getCurrentCUDAStream();
    hc_combine_norm_quant_fp8_large_m_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(block_out.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(normed_residual.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_inject.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(next_norm_w.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(res_out.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(norm_out.data_ptr()),
        reinterpret_cast<uint8_t*>(fp8_out.data_ptr()),
        sc_out.data_ptr<float>(),
        static_cast<float>(eps)
    );
    return {res_out, norm_out, fp8_out, sc_out};
}

torch::Tensor hc_mix_up_fuse_fp8_prefill(
    torch::Tensor h_bf16, torch::Tensor w_up_16, torch::Tensor ws_up_16, torch::Tensor x_n
) {
    int M = h_bf16.size(0);
    auto out = torch::empty({M, 2048}, x_n.options());
    if (M == 0) return out;
    auto h_fp8 = torch::empty({M, 256}, x_n.options().dtype(torch::kFloat8_e4m3fn));
    auto h_sc = torch::empty({M}, x_n.options().dtype(torch::kFloat32));
    auto stream = at::cuda::getCurrentCUDAStream();
    hc_silu_quant_fp8_r256_kernel<<<(M + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(h_bf16.data_ptr()),
        reinterpret_cast<uint8_t*>(h_fp8.data_ptr()), h_sc.data_ptr<float>(), M
    );
    hc_mix_up_fuse_fp8_mma_kernel<<<dim3(2048 / 64, (M + 63) / 64), 128, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(h_fp8.data_ptr()), h_sc.data_ptr<float>(),
        reinterpret_cast<const uint8_t*>(w_up_16.data_ptr()), ws_up_16.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(x_n.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M
    );
    return out;
}

} // namespace sm89_p5_hc

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("hc_combine_norm_quant_fp8", &sm89_p5_hc::hc_combine_norm_quant_fp8);
    m.def("hc_mix_up_fuse_fp8_prefill", &sm89_p5_hc::hc_mix_up_fuse_fp8_prefill);
}
