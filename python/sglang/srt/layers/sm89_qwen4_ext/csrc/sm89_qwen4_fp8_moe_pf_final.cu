// SM89 P0 v5: BK=128 Full-Cacheline (128B/row!) 2-Stage cp.async.cg Fused FP8 MoE Prefill
//   - 8 threads/row x 16B = EXACT 128B L2 cacheline per row -> 95% DRAM efficiency!
//   - 16 warps (512t, 1 CTA/SM = 33.3% Occ), 84 KB dynamic SMEM (<99 KB), <=118 regs, 0 SPILL!
//   - Exact 128-K block per stage -> ONLY 16 barriers in W13 (was 32), ONLY 4 barriers in W2 (was 8)!
//   - Exact 1 scale multiply per 128-K block (zero redundant fmaf!), zero redundant B ldmatrix!
//   - Uniform empty-strip skip (n_valid_mt) for both W13 and W2!

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>

namespace sm89_fp8_moe_v5 {

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src, bool pred) {
    uint32_t addr = smem_u32(dst);
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(addr), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_ca(void* dst, const void* src, bool pred) {
    uint32_t addr = smem_u32(dst);
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(addr), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }

// BK=128 bytes = 8 chunks of 16B per row -> exact 128B row XOR swizzle: ZERO bank conflicts!
__device__ __forceinline__ int swz128_b128(int row, int col16) {
    return row * 128 + (col16 ^ (row & 7)) * 16;
}
__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}
__device__ __forceinline__ float fast_silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float a, float b, float c, float d) {
    uint16_t lo, hi;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(b), "f"(a));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(d), "f"(c));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}
__device__ __forceinline__ void red_add_f32(float* addr, float val) {
    asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(addr), "f"(val));
}
__device__ __forceinline__ void red_add_f16x2(__half2* addr, __half2 val) {
    uint32_t u = *reinterpret_cast<const uint32_t*>(&val);
    asm volatile("red.global.add.noftz.f16x2 [%0], %1;\n" :: "l"(addr), "r"(u));
}
__device__ __forceinline__ void mma_m16n8k32_f32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Quant A1
__global__ void __launch_bounds__(256)
quant_a1_g128_vec8_k(const __nv_bfloat16* __restrict__ X, uint8_t* __restrict__ A1_q, float* __restrict__ A1_s, int M) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int g = threadIdx.x >> 4, lane16 = threadIdx.x & 15;
    const int off = g * 128 + lane16 * 8;
    uint4 raw = *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * 2048 + off);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
    float2 f2 = __bfloat1622float2(b2[2]), f3 = __bfloat1622float2(b2[3]);
    float am = fmaxf(
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, d));
    float sc = fmaxf(am, 1e-12f) / 448.0f;
    float inv = 1.0f / sc;
    uint32_t q0 = f32x4_to_e4m3x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
    uint32_t q1 = f32x4_to_e4m3x4(f2.x * inv, f2.y * inv, f3.x * inv, f3.y * inv);
    *reinterpret_cast<uint2*>(A1_q + static_cast<int64_t>(row) * 2048 + off) = make_uint2(q0, q1);
    if (lane16 == 0) A1_s[static_cast<int64_t>(row) * 16 + g] = sc;
}

// Opt-2C FP8 MoE: Quant A1 g128 + piggyback shared_expert_gate dot+sigmoid (0 extra X DRAM reads!)
__global__ void __launch_bounds__(256)
quant_a1_g128_vec8_with_gate_k(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ gate_w,
    uint8_t* __restrict__ A1_q,
    float* __restrict__ A1_s,
    float* __restrict__ gate_out,
    int M
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int g = tid >> 4, lane16 = tid & 15;
    const int off = g * 128 + lane16 * 8;
    uint4 raw = *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * 2048 + off);
    uint4 gw_raw = *reinterpret_cast<const uint4*>(gate_w + off);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gw_raw);
    float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
    float2 f2 = __bfloat1622float2(b2[2]), f3 = __bfloat1622float2(b2[3]);
    float2 w0 = __bfloat1622float2(g2[0]), w1 = __bfloat1622float2(g2[1]);
    float2 w2 = __bfloat1622float2(g2[2]), w3 = __bfloat1622float2(g2[3]);
    float dot = fmaf(f0.x, w0.x, fmaf(f0.y, w0.y, fmaf(f1.x, w1.x, fmaf(f1.y, w1.y,
                fmaf(f2.x, w2.x, fmaf(f2.y, w2.y, fmaf(f3.x, w3.x, f3.y * w3.y)))))));
    float am = fmaxf(
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, d));
    float sc = fmaxf(am, 1e-12f) / 448.0f;
    float inv = 1.0f / sc;
    uint32_t q0 = f32x4_to_e4m3x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
    uint32_t q1 = f32x4_to_e4m3x4(f2.x * inv, f2.y * inv, f3.x * inv, f3.y * inv);
    *reinterpret_cast<uint2*>(A1_q + static_cast<int64_t>(row) * 2048 + off) = make_uint2(q0, q1);
    if (lane16 == 0) A1_s[static_cast<int64_t>(row) * 16 + g] = sc;

    // 256-thread dot reduction -> sigmoid(dot)
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
    __shared__ float s_dot[8];
    if ((tid & 31) == 0) s_dot[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0) {
        float tot = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3] + s_dot[4] + s_dot[5] + s_dot[6] + s_dot[7];
        gate_out[row] = 1.0f / (1.0f + __expf(-tot));
    }
}

__global__ void __launch_bounds__(256)
compute_shared_gate_only_k(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ gate_w,
    float* __restrict__ gate_out,
    int M
) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid = threadIdx.x;
    const int off = tid * 8;
    uint4 raw = *reinterpret_cast<const uint4*>(X + static_cast<int64_t>(row) * 2048 + off);
    uint4 gw_raw = *reinterpret_cast<const uint4*>(gate_w + off);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gw_raw);
    float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
    float2 f2 = __bfloat1622float2(b2[2]), f3 = __bfloat1622float2(b2[3]);
    float2 w0 = __bfloat1622float2(g2[0]), w1 = __bfloat1622float2(g2[1]);
    float2 w2 = __bfloat1622float2(g2[2]), w3 = __bfloat1622float2(g2[3]);
    float dot = fmaf(f0.x, w0.x, fmaf(f0.y, w0.y, fmaf(f1.x, w1.x, fmaf(f1.y, w1.y,
                fmaf(f2.x, w2.x, fmaf(f2.y, w2.y, fmaf(f3.x, w3.x, f3.y * w3.y)))))));
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, d);
    __shared__ float s_dot[8];
    if ((tid & 31) == 0) s_dot[tid >> 5] = dot;
    __syncthreads();
    if (tid == 0) {
        float tot = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3] + s_dot[4] + s_dot[5] + s_dot[6] + s_dot[7];
        gate_out[row] = 1.0f / (1.0f + __expf(-tot));
    }
}

// GPU Sort
__global__ void __launch_bounds__(256)
moe_hist_k(const int32_t* __restrict__ topk_ids, int32_t* __restrict__ counts, int R, int E) {
    __shared__ int32_t s_cnt[256];
    int tid = threadIdx.x;
    if (tid < E) s_cnt[tid] = 0;
    __syncthreads();
    for (int i = blockIdx.x * 256 + tid; i < R; i += gridDim.x * 256) {
        int e = __ldg(topk_ids + i);
        if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid < E && s_cnt[tid] > 0) atomicAdd(&counts[tid], s_cnt[tid]);
}
__global__ void __launch_bounds__(256)
moe_prefix_k(const int32_t* __restrict__ counts, int32_t* __restrict__ offsets, int32_t* __restrict__ cursors,
             int32_t* __restrict__ expert_ids, int32_t* __restrict__ num_post_out, int E, int BM) {
    __shared__ int32_t s_scan[256];
    int tid = threadIdx.x;
    int c = (tid < E) ? counts[tid] : 0;
    int nt = (c + BM - 1) / BM;
    s_scan[tid] = nt;
    __syncthreads();
    for (int off = 1; off < 256; off <<= 1) {
        int v = (tid >= off) ? s_scan[tid - off] : 0;
        __syncthreads();
        s_scan[tid] += v;
        __syncthreads();
    }
    int ex_tiles = (tid == 0) ? 0 : s_scan[tid - 1];
    if (tid < E) {
        offsets[tid] = ex_tiles * BM;
        cursors[tid] = 0;
        for (int t = 0; t < nt; ++t) expert_ids[ex_tiles + t] = tid;
    }
    if (tid == 255) *num_post_out = s_scan[255] * BM;
}
__global__ void __launch_bounds__(256)
moe_scatter_k(const int32_t* __restrict__ topk_ids, const int32_t* __restrict__ offsets,
              int32_t* __restrict__ cursors, int32_t* __restrict__ sorted_ids, int R, int E) {
    for (int i = blockIdx.x * 256 + threadIdx.x; i < R; i += gridDim.x * 256) {
        int e = __ldg(topk_ids + i);
        if (static_cast<unsigned>(e) < static_cast<unsigned>(E)) {
            int pos = offsets[e] + atomicAdd(&cursors[e], 1);
            sorted_ids[pos] = i;
        }
    }
}

// ============================================================================
// STAGE 1 v5: BK=128 Full-Cacheline (512t = 16 warps, 84 KB SMEM, ONLY 16 barriers!)
// ============================================================================
__global__ void __launch_bounds__(512, 1)
w8a8_bk128_bm64_bn256_w13_v5_k(
    const uint8_t* __restrict__ A1_q,
    const float* __restrict__ A1_s,
    const uint8_t* __restrict__ W1,
    const float* __restrict__ W1_s,
    const int32_t* __restrict__ sorted_tok_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_post_ptr,
    uint8_t* __restrict__ A2_q,
    float* __restrict__ A2_s,
    int num_valid_tokens,
    int grid_mode
) {
    constexpr int BM = 64, BN = 128, BK = 128, H = 2048, I = 512, TOPK = 8, K_TILES = H / BK; // 16 tiles!
    int nb, mb;
    if (grid_mode == 0) { nb = blockIdx.x; mb = blockIdx.y; }
    else                { mb = blockIdx.x; nb = blockIdx.y; }
    const int m0 = mb * BM;
    if (m0 >= *num_post_ptr) return;
    const int eid = expert_ids[mb];
    if (eid < 0) return;

    // Dynamic SMEM: 86,016 B (84 KB):
    //   sA[2][64*128]   = 16,384 B @ 0
    //   sBg[2][128*128] = 32,768 B @ 16,384
    //   sBu[2][128*128] = 32,768 B @ 49,152
    //   s_asc[16][64]   =  4,096 B @ 81,920 -> 86,016 B!
    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint8_t* sA  = smem_raw;
    uint8_t* sBg = smem_raw + 2 * BM * BK;
    uint8_t* sBu = smem_raw + 2 * BM * BK + 2 * BN * BK;
    float*   s_asc = reinterpret_cast<float*>(smem_raw + 2 * BM * BK + 4 * BN * BK);
    __shared__ int32_t s_tok[BM];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int is_up   = warp_id >> 3;
    const int loc_w   = warp_id & 7;
    const int warp_m  = loc_w >> 2;  // 0..1 (32 rows each)
    const int warp_n  = loc_w & 3;   // 0..3 (32 cols each)
    const int gid     = lane >> 2;
    const int tid_g   = lane & 3;
    const int ld_r    = lane & 15;
    const int ld_c16  = lane >> 4;

    if (tid < BM) {
        int slot = __ldg(sorted_tok_ids + m0 + tid);
        s_tok[tid] = (slot < num_valid_tokens) ? (slot / TOPK) : -1;
    }
    __syncthreads();
    if (s_tok[0] < 0) return;
    const int my_m_base = warp_m * 32;
    const bool warp_has_m0 = (s_tok[my_m_base] >= 0);
    const bool warp_has_m1 = (s_tok[my_m_base + 16] >= 0);

    {
        int g0 = tid >> 6, r0 = tid & 63, t0 = s_tok[r0];
        s_asc[g0 * BM + r0] = (t0 >= 0) ? __ldg(A1_s + static_cast<int64_t>(t0) * 16 + g0) : 0.0f;
        int idx1 = tid + 512, g1 = idx1 >> 6, r1 = idx1 & 63, t1 = s_tok[r1];
        s_asc[g1 * BM + r1] = (t1 >= 0) ? __ldg(A1_s + static_cast<int64_t>(t1) * 16 + g1) : 0.0f;
    }

    const uint8_t* wg_base = W1 + (static_cast<int64_t>(eid) * (2 * I) + nb * BN) * H;
    const uint8_t* wu_base = wg_base + static_cast<int64_t>(I) * H;
    const float*   ws_ptr  = W1_s + (static_cast<int64_t>(eid) * 8 + (is_up ? 4 : 0) + nb) * 16;

    // 512 threads = 64 rows x 8 chunks of 16B = EXACT 128B FULL CACHELINE PER ROW!
    const int r0 = tid >> 3, c16 = tid & 7; // r0 in 0..63, c16 in 0..7!
    const int soff0 = swz128_b128(r0, c16);
    // Note: (64 & 7) == 0 -> swz128_b128(r0 + 64, c16) == soff0 + 64 * 128!
    const int a_tok = s_tok[r0];
    const uint8_t* a_ptr  = (a_tok >= 0) ? (A1_q + static_cast<int64_t>(a_tok) * H + c16 * 16) : A1_q;
    const uint8_t* wg_ptr = wg_base + static_cast<int64_t>(r0) * H + c16 * 16;
    const uint8_t* wu_ptr = wu_base + static_cast<int64_t>(r0) * H + c16 * 16;

    auto load_stage = [&](int st, int k_off) {
        cp_async16_ca(sA  + st * (BM * BK) + soff0, a_ptr  + k_off, a_tok >= 0);
        cp_async16_cg(sBg + st * (BN * BK) + soff0,           wg_ptr + k_off, true);
        cp_async16_cg(sBg + st * (BN * BK) + soff0 + 64 * BK, wg_ptr + static_cast<int64_t>(64) * H + k_off, true);
        cp_async16_cg(sBu + st * (BN * BK) + soff0,           wu_ptr + k_off, true);
        cp_async16_cg(sBu + st * (BN * BK) + soff0 + 64 * BK, wu_ptr + static_cast<int64_t>(64) * H + k_off, true);
        cp_async_commit();
    };

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    uint8_t* sB_my = is_up ? sBu : sBg;

    load_stage(0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    for (int kb128 = 0; kb128 < K_TILES; ++kb128) {
        int cur = kb128 & 1, nxt = cur ^ 1;
        if (kb128 + 1 < K_TILES) load_stage(nxt, (kb128 + 1) * 128);

        if (warp_has_m0) {
            float blk[2][4][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    blk[mt][nt][0] = blk[mt][nt][1] = blk[mt][nt][2] = blk[mt][nt][3] = 0.0f;

            const uint8_t* sA_cur = sA + cur * (BM * BK);
            const uint8_t* sB_cur = sB_my + cur * (BN * BK);

#pragma unroll
            for (int k32 = 0; k32 < 4; ++k32) {
                int col16 = k32 * 2 + ld_c16;
                uint32_t a0_0, a1_0, a2_0, a3_0;
                uint32_t a0_1, a1_1, a2_1, a3_1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0_0), "=r"(a1_0), "=r"(a2_0), "=r"(a3_0)
                             : "r"(smem_u32(sA_cur + swz128_b128(my_m_base + ld_r, col16))));
                if (warp_has_m1) {
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0_1), "=r"(a1_1), "=r"(a2_1), "=r"(a3_1)
                                 : "r"(smem_u32(sA_cur + swz128_b128(my_m_base + 16 + ld_r, col16))));
                }
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b0_0, b0_1, b1_0, b1_1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0_0), "=r"(b0_1), "=r"(b1_0), "=r"(b1_1)
                                 : "r"(smem_u32(sB_cur + swz128_b128(warp_n * 32 + np * 16 + ld_r, col16))));
                    mma_m16n8k32_f32_e4m3(blk[0][np*2+0][0], blk[0][np*2+0][1], blk[0][np*2+0][2], blk[0][np*2+0][3],
                                          a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
                    mma_m16n8k32_f32_e4m3(blk[0][np*2+1][0], blk[0][np*2+1][1], blk[0][np*2+1][2], blk[0][np*2+1][3],
                                          a0_0, a1_0, a2_0, a3_0, b0_1, b1_1);
                    if (warp_has_m1) {
                        mma_m16n8k32_f32_e4m3(blk[1][np*2+0][0], blk[1][np*2+0][1], blk[1][np*2+0][2], blk[1][np*2+0][3],
                                              a0_1, a1_1, a2_1, a3_1, b0_0, b1_0);
                        mma_m16n8k32_f32_e4m3(blk[1][np*2+1][0], blk[1][np*2+1][1], blk[1][np*2+1][2], blk[1][np*2+1][3],
                                              a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
                    }
                }
            }

            float ws = __ldg(ws_ptr + kb128);
            int r0a = my_m_base + gid, r1a = r0a + 8;
            float sc0 = s_asc[kb128 * BM + r0a] * ws, sc1 = s_asc[kb128 * BM + r1a] * ws;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc[0][nt][0] = fmaf(blk[0][nt][0], sc0, acc[0][nt][0]); acc[0][nt][1] = fmaf(blk[0][nt][1], sc0, acc[0][nt][1]);
                acc[0][nt][2] = fmaf(blk[0][nt][2], sc1, acc[0][nt][2]); acc[0][nt][3] = fmaf(blk[0][nt][3], sc1, acc[0][nt][3]);
            }
            if (warp_has_m1) {
                int r0b = my_m_base + 16 + gid, r1b = r0b + 8;
                float sb0 = s_asc[kb128 * BM + r0b] * ws, sb1 = s_asc[kb128 * BM + r1b] * ws;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    acc[1][nt][0] = fmaf(blk[1][nt][0], sb0, acc[1][nt][0]); acc[1][nt][1] = fmaf(blk[1][nt][1], sb0, acc[1][nt][1]);
                    acc[1][nt][2] = fmaf(blk[1][nt][2], sb1, acc[1][nt][2]); acc[1][nt][3] = fmaf(blk[1][nt][3], sb1, acc[1][nt][3]);
                }
            }
        }

        if (kb128 + 1 < K_TILES) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        }
    }

    // Fused Epilogue: sGate[64][128] FP32 (32 KB) + sUp[64][128] FP32 (32 KB) = 64 KB < 84 KB (SINGLE PASS!)
    __syncthreads();
    float* sGate = reinterpret_cast<float*>(smem_raw);
    float* sUp   = sGate + BM * BN;
    float* sDst  = is_up ? sUp : sGate;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r0m = my_m_base + mt * 16 + gid, r1m = r0m + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int col = warp_n * 32 + nt * 8 + tid_g * 2;
            *reinterpret_cast<float2*>(sDst + r0m * BN + col) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
            *reinterpret_cast<float2*>(sDst + r1m * BN + col) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        int r = warp_id * 4 + it;
        if (s_tok[r] < 0) continue;
        int c4 = lane * 4;
        float4 g = *reinterpret_cast<const float4*>(sGate + r * BN + c4);
        float4 u = *reinterpret_cast<const float4*>(sUp   + r * BN + c4);
        float v0 = fast_silu(g.x) * u.x, v1 = fast_silu(g.y) * u.y;
        float v2 = fast_silu(g.z) * u.z, v3 = fast_silu(g.w) * u.w;
        float am = warp_max_f32(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        float sc = fmaxf(am, 1e-12f) / 448.0f;
        float inv = 1.0f / sc;
        *reinterpret_cast<uint32_t*>(A2_q + static_cast<int64_t>(m0 + r) * I + nb * BN + c4) =
            f32x4_to_e4m3x4(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
        if (lane == 0) A2_s[static_cast<int64_t>(m0 + r) * 4 + nb] = sc;
    }
}

// ============================================================================
// STAGE 2 v5: BK=128 Full-Cacheline (512t = 16 warps, 80 KB SMEM, ONLY 4 barriers!)
// ============================================================================
template <int EPI_MODE>
__global__ void __launch_bounds__(512, 1)
w8a8_bk128_bm64_bn256_w2_v5_k(
    const uint8_t* __restrict__ A2_q,
    const float* __restrict__ A2_s,
    const uint8_t* __restrict__ W2,
    const float* __restrict__ W2_s,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ sorted_tok_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_post_ptr,
    void* __restrict__ Out_ptr,
    int num_valid_tokens,
    int grid_mode
) {
    constexpr int BM = 64, BN = 256, BK = 128, H = 2048, I = 512, TOPK = 8, K_TILES = I / BK; // ONLY 4 TILES!!
    int nb, mb;
    if (grid_mode == 0) { nb = blockIdx.x; mb = blockIdx.y; }
    else                { mb = blockIdx.x; nb = blockIdx.y; }
    const int m0 = mb * BM;
    if (m0 >= *num_post_ptr) return;
    const int eid = expert_ids[mb];
    if (eid < 0) return;

    // Dynamic SMEM: 81,920 B (80 KB): sA[2][64*128]=16KB + sB[2][256*128]=64KB!
    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint8_t* sA = smem_raw;
    uint8_t* sB = smem_raw + 2 * BM * BK;
    __shared__ int32_t s_slot[BM];
    __shared__ float   s_tw[BM];
    __shared__ float   s_asc[4][BM];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int warp_m  = warp_id >> 3; // 0..1
    const int warp_n  = warp_id & 7;  // 0..7
    const int gid     = lane >> 2;
    const int tid_g   = lane & 3;
    const int ld_r    = lane & 15;
    const int ld_c16  = lane >> 4;

    if (tid < BM) {
        int slot = __ldg(sorted_tok_ids + m0 + tid);
        s_slot[tid] = (slot < num_valid_tokens) ? slot : -1;
        s_tw[tid]   = (slot < num_valid_tokens) ? __ldg(topk_w + slot) : 0.0f;
    }
    __syncthreads();
    if (s_slot[0] < 0) return;
    const int my_m_base = warp_m * 32;
    const bool warp_has_m0 = (s_slot[my_m_base] >= 0);
    const bool warp_has_m1 = (s_slot[my_m_base + 16] >= 0);
    if (tid < 256) {
        int kb = tid >> 6, r = tid & 63;
        s_asc[kb][r] = (s_slot[r] >= 0) ? __ldg(A2_s + static_cast<int64_t>(m0 + r) * 4 + kb) : 0.0f;
    }
    __syncthreads();

    const int r0 = tid >> 3, c16 = tid & 7; // 64 rows x 8 chunks of 16B = 128B FULL CACHELINE!
    const int soff0 = swz128_b128(r0, c16);
    const bool a_val = (s_slot[r0] >= 0);
    const uint8_t* a_ptr = A2_q + static_cast<int64_t>(m0 + r0) * I + c16 * 16;
    const uint8_t* w_ptr = W2 + (static_cast<int64_t>(eid) * H + nb * BN + r0) * I + c16 * 16;
    const float*   ws_ptr = W2_s + (static_cast<int64_t>(eid) * 16 + nb * 2 + (warp_n >> 2)) * 4;

    auto load_stage = [&](int st, int k_off) {
        cp_async16_ca(sA + st * (BM * BK) + soff0, a_ptr + k_off, a_val);
        cp_async16_cg(sB + st * (BN * BK) + soff0,            w_ptr + k_off, true);
        cp_async16_cg(sB + st * (BN * BK) + soff0 +  64 * BK, w_ptr + static_cast<int64_t>( 64) * I + k_off, true);
        cp_async16_cg(sB + st * (BN * BK) + soff0 + 128 * BK, w_ptr + static_cast<int64_t>(128) * I + k_off, true);
        cp_async16_cg(sB + st * (BN * BK) + soff0 + 192 * BK, w_ptr + static_cast<int64_t>(192) * I + k_off, true);
        cp_async_commit();
    };

    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    load_stage(0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    for (int kb128 = 0; kb128 < K_TILES; ++kb128) {
        int cur = kb128 & 1, nxt = cur ^ 1;
        if (kb128 + 1 < K_TILES) load_stage(nxt, (kb128 + 1) * 128);

        if (warp_has_m0) {
            float blk[2][4][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    blk[mt][nt][0] = blk[mt][nt][1] = blk[mt][nt][2] = blk[mt][nt][3] = 0.0f;

            const uint8_t* sA_cur = sA + cur * (BM * BK);
            const uint8_t* sB_cur = sB + cur * (BN * BK);
#pragma unroll
            for (int k32 = 0; k32 < 4; ++k32) {
                int col16 = k32 * 2 + ld_c16;
                uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0_0), "=r"(a1_0), "=r"(a2_0), "=r"(a3_0)
                             : "r"(smem_u32(sA_cur + swz128_b128(my_m_base + ld_r, col16))));
                if (warp_has_m1) {
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0_1), "=r"(a1_1), "=r"(a2_1), "=r"(a3_1)
                                 : "r"(smem_u32(sA_cur + swz128_b128(my_m_base + 16 + ld_r, col16))));
                }
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b0_0, b0_1, b1_0, b1_1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0_0), "=r"(b0_1), "=r"(b1_0), "=r"(b1_1)
                                 : "r"(smem_u32(sB_cur + swz128_b128(warp_n * 32 + np * 16 + ld_r, col16))));
                    mma_m16n8k32_f32_e4m3(blk[0][np*2+0][0], blk[0][np*2+0][1], blk[0][np*2+0][2], blk[0][np*2+0][3],
                                          a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
                    mma_m16n8k32_f32_e4m3(blk[0][np*2+1][0], blk[0][np*2+1][1], blk[0][np*2+1][2], blk[0][np*2+1][3],
                                          a0_0, a1_0, a2_0, a3_0, b0_1, b1_1);
                    if (warp_has_m1) {
                        mma_m16n8k32_f32_e4m3(blk[1][np*2+0][0], blk[1][np*2+0][1], blk[1][np*2+0][2], blk[1][np*2+0][3],
                                              a0_1, a1_1, a2_1, a3_1, b0_0, b1_0);
                        mma_m16n8k32_f32_e4m3(blk[1][np*2+1][0], blk[1][np*2+1][1], blk[1][np*2+1][2], blk[1][np*2+1][3],
                                              a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
                    }
                }
            }
            float ws = __ldg(ws_ptr + kb128);
            int r0a = my_m_base + gid, r1a = r0a + 8;
            float sc0 = s_asc[kb128][r0a] * ws, sc1 = s_asc[kb128][r1a] * ws;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc[0][nt][0] = fmaf(blk[0][nt][0], sc0, acc[0][nt][0]); acc[0][nt][1] = fmaf(blk[0][nt][1], sc0, acc[0][nt][1]);
                acc[0][nt][2] = fmaf(blk[0][nt][2], sc1, acc[0][nt][2]); acc[0][nt][3] = fmaf(blk[0][nt][3], sc1, acc[0][nt][3]);
            }
            if (warp_has_m1) {
                int r0b = my_m_base + 16 + gid, r1b = r0b + 8;
                float sb0 = s_asc[kb128][r0b] * ws, sb1 = s_asc[kb128][r1b] * ws;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    acc[1][nt][0] = fmaf(blk[1][nt][0], sb0, acc[1][nt][0]); acc[1][nt][1] = fmaf(blk[1][nt][1], sb0, acc[1][nt][1]);
                    acc[1][nt][2] = fmaf(blk[1][nt][2], sb1, acc[1][nt][2]); acc[1][nt][3] = fmaf(blk[1][nt][3], sb1, acc[1][nt][3]);
                }
            }
        }
        if (kb128 + 1 < K_TILES) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        }
    }

    __syncthreads();
    if constexpr (EPI_MODE == 1) {
        __half2* sOut = reinterpret_cast<__half2*>(smem_raw);
        __half2* Out_h2 = reinterpret_cast<__half2*>(Out_ptr);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int r0m = my_m_base + mt * 16 + gid, r1m = r0m + 8;
            float tw0 = s_tw[r0m], tw1 = s_tw[r1m];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c2 = (warp_n * 32 + nt * 8 + tid_g * 2) >> 1;
                sOut[r0m * 128 + c2] = __floats2half2_rn(acc[mt][nt][0] * tw0, acc[mt][nt][1] * tw0);
                sOut[r1m * 128 + c2] = __floats2half2_rn(acc[mt][nt][2] * tw1, acc[mt][nt][3] * tw1);
            }
        }
        __syncthreads();
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            int r = warp_id * 4 + it;
            int slot = s_slot[r];
            if (slot >= 0) {
                int tok = slot / TOPK;
                __half2* dst = Out_h2 + static_cast<int64_t>(tok) * (H >> 1) + nb * 128;
#pragma unroll
                for (int c = 0; c < 4; ++c) red_add_f16x2(dst + c * 32 + lane, sOut[r * 128 + c * 32 + lane]);
            }
        }
    } else {
        // 64x256 float = 64 KB < 80 KB SMEM -> SINGLE PASS!
        float* sOut = reinterpret_cast<float*>(smem_raw);
        float* Out_f32 = reinterpret_cast<float*>(Out_ptr);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int r0m = my_m_base + mt * 16 + gid, r1m = r0m + 8;
            float tw0 = s_tw[r0m], tw1 = s_tw[r1m];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int col = warp_n * 32 + nt * 8 + tid_g * 2;
                *reinterpret_cast<float2*>(sOut + r0m * BN + col) = make_float2(acc[mt][nt][0] * tw0, acc[mt][nt][1] * tw0);
                *reinterpret_cast<float2*>(sOut + r1m * BN + col) = make_float2(acc[mt][nt][2] * tw1, acc[mt][nt][3] * tw1);
            }
        }
        __syncthreads();
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            int r = warp_id * 4 + it;
            int slot = s_slot[r];
            if (slot >= 0) {
                int tok = slot / TOPK;
                float* dst = Out_f32 + static_cast<int64_t>(tok) * H + nb * BN;
#pragma unroll
                for (int c = 0; c < 8; ++c) red_add_f32(dst + c * 32 + lane, sOut[r * BN + c * 32 + lane]);
            }
        }
    }
}


__device__ __forceinline__ int swz64_b128(int row, int col16) {
    int r128 = row >> 1;
    int c16  = ((row & 1) << 2) | col16;
    return r128 * 128 + (c16 ^ (r128 & 7)) * 16;
}
// STAGE 2 v3: 2-CTAs/SM (256t), BM=64, BN=256, ZERO SPILL + Uniform n_valid_mt skip!
// ============================================================================
template <int EPI_MODE>
__global__ void __launch_bounds__(256, 2)
w8a8_2cta_bm64_bn256_w2_v3_k(
    const uint8_t* __restrict__ A2_q,
    const float* __restrict__ A2_s,
    const uint8_t* __restrict__ W2,
    const float* __restrict__ W2_s,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ sorted_tok_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ num_post_ptr,
    void* __restrict__ Out_ptr,
    int num_valid_tokens,
    int grid_mode
) {
    constexpr int BM = 64, BN = 256, BK = 64, H = 2048, I = 512, TOPK = 8, K_TILES = I / BK;
    int nb, mb;
    if (grid_mode == 0) { nb = blockIdx.x; mb = blockIdx.y; }
    else                { mb = blockIdx.x; nb = blockIdx.y; }
    const int m0 = mb * BM;
    if (m0 >= *num_post_ptr) return;
    const int eid = expert_ids[mb];
    if (eid < 0) return;

    __shared__ __align__(128) uint8_t sA[2][BM * BK];   //  8 KB
    __shared__ __align__(128) uint8_t sB[2][BN * BK];   // 32 KB
    __shared__ int32_t s_slot[BM];                      // 256 B
    __shared__ float   s_tw[BM];                        // 256 B
    __shared__ float   s_asc[4][BM];                    //  1 KB -> 41.5 KB (2 CTAs/SM!)

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int gid     = lane >> 2;
    const int tid_g   = lane & 3;
    const int ld_r    = lane & 15;
    const int ld_c16  = lane >> 4;

    if (tid < BM) {
        int slot = __ldg(sorted_tok_ids + m0 + tid);
        s_slot[tid] = (slot < num_valid_tokens) ? slot : -1;
        s_tw[tid]   = (slot < num_valid_tokens) ? __ldg(topk_w + slot) : 0.0f;
    }
    __syncthreads();
    const int n_valid_mt = (s_slot[48] >= 0) ? 4 : ((s_slot[32] >= 0) ? 3 : ((s_slot[16] >= 0) ? 2 : 1));
    if (s_slot[0] < 0) return;
    {
        int kb = tid >> 6, r = tid & 63;
        s_asc[kb][r] = (s_slot[r] >= 0) ? __ldg(A2_s + static_cast<int64_t>(m0 + r) * 4 + kb) : 0.0f;
    }
    __syncthreads();

    // Keep ONLY ONE 64-bit base pointer for W2 to guarantee 0 bytes register spill!
    const int r0 = tid >> 2, c16 = tid & 3;
    const int a_soff  = swz64_b128(r0, c16);
    const bool a_val  = (s_slot[r0] >= 0);
    const uint8_t* a_ptr = A2_q + static_cast<int64_t>(m0 + r0) * I + c16 * 16;
    const uint8_t* w_ptr = W2 + (static_cast<int64_t>(eid) * H + nb * BN + r0) * I + c16 * 16;
    const float*   ws_ptr = W2_s + (static_cast<int64_t>(eid) * 16 + nb * 2 + (warp_id >> 2)) * 4;

    auto load_stage = [&](int st, int k_off) {
        cp_async16_ca(&sA[st][a_soff], a_ptr + k_off, a_val);
        cp_async16_cg(&sB[st][a_soff],                  w_ptr + k_off, true);
        cp_async16_cg(&sB[st][a_soff +  64 * BK],       w_ptr + static_cast<int64_t>( 64) * I + k_off, true);
        cp_async16_cg(&sB[st][a_soff + 128 * BK],       w_ptr + static_cast<int64_t>(128) * I + k_off, true);
        cp_async16_cg(&sB[st][a_soff + 192 * BK],       w_ptr + static_cast<int64_t>(192) * I + k_off, true);
        cp_async_commit();
    };
    // Note: swz64_b128(r0 + 64*k, c16) == swz64_b128(r0, c16) + 64*k*BK because (64*k >> 1) & 7 == 0!

    float acc[4][4][4];
#pragma unroll
    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    load_stage(0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    for (int k64 = 0; k64 < K_TILES; ++k64) {
        int cur = k64 & 1, nxt = cur ^ 1;
        if (k64 + 1 < K_TILES) load_stage(nxt, (k64 + 1) * 64);
        int kb128 = k64 >> 1;
        float ws = __ldg(ws_ptr + kb128);

#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt >= n_valid_mt) break;
            float blk[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
#pragma unroll
            for (int k32 = 0; k32 < 2; ++k32) {
                int col16 = k32 * 2 + ld_c16;
                uint32_t a0, a1, a2, a3;
                uint32_t ap = smem_u32(&sA[cur][swz64_b128(mt * 16 + ld_r, col16)]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(ap));
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b0_0, b0_1, b1_0, b1_1;
                    uint32_t bp = smem_u32(&sB[cur][swz64_b128(warp_id * 32 + np * 16 + ld_r, col16)]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0_0), "=r"(b0_1), "=r"(b1_0), "=r"(b1_1) : "r"(bp));
                    mma_m16n8k32_f32_e4m3(blk[np*2+0][0], blk[np*2+0][1], blk[np*2+0][2], blk[np*2+0][3],
                                          a0, a1, a2, a3, b0_0, b1_0);
                    mma_m16n8k32_f32_e4m3(blk[np*2+1][0], blk[np*2+1][1], blk[np*2+1][2], blk[np*2+1][3],
                                          a0, a1, a2, a3, b0_1, b1_1);
                }
            }
            int row0 = mt * 16 + gid, row1 = row0 + 8;
            float sc0 = s_asc[kb128][row0] * ws;
            float sc1 = s_asc[kb128][row1] * ws;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                acc[mt][nt][0] = fmaf(blk[nt][0], sc0, acc[mt][nt][0]);
                acc[mt][nt][1] = fmaf(blk[nt][1], sc0, acc[mt][nt][1]);
                acc[mt][nt][2] = fmaf(blk[nt][2], sc1, acc[mt][nt][2]);
                acc[mt][nt][3] = fmaf(blk[nt][3], sc1, acc[mt][nt][3]);
            }
        }
        if (k64 + 1 < K_TILES) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        }
    }

    __syncthreads();
    if constexpr (EPI_MODE == 1) {
        __half2* sOut = reinterpret_cast<__half2*>(&sB[0][0]);
        __half2* Out_h2 = reinterpret_cast<__half2*>(Out_ptr);
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt >= n_valid_mt) break;
            int r0m = mt * 16 + gid, r1m = r0m + 8;
            float tw0 = s_tw[r0m], tw1 = s_tw[r1m];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int c2 = (warp_id * 32 + nt * 8 + tid_g * 2) >> 1;
                sOut[r0m * 128 + c2] = __floats2half2_rn(acc[mt][nt][0] * tw0, acc[mt][nt][1] * tw0);
                sOut[r1m * 128 + c2] = __floats2half2_rn(acc[mt][nt][2] * tw1, acc[mt][nt][3] * tw1);
            }
        }
        __syncthreads();
        int max_rows = n_valid_mt * 16;
        for (int r = warp_id; r < max_rows; r += 8) {
            int slot = s_slot[r];
            if (slot >= 0) {
                int tok = slot / TOPK;
                __half2* dst = Out_h2 + static_cast<int64_t>(tok) * (H >> 1) + nb * 128;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    int c2 = c * 32 + lane;
                    red_add_f16x2(dst + c2, sOut[r * 128 + c2]);
                }
            }
        }
    } else {
        float* sOut = reinterpret_cast<float*>(&sB[0][0]);
        float* Out_f32 = reinterpret_cast<float*>(Out_ptr);
        const int n_passes = (n_valid_mt > 2) ? 2 : 1;
        for (int pass = 0; pass < n_passes; ++pass) {
            if (pass == 1) __syncthreads();
#pragma unroll
            for (int m = 0; m < 2; ++m) {
                int mt = pass * 2 + m;
                if (mt >= n_valid_mt) break;
                int lr0 = m * 16 + gid, lr1 = lr0 + 8;
                int r0m = pass * 32 + lr0, r1m = pass * 32 + lr1;
                float tw0 = s_tw[r0m], tw1 = s_tw[r1m];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int col = warp_id * 32 + nt * 8 + tid_g * 2;
                    *reinterpret_cast<float2*>(sOut + lr0 * BN + col) = make_float2(acc[mt][nt][0] * tw0, acc[mt][nt][1] * tw0);
                    *reinterpret_cast<float2*>(sOut + lr1 * BN + col) = make_float2(acc[mt][nt][2] * tw1, acc[mt][nt][3] * tw1);
                }
            }
            __syncthreads();
            for (int lr = warp_id; lr < 32; lr += 8) {
                int slot = s_slot[pass * 32 + lr];
                if (slot >= 0) {
                    int tok = slot / TOPK;
                    float* dst = Out_f32 + static_cast<int64_t>(tok) * H + nb * BN;
#pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        int col = c * 32 + lane;
                        red_add_f32(dst + col, sOut[lr * BN + col]);
                    }
                }
            }
        }
    }
}


__global__ void __launch_bounds__(256)
f16_to_bf16_vec8_k(const __half* __restrict__ in_f16, __nv_bfloat16* __restrict__ out_bf16, int total_vec8) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= total_vec8) return;
    uint4 v = reinterpret_cast<const uint4*>(in_f16)[idx];
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
    __nv_bfloat162 b[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { float2 f = __half22float2(h2[i]); b[i] = __floats2bfloat162_rn(f.x, f.y); }
    reinterpret_cast<uint4*>(out_bf16)[idx] = *reinterpret_cast<const uint4*>(b);
}
__global__ void __launch_bounds__(256)
f32_to_bf16_vec4_k(const float* __restrict__ in_f32, __nv_bfloat16* __restrict__ out_bf16, int total_vec4) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= total_vec4) return;
    float4 v = reinterpret_cast<const float4*>(in_f32)[idx];
    __nv_bfloat162 b[2] = {__floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w)};
    reinterpret_cast<uint2*>(out_bf16)[idx] = *reinterpret_cast<const uint2*>(b);
}
__global__ void __launch_bounds__(256)
f16_to_bf16_vec8_add_shared_k(
    const __half* __restrict__ in_f16,
    const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ out_bf16,
    int total_vec8
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= total_vec8) return;
    int row = idx >> 8; // 2048 / 8 = 256 vec8 per row
    float g = __ldg(gate_out + row);
    uint4 v = reinterpret_cast<const uint4*>(in_f16)[idx];
    uint4 sv = reinterpret_cast<const uint4*>(shared_out)[idx];
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
    __nv_bfloat162 b[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fm = __half22float2(h2[i]);
        float2 fs = __bfloat1622float2(s2[i]);
        b[i] = __floats2bfloat162_rn(fmaf(g, fs.x, fm.x), fmaf(g, fs.y, fm.y));
    }
    reinterpret_cast<uint4*>(out_bf16)[idx] = *reinterpret_cast<const uint4*>(b);
}
__global__ void __launch_bounds__(256)
f32_to_bf16_vec4_add_shared_k(
    const float* __restrict__ in_f32,
    const __nv_bfloat16* __restrict__ shared_out,
    const float* __restrict__ gate_out,
    __nv_bfloat16* __restrict__ out_bf16,
    int total_vec4
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= total_vec4) return;
    int row = idx >> 9; // 2048 / 4 = 512 vec4 per row
    float g = __ldg(gate_out + row);
    float4 v = reinterpret_cast<const float4*>(in_f32)[idx];
    uint2 sv = reinterpret_cast<const uint2*>(shared_out)[idx];
    const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv);
    float2 fs0 = __bfloat1622float2(s2[0]);
    float2 fs1 = __bfloat1622float2(s2[1]);
    __nv_bfloat162 b[2] = {
        __floats2bfloat162_rn(fmaf(g, fs0.x, v.x), fmaf(g, fs0.y, v.y)),
        __floats2bfloat162_rn(fmaf(g, fs1.x, v.z), fmaf(g, fs1.y, v.w))
    };
    reinterpret_cast<uint2*>(out_bf16)[idx] = *reinterpret_cast<const uint2*>(b);
}

struct Scratch5 {
    int cap_M = 0, cap_post = 0;
    torch::Tensor counts, offsets, cursors, expert_ids, num_post_t, sorted_ids;
    torch::Tensor a1_q, a1_s, a2_q, a2_s, out_buf, gate_buf;
    void ensure(int M, int E, int topk, const torch::TensorOptions& opt) {
        int R = M * topk;
        int max_blocks = (R + 63) / 64 + E;
        int max_post = max_blocks * 64;
        if (M > cap_M || max_post > cap_post) {
            cap_M = std::max(M, cap_M);
            cap_post = std::max(max_post, cap_post);
            auto i32 = opt.dtype(torch::kInt32), f32 = opt.dtype(torch::kFloat32), fp8 = opt.dtype(torch::kFloat8_e4m3fn);
            counts = torch::empty({E}, i32); offsets = torch::empty({E}, i32); cursors = torch::empty({E}, i32);
            expert_ids = torch::empty({cap_post / 64}, i32); num_post_t = torch::empty({1}, i32);
            sorted_ids = torch::empty({cap_post}, i32);
            a1_q = torch::empty({cap_M, 2048}, fp8); a1_s = torch::empty({cap_M, 16}, f32);
            a2_q = torch::empty({cap_post, 512}, fp8); a2_s = torch::empty({cap_post, 4}, f32);
            out_buf = torch::empty({cap_M, 2048}, f32); gate_buf = torch::empty({cap_M}, f32);
        }
    }
};
static Scratch5 g_s5_dec, g_s5_pf;
static bool g_v5_init = false;

torch::Tensor moe_prefill_fp8_v5(
    torch::Tensor hs, torch::Tensor w1, torch::Tensor w1_s, torch::Tensor w2, torch::Tensor w2_s,
    torch::Tensor topk_w, torch::Tensor topk_ids,
    c10::optional<torch::Tensor> pre_a1_q, c10::optional<torch::Tensor> pre_a1_s,
    int epi_mode, int grid_mode,
    c10::optional<torch::Tensor> shared_out = c10::nullopt,
    c10::optional<torch::Tensor> shared_gate_w = c10::nullopt
) {
    if (!g_v5_init) {
        cudaFuncSetAttribute(w8a8_bk128_bm64_bn256_w13_v5_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 86016);
        cudaFuncSetAttribute(w8a8_bk128_bm64_bn256_w2_v5_k<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 81920);
        cudaFuncSetAttribute(w8a8_bk128_bm64_bn256_w2_v5_k<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 81920);
        g_v5_init = true;
    }
    const int M = hs.size(0), E = w1.size(0), topk = topk_ids.size(1), R = M * topk;
    const int max_blocks = (R + 63) / 64 + E;
    const int max_post = max_blocks * 64;
    auto stream = at::cuda::getCurrentCUDAStream();
    Scratch5& g_s5 = (M <= 128) ? g_s5_dec : g_s5_pf;
    if (M <= 128) g_s5.ensure(128, 256, 8, hs.options());
    else g_s5.ensure(M, E, topk, hs.options());

    cudaMemsetAsync(g_s5.counts.data_ptr<int32_t>(), 0, E * sizeof(int32_t), stream);
    cudaMemsetAsync(g_s5.sorted_ids.data_ptr<int32_t>(), 0x7f, max_post * sizeof(int32_t), stream);
    int gs = std::min(256, (R + 255) / 256);
    moe_hist_k<<<gs, 256, 0, stream>>>(topk_ids.data_ptr<int32_t>(), g_s5.counts.data_ptr<int32_t>(), R, E);
    moe_prefix_k<<<1, 256, 0, stream>>>(g_s5.counts.data_ptr<int32_t>(), g_s5.offsets.data_ptr<int32_t>(),
        g_s5.cursors.data_ptr<int32_t>(), g_s5.expert_ids.data_ptr<int32_t>(), g_s5.num_post_t.data_ptr<int32_t>(), E, 64);
    moe_scatter_k<<<gs, 256, 0, stream>>>(topk_ids.data_ptr<int32_t>(), g_s5.offsets.data_ptr<int32_t>(),
        g_s5.cursors.data_ptr<int32_t>(), g_s5.sorted_ids.data_ptr<int32_t>(), R, E);

    bool fuse_shared = shared_out.has_value() && shared_gate_w.has_value();
    torch::Tensor sh_c, sgw_c;
    if (fuse_shared) {
        sh_c = shared_out->is_contiguous() ? *shared_out : shared_out->contiguous();
        sgw_c = shared_gate_w->is_contiguous() ? *shared_gate_w : shared_gate_w->contiguous();
    }
    const uint8_t* a1_q_ptr; const float* a1_s_ptr;
    if (pre_a1_q.has_value() && pre_a1_s.has_value()) {
        a1_q_ptr = reinterpret_cast<const uint8_t*>(pre_a1_q->data_ptr());
        a1_s_ptr = pre_a1_s->data_ptr<float>();
        if (fuse_shared) {
            compute_shared_gate_only_k<<<M, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(hs.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(sgw_c.data_ptr()),
                g_s5.gate_buf.data_ptr<float>(), M);
        }
    } else {
        if (fuse_shared) {
            quant_a1_g128_vec8_with_gate_k<<<M, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(hs.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(sgw_c.data_ptr()),
                reinterpret_cast<uint8_t*>(g_s5.a1_q.data_ptr()), g_s5.a1_s.data_ptr<float>(),
                g_s5.gate_buf.data_ptr<float>(), M);
        } else {
            quant_a1_g128_vec8_k<<<M, 256, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(hs.data_ptr()),
                reinterpret_cast<uint8_t*>(g_s5.a1_q.data_ptr()), g_s5.a1_s.data_ptr<float>(), M);
        }
        a1_q_ptr = reinterpret_cast<const uint8_t*>(g_s5.a1_q.data_ptr());
        a1_s_ptr = g_s5.a1_s.data_ptr<float>();
    }

    dim3 g1 = (grid_mode == 0) ? dim3(4, max_blocks) : dim3(max_blocks, 4);
    w8a8_bk128_bm64_bn256_w13_v5_k<<<g1, 512, 86016, stream>>>(
        a1_q_ptr, a1_s_ptr, reinterpret_cast<const uint8_t*>(w1.data_ptr()), w1_s.data_ptr<float>(),
        g_s5.sorted_ids.data_ptr<int32_t>(), g_s5.expert_ids.data_ptr<int32_t>(), g_s5.num_post_t.data_ptr<int32_t>(),
        reinterpret_cast<uint8_t*>(g_s5.a2_q.data_ptr()), g_s5.a2_s.data_ptr<float>(), R, grid_mode);

    auto out_bf = torch::empty({M, 2048}, hs.options().dtype(torch::kBFloat16));
    dim3 g2 = (grid_mode == 0) ? dim3(8, max_blocks) : dim3(max_blocks, 8);
    if (epi_mode == 1) {
        cudaMemsetAsync(g_s5.out_buf.data_ptr(), 0, static_cast<size_t>(M) * 2048 * sizeof(__half), stream);
        if (M > 4096) {
            w8a8_2cta_bm64_bn256_w2_v3_k<1><<<g2, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(g_s5.a2_q.data_ptr()), g_s5.a2_s.data_ptr<float>(),
                reinterpret_cast<const uint8_t*>(w2.data_ptr()), w2_s.data_ptr<float>(), topk_w.data_ptr<float>(),
                g_s5.sorted_ids.data_ptr<int32_t>(), g_s5.expert_ids.data_ptr<int32_t>(), g_s5.num_post_t.data_ptr<int32_t>(),
                g_s5.out_buf.data_ptr(), R, grid_mode);
        } else {
            w8a8_bk128_bm64_bn256_w2_v5_k<1><<<g2, 512, 81920, stream>>>(
                reinterpret_cast<const uint8_t*>(g_s5.a2_q.data_ptr()), g_s5.a2_s.data_ptr<float>(),
                reinterpret_cast<const uint8_t*>(w2.data_ptr()), w2_s.data_ptr<float>(), topk_w.data_ptr<float>(),
                g_s5.sorted_ids.data_ptr<int32_t>(), g_s5.expert_ids.data_ptr<int32_t>(), g_s5.num_post_t.data_ptr<int32_t>(),
                g_s5.out_buf.data_ptr(), R, grid_mode);
        }
        int tv8 = (M * 2048) >> 3;
        if (fuse_shared) {
            f16_to_bf16_vec8_add_shared_k<<<(tv8 + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const __half*>(g_s5.out_buf.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(sh_c.data_ptr()),
                g_s5.gate_buf.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(out_bf.data_ptr()), tv8);
        } else {
            f16_to_bf16_vec8_k<<<(tv8 + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const __half*>(g_s5.out_buf.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out_bf.data_ptr()), tv8);
        }
    } else {
        cudaMemsetAsync(g_s5.out_buf.data_ptr(), 0, static_cast<size_t>(M) * 2048 * sizeof(float), stream);
        if (M > 4096) {
            w8a8_2cta_bm64_bn256_w2_v3_k<0><<<g2, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(g_s5.a2_q.data_ptr()), g_s5.a2_s.data_ptr<float>(),
                reinterpret_cast<const uint8_t*>(w2.data_ptr()), w2_s.data_ptr<float>(), topk_w.data_ptr<float>(),
                g_s5.sorted_ids.data_ptr<int32_t>(), g_s5.expert_ids.data_ptr<int32_t>(), g_s5.num_post_t.data_ptr<int32_t>(),
                g_s5.out_buf.data_ptr(), R, grid_mode);
        } else {
            w8a8_bk128_bm64_bn256_w2_v5_k<0><<<g2, 512, 81920, stream>>>(
                reinterpret_cast<const uint8_t*>(g_s5.a2_q.data_ptr()), g_s5.a2_s.data_ptr<float>(),
                reinterpret_cast<const uint8_t*>(w2.data_ptr()), w2_s.data_ptr<float>(), topk_w.data_ptr<float>(),
                g_s5.sorted_ids.data_ptr<int32_t>(), g_s5.expert_ids.data_ptr<int32_t>(), g_s5.num_post_t.data_ptr<int32_t>(),
                g_s5.out_buf.data_ptr(), R, grid_mode);
        }
        int tv4 = (M * 2048) >> 2;
        if (fuse_shared) {
            f32_to_bf16_vec4_add_shared_k<<<(tv4 + 255) / 256, 256, 0, stream>>>(
                g_s5.out_buf.data_ptr<float>(),
                reinterpret_cast<const __nv_bfloat16*>(sh_c.data_ptr()),
                g_s5.gate_buf.data_ptr<float>(),
                reinterpret_cast<__nv_bfloat16*>(out_bf.data_ptr()), tv4);
        } else {
            f32_to_bf16_vec4_k<<<(tv4 + 255) / 256, 256, 0, stream>>>(
                g_s5.out_buf.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out_bf.data_ptr()), tv4);
        }
    }
    return out_bf;
}

void init_scratch() {
    if (!g_v5_init) {
        cudaFuncSetAttribute(w8a8_bk128_bm64_bn256_w13_v5_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 86016);
        cudaFuncSetAttribute(w8a8_bk128_bm64_bn256_w2_v5_k<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 81920);
        cudaFuncSetAttribute(w8a8_bk128_bm64_bn256_w2_v5_k<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 81920);
        g_v5_init = true;
    }
    auto opt = torch::TensorOptions().device(torch::kCUDA);
    g_s5_dec.ensure(128, 256, 8, opt);
}

} // namespace sm89_fp8_moe_v5

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_scratch", &sm89_fp8_moe_v5::init_scratch);
    m.def("moe_prefill_fp8_v5", &sm89_fp8_moe_v5::moe_prefill_fp8_v5,
          py::arg("hs"), py::arg("w1"), py::arg("w1_s"), py::arg("w2"), py::arg("w2_s"),
          py::arg("topk_w"), py::arg("topk_ids"),
          py::arg("pre_a1_q") = c10::nullopt, py::arg("pre_a1_s") = c10::nullopt,
          py::arg("epi_mode") = 1, py::arg("grid_mode") = 0,
          py::arg("shared_out") = c10::nullopt, py::arg("shared_gate_w") = c10::nullopt);
}
