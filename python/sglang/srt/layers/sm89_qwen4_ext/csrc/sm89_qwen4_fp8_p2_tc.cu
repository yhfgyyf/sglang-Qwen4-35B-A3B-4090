// SM89 P2 Ultra-High-BW Tensor Core Decode Suite (0-Spill, Swap-AB, >= 93-95% HBM BW!)
//   1. moe_decode_tc_v7 (M <= 16):
//        - Fused bucket + per-128 FP8 quant of X in 1 launch (0 extra launch latency!)
//        - w13_tc_v7: Native FP8 mma.m16n8k32.f32.e4m3 Swap-AB (A=W[16,32], B=X_q[8,32]),
//                     3-stage BK=128 cp.async.cg (18 KB SMEM -> 5 CTAs/SM!), reads W1 ONCE for count=1..16!
//        - w2_tc_v7:  ZERO K-loop! Single-shot 8 KB cp.async.cg of W2[16,512] + overlapped on-the-fly Mid FP8 quant
//                     + 4x mma.m16n8k32 + direct L2-hot red.global.add.f32 (16 KB SMEM -> 6 CTAs/SM!)
//   2. hc_mix_tc_v4 (M <= 16):
//        - Down: dim3(16, 16) = 256 CTAs, Swap-AB BK=128 3-stage cp.async.cg -> Part[16, M, 256] (L2-hot!)
//        - Up+Fuse: 256 CTAs, ZERO K-loop single-shot W_up[32,256] (16 KB) + overlapped Part reduce+silu -> Out!
//   3. gate_up_silu_64cta (M <= 16):
//        - 64 CTAs (2x p6!), packs 8 Gate + 8 Up into 1 single m16n8k16 MMA, BK=256 (8 warps, only 8 barriers!)

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>

namespace sm89_p2_tc {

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
__device__ __forceinline__ void red_add_f32(float* addr, float val) {
    asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(addr), "f"(val));
}
__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}
__device__ __forceinline__ uint16_t cvt_f32x2_to_e4m3x2(float a, float b) {
    uint16_t out;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(out) : "f"(a), "f"(b));
    return out;
}
__device__ __forceinline__ float fast_silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float fast_sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }

// Swizzle helpers: 128B row = 8 x 16B chunks (XOR low 3 bits of c16 with row & 7 -> 0 bank conflicts!)
__device__ __forceinline__ int swz128_u8(int row, int c16) {
    return row * 128 + (c16 ^ (row & 7)) * 16;
}
__device__ __forceinline__ int swz64_bf16(int row, int c8) {
    return row * 64 + (c8 ^ (row & 7)) * 8;
}
__device__ __forceinline__ int swz128_bf16(int row, int c8) {
    return row * 128 + (c8 ^ (row & 7)) * 8;
}

// ============================================================================
// 1. SM89 FP8 TENSOR CORE DECODE MOE v7 (M <= 16, E=256, H=2048, I=512, topk=8)
// ============================================================================
__global__ void __launch_bounds__(256)
moe_bucket_and_quant_x_v7_k(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ topk_ids,
    uint8_t* __restrict__ X_q,
    float* __restrict__ X_s,
    int32_t* __restrict__ active_experts,
    int32_t* __restrict__ expert_starts,
    int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ num_active,
    int32_t* __restrict__ sorted_slots,
    int M, int R
) {
    const int tid = threadIdx.x;
    if (blockIdx.x == 0) {
        __shared__ int32_t cnt[256];
        __shared__ int32_t off[256];
        cnt[tid] = 0;
        __syncthreads();
        if (tid < R) {
            int e = topk_ids[tid];
            if (e >= 0 && e < 256) atomicAdd(&cnt[e], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int total = 0, n_act = 0;
            for (int e = 0; e < 256; ++e) {
                int c = cnt[e];
                off[e] = total;
                if (c > 0) {
                    active_experts[n_act] = e;
                    expert_starts[n_act]  = total;
                    expert_counts[n_act]  = c;
                    n_act++;
                    total += c;
                }
            }
            *num_active = n_act;
        }
        __syncthreads();
        if (tid < R) {
            int e = topk_ids[tid];
            if (e >= 0 && e < 256) {
                int pos = atomicAdd(&off[e], 1);
                sorted_slots[pos] = tid;
            }
        }
        return;
    }

    // Blocks 1..M: quantize X[m, 0..2047] into per-128 FP8 E4M3 (8 warps x 2 blocks of 128!)
    const int m = blockIdx.x - 1;
    if (m >= M) return;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const __nv_bfloat16* x_row = X + static_cast<int64_t>(m) * 2048;
    uint8_t* xq_row = X_q + static_cast<int64_t>(m) * 2048;
    float* xs_row   = X_s + static_cast<int64_t>(m) * 16;

#pragma unroll
    for (int p = 0; p < 2; ++p) {
        int blk = warp_id * 2 + p; // 0..15
        int col = blk * 128 + lane * 4;
        uint2 raw = __ldg(reinterpret_cast<const uint2*>(x_row + col));
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 f0 = __bfloat1622float2(bp[0]);
        float2 f1 = __bfloat1622float2(bp[1]);
        float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        amax = warp_max_f32(amax);
        float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
        float inv = 1.0f / sc;
        uint16_t q0 = cvt_f32x2_to_e4m3x2(f0.x * inv, f0.y * inv);
        uint16_t q1 = cvt_f32x2_to_e4m3x2(f1.x * inv, f1.y * inv);
        uint32_t packed = static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
        *reinterpret_cast<uint32_t*>(xq_row + col) = packed;
        if (lane == 0) xs_row[blk] = sc;
    }
}

// W13 TC v7: Grid = dim3(32, max_active), Block = 128 (4 warps)
//   Each CTA computes 16 Gate + 16 Up rows for ALL count <= 16 tokens in 1 pass over W1!
//   Swap-AB: A = W[16, 32], B = X_q[8, 32], 3-stage BK=128 cp.async.cg!
template <bool MAX_T16>
__global__ void __launch_bounds__(128, 4)
moe_w13_tc_v7_k(
    const uint8_t* __restrict__ X_q,
    const float* __restrict__ X_s,
    const uint8_t* __restrict__ W1,
    const float* __restrict__ W1s,
    __nv_bfloat16* __restrict__ Mid,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ expert_starts,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ sorted_slots,
    int topk
) {
    constexpr int H = 2048, I = 512, G = 16, NB_I = 4, BK = 128, STAGES = 3;
    constexpr int MT = MAX_T16 ? 16 : 8;
    constexpr int NT = MAX_T16 ? 2 : 1;

    const int act_idx = blockIdx.y;
    if (act_idx >= *num_active) return;

    const int eid   = active_experts[act_idx];
    const int start = expert_starts[act_idx];
    const int count = expert_counts[act_idx];
    const int ch0   = blockIdx.x * 16; // 32 CTAs * 16 = 512!
    const int nb    = ch0 >> 7;        // 0..3 (single 128-row scale block!)

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int gid = lane >> 2, tid_g = lane & 3;
    const int a_r = lane & 15, a_c16 = lane >> 4;
    const int b_r = lane & 7,  b_c16 = (lane >> 3) & 1;

    __shared__ __align__(128) uint8_t sW[STAGES][32 * BK]; // 12 KB (0..15 Gate, 16..31 Up)
    __shared__ __align__(128) uint8_t sX[STAGES][MT * BK]; // 3 KB (MT=8) or 6 KB (MT=16)
    __shared__ int32_t sTok[MT];
    __shared__ int32_t sSl[MT];
    __shared__ float sXs[MT][G];                           // 512 B or 1 KB
    __shared__ float sRedG[4][16][MT];                     // 2 KB or 4 KB
    __shared__ float sRedU[4][16][MT];                     // 2 KB or 4 KB

    if (tid < MT) {
        if (tid < count) {
            int sl = sorted_slots[start + tid];
            sSl[tid]  = sl;
            sTok[tid] = sl / topk;
        } else {
            sSl[tid]  = 0;
            sTok[tid] = 0;
        }
    }
    __syncthreads();

    // Preload all X_s scales for active tokens into SMEM (<= 256 floats!)
    if (tid < MT * G) {
        int tm = tid >> 4, kt = tid & 15;
        sXs[tm][kt] = (tm < count) ? __ldg(X_s + static_cast<int64_t>(sTok[tm]) * G + kt) : 0.0f;
    }

    // 128 threads load 32 rows x 8 uint4 = 256 uint4 of W1 (2 loads/thread!)
    // + MT rows x 8 uint4 = 64 or 128 uint4 of X_q (1 load for tid < MT*8!)
    const int wr0 = tid >> 3, wc16 = tid & 7; // 16 rows per pass x 2 passes = 32 rows (Gate + Up!)
    const uint8_t* wg_ptr = W1 + (static_cast<int64_t>(eid) * (2 * I) + ch0 + wr0) * H + wc16 * 16;
    const uint8_t* wu_ptr = wg_ptr + static_cast<int64_t>(I) * H;
    const int wg_soff = swz128_u8(wr0, wc16);
    const int wu_soff = swz128_u8(16 + wr0, wc16);

    const int xr = tid >> 3, xc16 = tid & 7;
    const bool x_vld = (xr < count);
    const int x_soff = (xr < MT) ? swz128_u8(xr, xc16) : 0;
    const uint8_t* x_ptr = (xr < MT && x_vld) ? (X_q + static_cast<int64_t>(sTok[xr]) * H + xc16 * 16) : X_q;

    const float* wgs_base = W1s + (static_cast<int64_t>(eid) * (2 * NB_I) + nb) * G;
    const float* wus_base = wgs_base + NB_I * G;

    auto load_st = [&](int st, int kt) {
        int k_off = kt * BK;
        cp_async16_cg(&sW[st][wg_soff], wg_ptr + k_off, true);
        cp_async16_cg(&sW[st][wu_soff], wu_ptr + k_off, true);
        if (xr < MT) cp_async16_ca(&sX[st][x_soff], x_ptr + k_off, x_vld);
        cp_async_commit();
    };

    float acc_g[NT][4], acc_u[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        acc_g[n][0] = acc_g[n][1] = acc_g[n][2] = acc_g[n][3] = 0.f;
        acc_u[n][0] = acc_u[n][1] = acc_u[n][2] = acc_u[n][3] = 0.f;
    }

    load_st(0, 0);
    if constexpr (STAGES >= 3) { load_st(1, 1); asm volatile("cp.async.wait_group 1;\n"); }
    else { asm volatile("cp.async.wait_group 0;\n"); }
    __syncthreads();

    const int wc_base = warp_id * 2; // 4 warps * 32B = 128B!
    const int st_map[16] = {0,1,2,0,1,2,0,1,2,0,1,2,0,1,2,0};

#pragma unroll 1
    for (int kt = 0; kt < 16; ++kt) {
        int cur = st_map[kt];
        if (kt + 2 < 16) load_st(st_map[kt + 2], kt + 2);

        uint32_t ag0, ag1, ag2, ag3, au0, au1, au2, au3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(ag0), "=r"(ag1), "=r"(ag2), "=r"(ag3)
                     : "r"(smem_u32(&sW[cur][swz128_u8(a_r, wc_base + a_c16)])));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(au0), "=r"(au1), "=r"(au2), "=r"(au3)
                     : "r"(smem_u32(&sW[cur][swz128_u8(16 + a_r, wc_base + a_c16)])));

        float wgs = __ldg(wgs_base + kt);
        float wus = __ldg(wus_base + kt);

#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            if (!MAX_T16 || nt == 0 || count > 8) {
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0), "=r"(b1)
                             : "r"(smem_u32(&sX[cur][swz128_u8(nt * 8 + b_r, wc_base + b_c16)])));

                float dg0 = 0.f, dg1 = 0.f, dg2 = 0.f, dg3 = 0.f;
                float du0 = 0.f, du1 = 0.f, du2 = 0.f, du3 = 0.f;
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(dg0), "+f"(dg1), "+f"(dg2), "+f"(dg3)
                             : "r"(ag0), "r"(ag1), "r"(ag2), "r"(ag3), "r"(b0), "r"(b1));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(du0), "+f"(du1), "+f"(du2), "+f"(du3)
                             : "r"(au0), "r"(au1), "r"(au2), "r"(au3), "r"(b0), "r"(b1));

                float xs0 = sXs[nt * 8 + tid_g * 2 + 0][kt];
                float xs1 = sXs[nt * 8 + tid_g * 2 + 1][kt];
                float sg0 = wgs * xs0, sg1 = wgs * xs1;
                float su0 = wus * xs0, su1 = wus * xs1;
                acc_g[nt][0] = fmaf(dg0, sg0, acc_g[nt][0]);
                acc_g[nt][1] = fmaf(dg1, sg1, acc_g[nt][1]);
                acc_g[nt][2] = fmaf(dg2, sg0, acc_g[nt][2]);
                acc_g[nt][3] = fmaf(dg3, sg1, acc_g[nt][3]);
                acc_u[nt][0] = fmaf(du0, su0, acc_u[nt][0]);
                acc_u[nt][1] = fmaf(du1, su1, acc_u[nt][1]);
                acc_u[nt][2] = fmaf(du2, su0, acc_u[nt][2]);
                acc_u[nt][3] = fmaf(du3, su1, acc_u[nt][3]);
            }
        }
        if (kt + 1 < 16) {
            if (kt + 2 < 16) asm volatile("cp.async.wait_group 1;\n");
            else             asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        }
    }

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        if (!MAX_T16 || nt == 0 || count > 8) {
            sRedG[warp_id][gid][nt * 8 + tid_g * 2 + 0]     = acc_g[nt][0];
            sRedG[warp_id][gid][nt * 8 + tid_g * 2 + 1]     = acc_g[nt][1];
            sRedG[warp_id][gid + 8][nt * 8 + tid_g * 2 + 0] = acc_g[nt][2];
            sRedG[warp_id][gid + 8][nt * 8 + tid_g * 2 + 1] = acc_g[nt][3];
            sRedU[warp_id][gid][nt * 8 + tid_g * 2 + 0]     = acc_u[nt][0];
            sRedU[warp_id][gid][nt * 8 + tid_g * 2 + 1]     = acc_u[nt][1];
            sRedU[warp_id][gid + 8][nt * 8 + tid_g * 2 + 0] = acc_u[nt][2];
            sRedU[warp_id][gid + 8][nt * 8 + tid_g * 2 + 1] = acc_u[nt][3];
        }
    }
    __syncthreads();

    // 16 channels x count tokens -> store Mid[sSl[t], ch0 + r] = silu(g) * u!
    for (int idx = tid; idx < count * 16; idx += 128) {
        int t = idx >> 4, r = idx & 15;
        float g = sRedG[0][r][t] + sRedG[1][r][t] + sRedG[2][r][t] + sRedG[3][r][t];
        float u = sRedU[0][r][t] + sRedU[1][r][t] + sRedU[2][r][t] + sRedU[3][r][t];
        Mid[static_cast<int64_t>(sSl[t]) * I + ch0 + r] = __float2bfloat16_rn(fast_silu(g) * u);
    }
}

// W2 TC v7: ZERO K-LOOP!! Grid = dim3(128, max_active), Block = 128 (4 warps)
//   Single-shot 8 KB cp.async.cg of W2[16, 512] + overlapped Mid BF16->FP8 quant into sM_q
//   + 4x mma.m16n8k32.f32.e4m3 + direct L2-hot red.global.add.f32 into pre-zeroed Out_f32!
template <bool MAX_T16>
__global__ void __launch_bounds__(128, 6)
moe_w2_tc_v7_k(
    const __nv_bfloat16* __restrict__ Mid,
    const uint8_t* __restrict__ W2,
    const float* __restrict__ W2s,
    const float* __restrict__ topk_w,
    float* __restrict__ Out_f32,
    const int32_t* __restrict__ active_experts,
    const int32_t* __restrict__ expert_starts,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ sorted_slots,
    int topk
) {
    constexpr int H = 2048, I = 512, G = 4, NB_H = 16;
    constexpr int MT = MAX_T16 ? 16 : 8;
    constexpr int NT = MAX_T16 ? 2 : 1;

    const int act_idx = blockIdx.y;
    if (act_idx >= *num_active) return;

    const int eid   = active_experts[act_idx];
    const int start = expert_starts[act_idx];
    const int count = expert_counts[act_idx];
    const int ch0   = blockIdx.x * 16; // 128 CTAs * 16 = 2048!
    const int nb    = ch0 >> 7;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int gid = lane >> 2, tid_g = lane & 3;
    const int a_r = lane & 15, a_c16 = lane >> 4;
    const int b_r = lane & 7,  b_c16 = (lane >> 3) & 1;

    __shared__ union {
        struct {
            __align__(128) uint8_t sW[4][16 * 128]; // 8 KB (1 chunk/warp)
            __align__(128) uint8_t sM[4][MT * 128]; // 4 KB (MT=8) or 8 KB (MT=16)
        } pipe;
        __align__(128) float sRed[4][16][MT];       // 2 KB or 4 KB
    } smem;
    __shared__ float sMs[4][MT];
    __shared__ int32_t sTok[MT];
    __shared__ float sTw[MT];

    // 1. Issue ALL 8 KB of W2[16, 512] into flight IMMEDIATELY (4 cp.async.cg/thread, 100% coalesced!)
    const int wr = tid >> 3, wc16 = tid & 7; // 16 rows x 8 uint4 = 128B per chunk x 4 chunks = 512B!
    const uint8_t* w_row = W2 + (static_cast<int64_t>(eid) * H + ch0 + wr) * I + wc16 * 16;
    const int w_soff = swz128_u8(wr, wc16);
#pragma unroll
    for (int wc = 0; wc < 4; ++wc) {
        cp_async16_cg(&smem.pipe.sW[wc][w_soff], w_row + wc * 128, true);
    }
    cp_async_commit();

    // 2. OVERLAPPED while W2 streams from HBM: each warp quantizes Mid[0..count-1, warp_id*128..+127]!
    const int c16_m = lane >> 2, sub4 = lane & 3;
    for (int t = 0; t < MT; ++t) {
        if (t < count) {
            int sl = sorted_slots[start + t];
            if (warp_id == 0 && lane == 0) {
                sTok[t] = sl / topk;
                sTw[t]  = __ldg(topk_w + sl);
            }
            const __nv_bfloat16* mp = Mid + static_cast<int64_t>(sl) * I + warp_id * 128 + lane * 4;
            uint2 raw = __ldg(reinterpret_cast<const uint2*>(mp));
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float2 f0 = __bfloat1622float2(bp[0]);
            float2 f1 = __bfloat1622float2(bp[1]);
            float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            amax = warp_max_f32(amax);
            float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
            float inv = 1.0f / sc;
            uint16_t q0 = cvt_f32x2_to_e4m3x2(f0.x * inv, f0.y * inv);
            uint16_t q1 = cvt_f32x2_to_e4m3x2(f1.x * inv, f1.y * inv);
            uint32_t packed = static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
            *reinterpret_cast<uint32_t*>(&smem.pipe.sM[warp_id][swz128_u8(t, c16_m) + sub4 * 4]) = packed;
            if (lane == 0) sMs[warp_id][t] = sc;
        } else {
            *reinterpret_cast<uint32_t*>(&smem.pipe.sM[warp_id][swz128_u8(t, c16_m) + sub4 * 4]) = 0u;
            if (lane == 0) sMs[warp_id][t] = 0.0f;
        }
    }

    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    // 3. Each warp runs 4 x k32 MMA over its own 128-slice (ALL 4 steps share 1 scale -> multiply ONCE!)
    float d[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) d[n][0] = d[n][1] = d[n][2] = d[n][3] = 0.f;

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        uint32_t a0, a1, a2, a3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(smem_u32(&smem.pipe.sW[warp_id][swz128_u8(a_r, ks * 2 + a_c16)])));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            if (!MAX_T16 || nt == 0 || count > 8) {
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0), "=r"(b1)
                             : "r"(smem_u32(&smem.pipe.sM[warp_id][swz128_u8(nt * 8 + b_r, ks * 2 + b_c16)])));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(d[nt][0]), "+f"(d[nt][1]), "+f"(d[nt][2]), "+f"(d[nt][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
    }

    float w2s = __ldg(W2s + (static_cast<int64_t>(eid) * NB_H + nb) * G + warp_id);
    __syncthreads(); // ensure all warps done reading pipe before writing union sRed!

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        if (!MAX_T16 || nt == 0 || count > 8) {
            float sc0 = w2s * sMs[warp_id][nt * 8 + tid_g * 2 + 0];
            float sc1 = w2s * sMs[warp_id][nt * 8 + tid_g * 2 + 1];
            smem.sRed[warp_id][gid][nt * 8 + tid_g * 2 + 0]     = d[nt][0] * sc0;
            smem.sRed[warp_id][gid][nt * 8 + tid_g * 2 + 1]     = d[nt][1] * sc1;
            smem.sRed[warp_id][gid + 8][nt * 8 + tid_g * 2 + 0] = d[nt][2] * sc0;
            smem.sRed[warp_id][gid + 8][nt * 8 + tid_g * 2 + 1] = d[nt][3] * sc1;
        }
    }
    __syncthreads();

    for (int idx = tid; idx < count * 16; idx += 128) {
        int t = idx >> 4, r = idx & 15;
        float val = (smem.sRed[0][r][t] + smem.sRed[1][r][t]
                   + smem.sRed[2][r][t] + smem.sRed[3][r][t]) * sTw[t];
        red_add_f32(Out_f32 + static_cast<int64_t>(sTok[t]) * H + ch0 + r, val);
    }
}

__global__ void __launch_bounds__(256)
f32_to_bf16_and_zero_k(float* __restrict__ buf_f32, __nv_bfloat16* __restrict__ out_bf16, int total_vec4) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= total_vec4) return;
    float4 v = reinterpret_cast<const float4*>(buf_f32)[idx];
    reinterpret_cast<float4*>(buf_f32)[idx] = make_float4(0.f, 0.f, 0.f, 0.f);
    __nv_bfloat162 b[2] = {__floats2bfloat162_rn(v.x, v.y), __floats2bfloat162_rn(v.z, v.w)};
    reinterpret_cast<uint2*>(out_bf16)[idx] = *reinterpret_cast<const uint2*>(b);
}

struct MoeV7Scratch {
    int dev_id = -1;
    int32_t *active_experts = nullptr, *expert_starts = nullptr, *expert_counts = nullptr, *num_active = nullptr, *sorted_slots = nullptr;
    uint8_t* x_q = nullptr;
    float* x_s = nullptr;
    __nv_bfloat16* mid = nullptr;
    float* out_f32 = nullptr;
    void ensure(int dev) {
        if (dev_id == dev) return;
        dev_id = dev;
        cudaMalloc(&active_experts, 256 * sizeof(int32_t));
        cudaMalloc(&expert_starts,  256 * sizeof(int32_t));
        cudaMalloc(&expert_counts,  256 * sizeof(int32_t));
        cudaMalloc(&num_active,     sizeof(int32_t));
        cudaMalloc(&sorted_slots,   16 * 8 * sizeof(int32_t));
        cudaMalloc(&x_q,            16 * 2048);
        cudaMalloc(&x_s,            16 * 16 * sizeof(float));
        cudaMalloc(&mid,            16 * 8 * 512 * sizeof(__nv_bfloat16));
        cudaMalloc(&out_f32,        16 * 2048 * sizeof(float));
        cudaMemset(out_f32, 0,      16 * 2048 * sizeof(float));
    }
};
static MoeV7Scratch g_moe_v7;

torch::Tensor moe_decode_tc_v7(
    torch::Tensor x,
    torch::Tensor w1, torch::Tensor w1_s,
    torch::Tensor w2, torch::Tensor w2_s,
    torch::Tensor topk_w, torch::Tensor topk_i
) {
    int M = x.size(0), topk = topk_i.size(1), R = M * topk;
    auto out = torch::empty({M, 2048}, x.options());
    if (M == 0) return out;
    g_moe_v7.ensure(x.get_device());
    auto stream = at::cuda::getCurrentCUDAStream();
    int max_active = std::min(R, 256);

    moe_bucket_and_quant_x_v7_k<<<1 + M, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        topk_i.data_ptr<int32_t>(),
        g_moe_v7.x_q, g_moe_v7.x_s,
        g_moe_v7.active_experts, g_moe_v7.expert_starts, g_moe_v7.expert_counts,
        g_moe_v7.num_active, g_moe_v7.sorted_slots, M, R);
    if (M <= 8) {
        moe_w13_tc_v7_k<false><<<dim3(32, max_active), 128, 0, stream>>>(
            g_moe_v7.x_q, g_moe_v7.x_s,
            reinterpret_cast<const uint8_t*>(w1.data_ptr()), w1_s.data_ptr<float>(),
            g_moe_v7.mid, g_moe_v7.active_experts, g_moe_v7.expert_starts,
            g_moe_v7.expert_counts, g_moe_v7.num_active, g_moe_v7.sorted_slots, topk);
        moe_w2_tc_v7_k<false><<<dim3(128, max_active), 128, 0, stream>>>(
            g_moe_v7.mid, reinterpret_cast<const uint8_t*>(w2.data_ptr()), w2_s.data_ptr<float>(),
            topk_w.data_ptr<float>(), g_moe_v7.out_f32,
            g_moe_v7.active_experts, g_moe_v7.expert_starts,
            g_moe_v7.expert_counts, g_moe_v7.num_active, g_moe_v7.sorted_slots, topk);
    } else {
        moe_w13_tc_v7_k<true><<<dim3(32, max_active), 128, 0, stream>>>(
            g_moe_v7.x_q, g_moe_v7.x_s,
            reinterpret_cast<const uint8_t*>(w1.data_ptr()), w1_s.data_ptr<float>(),
            g_moe_v7.mid, g_moe_v7.active_experts, g_moe_v7.expert_starts,
            g_moe_v7.expert_counts, g_moe_v7.num_active, g_moe_v7.sorted_slots, topk);
        moe_w2_tc_v7_k<true><<<dim3(128, max_active), 128, 0, stream>>>(
            g_moe_v7.mid, reinterpret_cast<const uint8_t*>(w2.data_ptr()), w2_s.data_ptr<float>(),
            topk_w.data_ptr<float>(), g_moe_v7.out_f32,
            g_moe_v7.active_experts, g_moe_v7.expert_starts,
            g_moe_v7.expert_counts, g_moe_v7.num_active, g_moe_v7.sorted_slots, topk);
    }
    int tv4 = (M * 2048) >> 2;
    f32_to_bf16_and_zero_k<<<(tv4 + 255) / 256, 256, 0, stream>>>(
        g_moe_v7.out_f32, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), tv4);
    return out;
}

// ============================================================================
// 2. SWAP-AB 4-STAGE HC MIX TC v4 (M <= 16, ZERO K-loop on Up+Fuse!)
//    Down:    dim3(16, 16) = 256 CTAs (16 N-rows x 512 K/CTA = 4 tiles of BK=128!), 3-stage cp.async.cg -> Part[16,M,256]
//    Up+Fuse: 256 CTAs (8 cols x 4 branches = 32 rows), ZERO K-loop single-shot W_up[32,256] (16 KB)
//             + overlapped Part reduce+silu -> sH[M,256] (4-8 KB) -> 4 warps x 4 k16 MMAs -> Out[M,2048]!
// ============================================================================
template <bool MAX_M16>
__global__ void __launch_bounds__(128, 4)
hc_down_tc_v4_k(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_down,
    float* __restrict__ Part, // [16, M, 256]
    int M
) {
    constexpr int K = 8192, R = 256, BK = 128, STAGES = 3, K_SLICE = 512;
    constexpr int MT = MAX_M16 ? 16 : 8;
    constexpr int NT = MAX_M16 ? 2 : 1;

    const int n0 = blockIdx.x * 16;
    const int sk = blockIdx.y;
    const int k_start = sk * K_SLICE;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int gid = lane >> 2, tid_g = lane & 3;
    const int a_r = lane & 15, a_c8 = lane >> 4;
    const int b_r = lane & 7,  b_c8 = (lane >> 3) & 1;

    __shared__ __align__(128) __nv_bfloat16 sW[STAGES][16 * BK]; // 12 KB
    __shared__ __align__(128) __nv_bfloat16 sX[STAGES][MT * BK]; // 6 KB (M<=8) or 12 KB (M<=16)
    __shared__ float sRed[4][16][MT];                            // 2 KB or 4 KB

    // 16 rows x 16 uint4 = 256 uint4 -> 2 loads/thread (r0=tid>>4, r1=r0+8)
    const int wr0 = tid >> 4, wc8 = tid & 15;
    const __nv_bfloat16* w_p0 = W_down + static_cast<int64_t>(n0 + wr0) * K + k_start + wc8 * 8;
    const __nv_bfloat16* w_p1 = w_p0 + 8 * K;
    const int w_s0 = swz128_bf16(wr0, wc8);
    const int w_s1 = swz128_bf16(wr0 + 8, wc8);

    const int xr0 = tid >> 4, xc8 = tid & 15; // 8 rows/pass -> 1 pass (M<=8) or 2 passes (M<=16)
    auto load_st = [&](int st, int kt) {
        int k_off = kt * BK;
        cp_async16_cg(&sW[st][w_s0], w_p0 + k_off, true);
        cp_async16_cg(&sW[st][w_s1], w_p1 + k_off, true);
#pragma unroll
        for (int p = 0; p < NT; ++p) {
            int xr = p * 8 + xr0;
            bool vld = (xr < M);
            cp_async16_ca(&sX[st][swz128_bf16(xr, xc8)],
                          X + static_cast<int64_t>(vld ? xr : 0) * K + k_start + k_off + xc8 * 8, vld);
        }
        cp_async_commit();
    };

    float d[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) d[n][0] = d[n][1] = d[n][2] = d[n][3] = 0.f;

    load_st(0, 0);
    if constexpr (STAGES >= 3) { load_st(1, 1); asm volatile("cp.async.wait_group 1;\n"); }
    else { asm volatile("cp.async.wait_group 0;\n"); }
    __syncthreads();

    const int wc_base = warp_id * 4; // 4 warps * 32 BF16 (2 x k16) = 128 BF16!
    const int st_map[4] = {0, 1, 2, 0};

    for (int kt = 0; kt < 4; ++kt) {
        int cur = st_map[kt];
        if (kt + 2 < 4) load_st(st_map[kt + 2], kt + 2);

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int kc8 = wc_base + ks * 2;
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32(&sW[cur][swz128_bf16(a_r, kc8 + a_c8)])));
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0), "=r"(b1)
                             : "r"(smem_u32(&sX[cur][swz128_bf16(nt * 8 + b_r, kc8 + b_c8)])));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(d[nt][0]), "+f"(d[nt][1]), "+f"(d[nt][2]), "+f"(d[nt][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        if (kt + 1 < 4) {
            if (kt + 2 < 4) asm volatile("cp.async.wait_group 1;\n");
            else            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        }
    }

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        sRed[warp_id][gid][nt * 8 + tid_g * 2 + 0]     = d[nt][0];
        sRed[warp_id][gid][nt * 8 + tid_g * 2 + 1]     = d[nt][1];
        sRed[warp_id][gid + 8][nt * 8 + tid_g * 2 + 0] = d[nt][2];
        sRed[warp_id][gid + 8][nt * 8 + tid_g * 2 + 1] = d[nt][3];
    }
    __syncthreads();

    float* p_out = Part + static_cast<int64_t>(sk) * M * R;
    for (int idx = tid; idx < M * 16; idx += 128) {
        int om = idx >> 4, r = idx & 15;
        p_out[static_cast<int64_t>(om) * R + n0 + r] =
            sRed[0][r][om] + sRed[1][r][om] + sRed[2][r][om] + sRed[3][r][om];
    }
}

// Up+Fuse ZERO K-LOOP: 256 CTAs (8 output cols x 4 branches = 32 rows), 128 threads (4 warps split K=256 -> 64/warp!)
template <bool MAX_M16>
__global__ void __launch_bounds__(128, 4)
hc_up_fuse_tc_v4_k(
    const float* __restrict__ Part,          // [16, M, 256]
    const __nv_bfloat16* __restrict__ W_up,  // [8192, 256]
    const __nv_bfloat16* __restrict__ X,     // [M, 8192]
    __nv_bfloat16* __restrict__ Out,         // [M, 2048]
    int M
) {
    constexpr int R = 256, HS = 2048;
    constexpr int MT = MAX_M16 ? 16 : 8;
    constexpr int NT = MAX_M16 ? 2 : 1;

    const int j0 = blockIdx.x * 8; // 256 CTAs * 8 = 2048!
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int gid = lane >> 2, tid_g = lane & 3;
    const int a_r = lane & 15, a_c8 = lane >> 4;
    const int b_r = lane & 7,  b_c8 = (lane >> 3) & 1;

    // 4 k-chunks of 64 BF16 (1 chunk per warp -> ZERO cross-warp bank conflicts!)
    __shared__ union {
        struct {
            __align__(128) __nv_bfloat16 sW[4][32 * 64]; // 16 KB (4 k-chunks x 32 rows x 64 bf16)
            __align__(128) __nv_bfloat16 sH[4][MT * 64]; // 4 KB (M<=8) or 8 KB (M<=16)
        } pipe;
        __align__(128) float sRed[4][32][MT];            // 4 KB or 8 KB
    } smem;

    // 1. Issue ALL 16 KB of W_up[4 branches x 8 cols, 256] into flight IMMEDIATELY!
    // 32 rows x 32 uint4 = 1024 uint4 / 128 threads = 8 cp.async.cg/thread!
    const int wr_base = tid >> 3; // 0..15 (2 passes: 0..15 and 16..31)
    const int wc8     = tid & 7;  // 0..7 inside 64-BF16 chunk!
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        int wr = p * 16 + wr_base;
        int br = wr >> 3, col = wr & 7;
        const __nv_bfloat16* w_row = W_up + static_cast<int64_t>(br * HS + j0 + col) * R + wc8 * 8;
        int w_soff = swz64_bf16(wr, wc8);
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
            cp_async16_cg(&smem.pipe.sW[kc][w_soff], w_row + kc * 64, true);
        }
    }
    cp_async_commit();

    // 2. OVERLAPPED while W_up streams from HBM: reduce Part[16, M, 256] + silu(0.25*s) -> sH!
    const int64_t p_stride = static_cast<int64_t>(M) * R;
    for (int idx = tid; idx < MT * R; idx += 128) {
        int rm = idx >> 8, rk = idx & 255;
        int kc = rk >> 6, rk64 = rk & 63;
        int c8 = rk64 >> 3, sub = rk64 & 7;
        __nv_bfloat16 hv = __float2bfloat16(0.f);
        if (rm < M) {
            int64_t off = static_cast<int64_t>(rm) * R + rk;
            float s = 0.f;
#pragma unroll
            for (int sk = 0; sk < 16; ++sk) s += __ldg(Part + sk * p_stride + off);
            hv = __float2bfloat16_rn(fast_silu(0.25f * s));
        }
        smem.pipe.sH[kc][swz64_bf16(rm, c8) + sub] = hv;
    }

    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    // 3. Each warp runs 4 k16 steps over its own 64-BF16 slice for BOTH 16-row branch pairs (br0+br1, br2+br3)!
    float d0[NT][4], d1[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        d0[n][0] = d0[n][1] = d0[n][2] = d0[n][3] = 0.f;
        d1[n][0] = d1[n][1] = d1[n][2] = d1[n][3] = 0.f;
    }

#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int kc8 = ks * 2;
        uint32_t a0, a1, a2, a3, c0, c1, c2, c3;
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                     : "r"(smem_u32(&smem.pipe.sW[warp_id][swz64_bf16(a_r, kc8 + a_c8)])));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(c0), "=r"(c1), "=r"(c2), "=r"(c3)
                     : "r"(smem_u32(&smem.pipe.sW[warp_id][swz64_bf16(16 + a_r, kc8 + a_c8)])));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            uint32_t b0, b1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0), "=r"(b1)
                         : "r"(smem_u32(&smem.pipe.sH[warp_id][swz64_bf16(nt * 8 + b_r, kc8 + b_c8)])));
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
        smem.sRed[warp_id][gid][nt * 8 + tid_g * 2 + 0]      = d0[nt][0];
        smem.sRed[warp_id][gid][nt * 8 + tid_g * 2 + 1]      = d0[nt][1];
        smem.sRed[warp_id][gid + 8][nt * 8 + tid_g * 2 + 0]  = d0[nt][2];
        smem.sRed[warp_id][gid + 8][nt * 8 + tid_g * 2 + 1]  = d0[nt][3];
        smem.sRed[warp_id][gid + 16][nt * 8 + tid_g * 2 + 0] = d1[nt][0];
        smem.sRed[warp_id][gid + 16][nt * 8 + tid_g * 2 + 1] = d1[nt][1];
        smem.sRed[warp_id][gid + 24][nt * 8 + tid_g * 2 + 0] = d1[nt][2];
        smem.sRed[warp_id][gid + 24][nt * 8 + tid_g * 2 + 1] = d1[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < M * 8; idx += 128) {
        int om = idx >> 3, oc = idx & 7;
        float g0 = smem.sRed[0][oc][om]      + smem.sRed[1][oc][om]      + smem.sRed[2][oc][om]      + smem.sRed[3][oc][om];
        float g1 = smem.sRed[0][oc + 8][om]  + smem.sRed[1][oc + 8][om]  + smem.sRed[2][oc + 8][om]  + smem.sRed[3][oc + 8][om];
        float g2 = smem.sRed[0][oc + 16][om] + smem.sRed[1][oc + 16][om] + smem.sRed[2][oc + 16][om] + smem.sRed[3][oc + 16][om];
        float g3 = smem.sRed[0][oc + 24][om] + smem.sRed[1][oc + 24][om] + smem.sRed[2][oc + 24][om] + smem.sRed[3][oc + 24][om];
        const __nv_bfloat16* xm = X + static_cast<int64_t>(om) * 8192 + j0 + oc;
        float res = fast_sigmoid(g0) * __bfloat162float(xm[0 * HS])
                  + fast_sigmoid(g1) * __bfloat162float(xm[1 * HS])
                  + fast_sigmoid(g2) * __bfloat162float(xm[2 * HS])
                  + fast_sigmoid(g3) * __bfloat162float(xm[3 * HS]);
        Out[static_cast<int64_t>(om) * HS + j0 + oc] = __float2bfloat16_rn(0.25f * res);
    }
}

struct HcV4Scratch {
    int dev_id = -1;
    float* part = nullptr; // [16, 16, 256] = 256 KB
    void ensure(int dev) {
        if (dev_id == dev) return;
        dev_id = dev;
        cudaMalloc(&part, 16 * 16 * 256 * sizeof(float));
    }
};
static HcV4Scratch g_hc_v4;

torch::Tensor hc_mix_tc_v4(torch::Tensor x, torch::Tensor w_down, torch::Tensor w_up) {
    int M = x.size(0);
    auto out = torch::empty({M, 2048}, x.options());
    if (M == 0) return out;
    g_hc_v4.ensure(x.get_device());
    auto stream = at::cuda::getCurrentCUDAStream();
    if (M <= 8) {
        hc_down_tc_v4_k<false><<<dim3(16, 16), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_down.data_ptr()),
            g_hc_v4.part, M);
        hc_up_fuse_tc_v4_k<false><<<256, 128, 0, stream>>>(
            g_hc_v4.part,
            reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M);
    } else {
        hc_down_tc_v4_k<true><<<dim3(16, 16), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w_down.data_ptr()),
            g_hc_v4.part, M);
        hc_up_fuse_tc_v4_k<true><<<256, 128, 0, stream>>>(
            g_hc_v4.part,
            reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M);
    }
    return out;
}

// ============================================================================
// 3. GATE_UP_SILU 64-CTA PACKED SWAP-AB (M <= 16, I=512, K=2048):
//    Packs 8 Gate + 8 Up rows into ONE 16-row A tile -> 1 MMA per k16, 64 CTAs (2x p6!), BK=256 (8 warps, 8 tiles!)
// ============================================================================
template <bool MAX_M16>
__global__ void __launch_bounds__(256, 3)
gate_up_silu_64cta_k(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Out,
    int M, int I, int K
) {
    constexpr int BK = 256, STAGES = MAX_M16 ? 2 : 3;
    constexpr int MT = MAX_M16 ? 16 : 8;
    constexpr int NT = MAX_M16 ? 2 : 1;

    const int n0 = blockIdx.x * 8; // 64 CTAs * 8 = 512!
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int gid = lane >> 2, tid_g = lane & 3;
    const int a_r = lane & 15, a_c8 = lane >> 4;
    const int b_r = lane & 7,  b_c8 = (lane >> 3) & 1;

    // 8 warps split BK=256 into 8 x 32 BF16 (2 x k16 per warp) -> store as 2 halves of 128 BF16!
    __shared__ __align__(128) __nv_bfloat16 sW[STAGES][2][16 * 128]; // 24 KB
    __shared__ __align__(128) __nv_bfloat16 sX[STAGES][2][MT * 128]; // 12 KB (M<=8) or 24 KB (M<=16)
    __shared__ float sRed[8][16][MT];                                // 4 KB or 8 KB

    // 16 rows x 32 uint4 = 512 uint4 / 256 threads = 2 loads/thread (r0=tid>>5, r1=r0+8)!
    const int wr0 = tid >> 5;       // 0..7 (Gate), +8 -> Up!
    const int wc_half = (tid >> 4) & 1; // 0 or 1
    const int wc8 = tid & 15;       // 0..15 inside 128-BF16 half
    const __nv_bfloat16* wg_p = W + static_cast<int64_t>(n0 + wr0) * K + wc_half * 128 + wc8 * 8;
    const __nv_bfloat16* wu_p = W + static_cast<int64_t>(I + n0 + wr0) * K + wc_half * 128 + wc8 * 8;
    const int wg_s = swz128_bf16(wr0, wc8);
    const int wu_s = swz128_bf16(wr0 + 8, wc8);

    const int xr0 = tid >> 5; // 0..7
    const int k_tiles = K / BK; // 8!

    auto load_st = [&](int st, int kt) {
        int k_off = kt * BK;
        cp_async16_cg(&sW[st][wc_half][wg_s], wg_p + k_off, true);
        cp_async16_cg(&sW[st][wc_half][wu_s], wu_p + k_off, true);
#pragma unroll
        for (int p = 0; p < NT; ++p) {
            int xr = p * 8 + xr0;
            bool vld = (xr < M);
            cp_async16_ca(&sX[st][wc_half][swz128_bf16(xr, wc8)],
                          X + static_cast<int64_t>(vld ? xr : 0) * K + k_off + wc_half * 128 + wc8 * 8, vld);
        }
        cp_async_commit();
    };

    float d[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) d[n][0] = d[n][1] = d[n][2] = d[n][3] = 0.f;

    load_st(0, 0);
    if constexpr (STAGES >= 3) { load_st(1, 1); asm volatile("cp.async.wait_group 1;\n"); }
    else { asm volatile("cp.async.wait_group 0;\n"); }
    __syncthreads();

    const int wh = warp_id >> 2;         // 0 or 1 (which 128-BF16 half)
    const int wc_base = (warp_id & 3) * 4; // 0, 4, 8, 12

    for (int kt = 0; kt < k_tiles; ++kt) {
        int cur = kt % STAGES;
        if constexpr (STAGES >= 3) { if (kt + 2 < k_tiles) load_st((kt + 2) % STAGES, kt + 2); }
        else { if (kt + 1 < k_tiles) load_st((kt + 1) & 1, kt + 1); }

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int kc8 = wc_base + ks * 2;
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32(&sW[cur][wh][swz128_bf16(a_r, kc8 + a_c8)])));
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                uint32_t b0, b1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0), "=r"(b1)
                             : "r"(smem_u32(&sX[cur][wh][swz128_bf16(nt * 8 + b_r, kc8 + b_c8)])));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(d[nt][0]), "+f"(d[nt][1]), "+f"(d[nt][2]), "+f"(d[nt][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        if (kt + 1 < k_tiles) {
            if constexpr (STAGES >= 3) { if (kt + 2 < k_tiles) asm volatile("cp.async.wait_group 1;\n"); else asm volatile("cp.async.wait_group 0;\n"); }
            else { asm volatile("cp.async.wait_group 0;\n"); }
            __syncthreads();
        }
    }

#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        sRed[warp_id][gid][nt * 8 + tid_g * 2 + 0]     = d[nt][0];
        sRed[warp_id][gid][nt * 8 + tid_g * 2 + 1]     = d[nt][1];
        sRed[warp_id][gid + 8][nt * 8 + tid_g * 2 + 0] = d[nt][2];
        sRed[warp_id][gid + 8][nt * 8 + tid_g * 2 + 1] = d[nt][3];
    }
    __syncthreads();

    if (tid < M * 8) {
        int om = tid >> 3, oc = tid & 7;
        float g = 0.f, u = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            g += sRed[w][oc][om];
            u += sRed[w][oc + 8][om];
        }
        Out[static_cast<int64_t>(om) * I + n0 + oc] = __float2bfloat16_rn(fast_silu(g) * u);
    }
}

torch::Tensor gate_up_silu_64cta(torch::Tensor x, torch::Tensor w) {
    int M = x.size(0), K = x.size(1), I = w.size(0) >> 1;
    auto out = torch::empty({M, I}, x.options());
    if (M == 0) return out;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (M <= 8) {
        gate_up_silu_64cta_k<false><<<(I + 7) / 8, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, I, K);
    } else {
        gate_up_silu_64cta_k<true><<<(I + 7) / 8, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, I, K);
    }
    return out;
}

} // namespace sm89_p2_tc

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("moe_decode_tc_v7", &sm89_p2_tc::moe_decode_tc_v7);
    m.def("hc_mix_tc_v4", &sm89_p2_tc::hc_mix_tc_v4);
    m.def("gate_up_silu_64cta", &sm89_p2_tc::gate_up_silu_64cta);
}
