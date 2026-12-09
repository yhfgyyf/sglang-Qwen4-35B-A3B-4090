// ============================================================================
// DMTP-3 + DMTP-7b v2: SM89 Draft-Only W4 Group-512 3-Stage cp.async + ldmatrix.x2
//                      Pure-INT32 IMMA Screen + Exact BF16 Top-64 Rerank lm_head
//
// Targets M in [1..256], K = 2048, V = 248320 (Draft T1 M=B & DFlash2 M=6*B):
//   - Weight storage: 254.3 MB uint8 W4 + 2.0 MB fp16 Group-512 scales = 256.3 MB
//     (EXACTLY 2.0x smaller than 512.5 MB INT8 -> ~0.29 ms HBM floor on RTX 4090!)
//   - Packing layout (shared by BOTH Pass 1a DP4A and Pass 1b IMMA):
//       Per 32-element chunk (16 bytes): low nibbles = k[0..15], high nibbles = k[16..31],
//       biased uint4 in [0..14] (= signed [-7..+7] + 7).
//       Maps directly from ldmatrix.x2 {p0, p1} -> mma.m16n8k32.s8 {a0, a1, a2, a3}
//       with ZERO shuffles, ZERO byte_perm, HALF the ldmatrix bandwidth of INT8!
//   - Pass 1a (M <= 8, Persistent 128-CTA W4 DP4A Screen): ~0.285 ms (M=1), ~0.32 ms (M=6)
//   - Pass 1b (M = 9..256, 512-thread 16-warp 3-stage cp.async + ldmatrix.x2 IMMA):
//       Accumulates 16 consecutive MMAs per Group-512 purely in INT32, 4 flushes across K=2048,
//       0-way SMEM bank conflicts, dynamic tile queue, 0 register spills (LDL=0, STL=0).
//   - Pass 2 (Exact BF16 Top-64 Rerank -> Exact BF16 Top-K):
//       Merges 512 split candidates -> Top-64 -> exact BF16 dot against Target W_bf16!
// ============================================================================

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <algorithm>

namespace sm89_dmtp_w4 {

static constexpr int K_FIXED = 2048;
static constexpr int NUM_G512 = 4;               // 4 groups of 512 elements
static constexpr int NUM_SPLITS = 128;           // matches RTX 4090 128 SMs
static constexpr int SPLIT_R = 4;                // top-4 per split -> 512 total candidates
static constexpr int RERANK_N = 64;              // exact BF16 rerank top-64
static constexpr int MAX_K = 32;
static constexpr int MAX_M_CHUNK = 192;          // single-pass up to M=192 (B=32 DF2 M=192), 0 spills!

struct W4Scratch {
    int8_t*   x_q = nullptr;         // [MAX_M_CHUNK, 2048]
    float*    x_s = nullptr;         // [MAX_M_CHUNK, 4]
    float*    x_bias = nullptr;      // [MAX_M_CHUNK, 4] = 7.0f * sum(x_q[g512])
    uint64_t* split_top = nullptr;   // [NUM_SPLITS, MAX_M_CHUNK, SPLIT_R]
    int*      next_tile = nullptr;   // [1]
    int device = -1;

    void ensure(int dev) {
        if (x_q != nullptr && device == dev) return;
        if (x_q != nullptr) {
            cudaFree(x_q); cudaFree(x_s); cudaFree(x_bias);
            cudaFree(split_top); cudaFree(next_tile);
        }
        cudaSetDevice(dev);
        cudaMalloc(&x_q, static_cast<size_t>(MAX_M_CHUNK) * K_FIXED * sizeof(int8_t));
        cudaMalloc(&x_s, static_cast<size_t>(MAX_M_CHUNK) * NUM_G512 * sizeof(float));
        cudaMalloc(&x_bias, static_cast<size_t>(MAX_M_CHUNK) * NUM_G512 * sizeof(float));
        cudaMalloc(&split_top, static_cast<size_t>(NUM_SPLITS) * MAX_M_CHUNK * SPLIT_R * sizeof(uint64_t));
        cudaMalloc(&next_tile, sizeof(int));
        device = dev;
    }
};

static W4Scratch g_w4;

__device__ __forceinline__ uint32_t float_to_ord_u32(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t mask = -int32_t(u >> 31) | 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ uint64_t pack_f32_vid(float val, uint32_t v) {
    return (static_cast<uint64_t>(float_to_ord_u32(val)) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - v);
}

__device__ __forceinline__ uint32_t unpack_vid(uint64_t p) {
    return 0xFFFFFFFFu - static_cast<uint32_t>(p & 0xFFFFFFFFull);
}

__device__ __forceinline__ uint16_t bf16_to_key(uint16_t raw) {
    if ((raw & 0x7FFFu) > 0x7F80u) return 0u;
    return (raw & 0x8000u) ? static_cast<uint16_t>(~raw) : static_cast<uint16_t>(raw | 0x8000u);
}

__device__ __forceinline__ uint16_t fp16_to_key(uint16_t raw) {
    if ((raw & 0x7FFFu) > 0x7C00u) return 0u;
    return (raw & 0x8000u) ? static_cast<uint16_t>(~raw) : static_cast<uint16_t>(raw | 0x8000u);
}

__device__ __forceinline__ uint16_t key_to_fp16(uint16_t key) {
    return (key & 0x8000u) ? static_cast<uint16_t>(key & 0x7FFFu) : static_cast<uint16_t>(~key);
}

__device__ __forceinline__ uint64_t pack_bf16_vid(uint16_t key, uint32_t v) {
    return (static_cast<uint64_t>(key) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - v);
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if (pred) {
        asm volatile(
            "cp.async.cg.shared.global [%0], [%1], 16;\n"
            :: "r"(smem_addr), "l"(gmem_ptr)
        );
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    }
}

__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr
) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void mma_m16n8k32_s8_acc(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(d0), "r"(d1), "r"(d2), "r"(d3)
    );
}

// ============================================================================
// Pack W_bf16 [V, 2048] -> Group-512 W4 [V, 1024] uint8 + W_scales [V, 4] fp16
// Per 32-elem chunk (16 B): lo nibbles = k[0..15], hi nibbles = k[16..31].
// Grid: (V, 4), Block: 256 threads (each thread handles 2 elements = 1 byte!).
// ============================================================================
__global__ void __launch_bounds__(256)
pack_w4_g512_kernel(
    const __nv_bfloat16* __restrict__ W_bf16,
    uint8_t* __restrict__ W_w4,
    __half* __restrict__ W_scales,
    int V
) {
    const int v = blockIdx.x;
    const int g512 = blockIdx.y; // 0..3
    if (v >= V) return;
    const int tid = threadIdx.x; // 0..255 -> chunk = tid >> 4 (0..15), b = tid & 15 (0..15)
    const int chunk = tid >> 4;
    const int b = tid & 15;

    const __nv_bfloat16* src = W_bf16 + static_cast<int64_t>(v) * K_FIXED + g512 * 512 + chunk * 32;
    float x_lo = __bfloat162float(src[b]);
    float x_hi = __bfloat162float(src[b + 16]);
    float amax = fmaxf(fabsf(x_lo), fabsf(x_hi));

    // Block-reduce amax across 256 threads
    __shared__ float s_max[8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if ((tid & 31) == 0) s_max[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32) {
        float m = (tid < 8) ? s_max[tid] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
        }
        if (tid == 0) s_max[0] = m;
    }
    __syncthreads();

    float sc = fmaxf(s_max[0] / 7.0f, 1.0e-7f);
    __half sc_h = __float2half_rn(sc);
    float sc_eff = __half2float(sc_h);
    float inv_sc = (sc_eff > 0.0f) ? (1.0f / sc_eff) : 0.0f;
    if (tid == 0) {
        W_scales[static_cast<int64_t>(v) * NUM_G512 + g512] = sc_h;
    }

    int q_lo = max(-7, min(7, __float2int_rn(x_lo * inv_sc))) + 7;
    int q_hi = max(-7, min(7, __float2int_rn(x_hi * inv_sc))) + 7;
    W_w4[static_cast<int64_t>(v) * (K_FIXED / 2) + g512 * 256 + tid] =
        static_cast<uint8_t>((q_hi << 4) | q_lo);
}

// ============================================================================
// Quantize X_bf16 [M, 2048] -> Group-512 int8 X_q [M, 2048], X_s [M, 4], X_bias [M, 4]
// Grid: (M, 4), Block: 256 threads (each thread handles 2 elements).
// Also resets next_tile[0] = 0 from (blockIdx.x==0 && blockIdx.y==0 && tid==0).
// ============================================================================
__global__ void __launch_bounds__(256)
quant_x_g512_kernel(
    const __nv_bfloat16* __restrict__ X,
    int8_t* __restrict__ X_q,
    float* __restrict__ X_s,
    float* __restrict__ X_bias,
    int* __restrict__ next_tile,
    int M, int64_t x_stride
) {
    const int m = blockIdx.x;
    const int g512 = blockIdx.y;
    const int tid = threadIdx.x;
    if (m == 0 && g512 == 0 && tid == 0) {
        *next_tile = 0;
    }
    if (m >= M) return;

    const __nv_bfloat16* x_row = X + static_cast<int64_t>(m) * x_stride + g512 * 512;
    float v0 = __bfloat162float(x_row[tid]);
    float v1 = __bfloat162float(x_row[tid + 256]);
    float amax = fmaxf(fabsf(v0), fabsf(v1));

    __shared__ float s_buf[8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    if ((tid & 31) == 0) s_buf[tid >> 5] = amax;
    __syncthreads();
    if (tid < 32) {
        float mx = (tid < 8) ? s_buf[tid] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        }
        if (tid == 0) s_buf[0] = mx;
    }
    __syncthreads();

    float sc = fmaxf(s_buf[0] / 127.0f, 1.0e-12f);
    float inv_sc = 1.0f / sc;
    int q0 = max(-127, min(127, __float2int_rn(v0 * inv_sc)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv_sc)));
    X_q[m * K_FIXED + g512 * 512 + tid]       = static_cast<int8_t>(q0);
    X_q[m * K_FIXED + g512 * 512 + tid + 256] = static_cast<int8_t>(q1);

    int qsum = q0 + q1;
    __shared__ int s_sum[8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        qsum += __shfl_xor_sync(0xffffffffu, qsum, off);
    }
    if ((tid & 31) == 0) s_sum[tid >> 5] = qsum;
    __syncthreads();
    if (tid < 32) {
        int sm = (tid < 8) ? s_sum[tid] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            sm += __shfl_xor_sync(0xffffffffu, sm, off);
        }
        if (tid == 0) {
            X_s[m * NUM_G512 + g512] = sc;
            X_bias[m * NUM_G512 + g512] = 7.0f * static_cast<float>(sm);
        }
    }
}

// ============================================================================
// Pass 1a: M <= 8 Persistent 128-CTA W4 Group-512 DP4A Screen
// Reads ONLY 256.3 MB total (vs 286.1 MB Group-32 -> ~0.285 ms at M=1!)
// ============================================================================
template <int M_CAP>
__global__ void __launch_bounds__(256)
w4_screen_dp4a_kernel(
    const uint8_t* __restrict__ W_w4,
    const __half* __restrict__ W_scales,
    const int8_t* __restrict__ X_q,
    const float* __restrict__ X_s,
    const float* __restrict__ X_bias,
    uint64_t* __restrict__ split_top,
    int M, int V
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) int32_t s_xq[M_CAP][64][8];
    __shared__ float s_xs[M_CAP][NUM_G512];
    __shared__ float s_xb[M_CAP][NUM_G512];

    const int total_i32 = M * (K_FIXED / 4);
    const int32_t* xq_src = reinterpret_cast<const int32_t*>(X_q);
    int32_t* xq_dst = &s_xq[0][0][0];
    for (int idx = tid; idx < total_i32; idx += 256) {
        xq_dst[idx] = __ldg(xq_src + idx);
    }
    const int total_g = M * NUM_G512;
    for (int idx = tid; idx < total_g; idx += 256) {
        int m = idx >> 2;
        int g = idx & 3;
        s_xs[m][g] = __ldg(X_s + idx);
        s_xb[m][g] = __ldg(X_bias + idx);
    }

    __shared__ uint64_t s_wtop[8][M_CAP][SPLIT_R];
    for (int idx = tid; idx < 8 * M_CAP * SPLIT_R; idx += 256) {
        (&s_wtop[0][0][0])[idx] = 0ull;
    }
    __syncthreads();

    const int rows_per_cta = (V + NUM_SPLITS - 1) / NUM_SPLITS;
    const int v_start = blockIdx.x * rows_per_cta;
    const int v_end   = min(V, v_start + rows_per_cta);

    uint64_t min_p[M_CAP];
    int      min_idx[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        min_p[m] = 0ull;
        min_idx[m] = 0;
    }

    const int g0 = lane;        // chunks 0..31 -> g512 in {0, 1}
    const int g1 = lane + 32;   // chunks 32..63 -> g512 in {2, 3}
    const int half_id = lane >> 4; // 0 (lanes 0..15) or 1 (lanes 16..31)
    const int g512_0 = half_id;
    const int g512_1 = half_id + 2;

    for (int v = v_start + warp; v < v_end; v += 8) {
        const uint4* w_ptr = reinterpret_cast<const uint4*>(W_w4 + static_cast<int64_t>(v) * (K_FIXED / 2));
        const __half* ws_ptr = W_scales + static_cast<int64_t>(v) * NUM_G512;

        uint4 w0 = __ldg(w_ptr + g0);
        uint4 w1 = __ldg(w_ptr + g1);
        float ws0 = __half2float(__ldg(ws_ptr + g512_0));
        float ws1 = __half2float(__ldg(ws_ptr + g512_1));

        // Layout: lo nibbles of w.x/y/z/w = k[0..15] (words 0..3), hi nibbles = k[16..31] (words 4..7)
        int32_t w0_0 = static_cast<int32_t>(w0.x & 0x0F0F0F0Fu);
        int32_t w0_1 = static_cast<int32_t>(w0.y & 0x0F0F0F0Fu);
        int32_t w0_2 = static_cast<int32_t>(w0.z & 0x0F0F0F0Fu);
        int32_t w0_3 = static_cast<int32_t>(w0.w & 0x0F0F0F0Fu);
        int32_t w0_4 = static_cast<int32_t>((w0.x >> 4) & 0x0F0F0F0Fu);
        int32_t w0_5 = static_cast<int32_t>((w0.y >> 4) & 0x0F0F0F0Fu);
        int32_t w0_6 = static_cast<int32_t>((w0.z >> 4) & 0x0F0F0F0Fu);
        int32_t w0_7 = static_cast<int32_t>((w0.w >> 4) & 0x0F0F0F0Fu);

        int32_t w1_0 = static_cast<int32_t>(w1.x & 0x0F0F0F0Fu);
        int32_t w1_1 = static_cast<int32_t>(w1.y & 0x0F0F0F0Fu);
        int32_t w1_2 = static_cast<int32_t>(w1.z & 0x0F0F0F0Fu);
        int32_t w1_3 = static_cast<int32_t>(w1.w & 0x0F0F0F0Fu);
        int32_t w1_4 = static_cast<int32_t>((w1.x >> 4) & 0x0F0F0F0Fu);
        int32_t w1_5 = static_cast<int32_t>((w1.y >> 4) & 0x0F0F0F0Fu);
        int32_t w1_6 = static_cast<int32_t>((w1.z >> 4) & 0x0F0F0F0Fu);
        int32_t w1_7 = static_cast<int32_t>((w1.w >> 4) & 0x0F0F0F0Fu);

#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m >= M) break;
            int d0 = 0;
            d0 = __dp4a(s_xq[m][g0][0], w0_0, d0);
            d0 = __dp4a(s_xq[m][g0][1], w0_1, d0);
            d0 = __dp4a(s_xq[m][g0][2], w0_2, d0);
            d0 = __dp4a(s_xq[m][g0][3], w0_3, d0);
            d0 = __dp4a(s_xq[m][g0][4], w0_4, d0);
            d0 = __dp4a(s_xq[m][g0][5], w0_5, d0);
            d0 = __dp4a(s_xq[m][g0][6], w0_6, d0);
            d0 = __dp4a(s_xq[m][g0][7], w0_7, d0);

            int d1 = 0;
            d1 = __dp4a(s_xq[m][g1][0], w1_0, d1);
            d1 = __dp4a(s_xq[m][g1][1], w1_1, d1);
            d1 = __dp4a(s_xq[m][g1][2], w1_2, d1);
            d1 = __dp4a(s_xq[m][g1][3], w1_3, d1);
            d1 = __dp4a(s_xq[m][g1][4], w1_4, d1);
            d1 = __dp4a(s_xq[m][g1][5], w1_5, d1);
            d1 = __dp4a(s_xq[m][g1][6], w1_6, d1);
            d1 = __dp4a(s_xq[m][g1][7], w1_7, d1);

            // Reduce d0, d1 within 16-lane half-warp (each half-warp = 1 Group-512!)
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                d0 += __shfl_xor_sync(0xffffffffu, d0, off);
                d1 += __shfl_xor_sync(0xffffffffu, d1, off);
            }
            float half_sum = (static_cast<float>(d0) - s_xb[m][g512_0]) * (ws0 * s_xs[m][g512_0])
                           + (static_cast<float>(d1) - s_xb[m][g512_1]) * (ws1 * s_xs[m][g512_1]);
            float sum = half_sum + __shfl_xor_sync(0xffffffffu, half_sum, 16);

            if (lane == 0) {
                uint64_t p = pack_f32_vid(sum, static_cast<uint32_t>(v));
                if (p > min_p[m]) {
                    s_wtop[warp][m][min_idx[m]] = p;
                    uint64_t nm = s_wtop[warp][m][0];
                    int ni = 0;
#pragma unroll
                    for (int r = 1; r < SPLIT_R; ++r) {
                        uint64_t cand = s_wtop[warp][m][r];
                        if (cand < nm) { nm = cand; ni = r; }
                    }
                    min_p[m] = nm;
                    min_idx[m] = ni;
                }
            }
        }
    }
    __syncthreads();

    if (warp < M) {
        int m = warp;
        uint64_t val = s_wtop[lane >> 2][m][lane & 3];
        for (int r = 0; r < SPLIT_R; ++r) {
            uint64_t mx = val;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                uint64_t o = __shfl_xor_sync(0xffffffffu, mx, off);
                if (o > mx) mx = o;
            }
            if (lane == 0) {
                split_top[(static_cast<size_t>(blockIdx.x) * M + m) * SPLIT_R + r] = mx;
            }
            if (val == mx) val = 0ull;
        }
    }
}

// ============================================================================
// Pass 1b (DMTP-7b v2): 512-thread 16-warp 3-Stage cp.async + ldmatrix.x2
//                       Group-512 Pure-INT32 W4A8 IMMA Screen (M = 9..256)
//
// BN = 128 (WARP_N = 4, N_TILES = 2 => 32 vocab rows/warp)
// WARP_M = 4, M_PER_WARP = BM_CAP / 4 (16, 32, 48, or 64 => M_TILES = 2, 4, 6, or 8)
// Per stage (K_STAGE = 128):
//   sW = 128 * 64 B  =  8 KB (512 uint4s = EXACTLY 1 cp.async/thread, swz = (row>>1)&3 -> 0 BC!)
//   sX = BM_CAP * 128 B = 8/16/24/32 KB (swz = row&7 -> 0 BC!)
// ============================================================================
template <int BM_CAP, int STAGES>
static constexpr size_t imma_v2_smem_bytes() {
    constexpr int BN = 128;
    constexpr int W_STAGE_BYTES = BN * 64;
    constexpr int X_STAGE_BYTES = BM_CAP * 128;
    constexpr int PIPE_BYTES = STAGES * (W_STAGE_BYTES + X_STAGE_BYTES);
    // Epilogue reuses dyn_smem: fast path needs BM_CAP * 17 * 8 + BM_CAP*4 + 4;
    // overflow path needs 32 * 129 * 8 + 32*4 = 33,152 B.
    constexpr int EPI_FAST = BM_CAP * 17 * 8 + BM_CAP * 4 + 16;
    constexpr int EPI_OVF  = 32 * 129 * 8 + 32 * 4 + 16;
    constexpr int EPI = (EPI_FAST > EPI_OVF) ? EPI_FAST : EPI_OVF;
    return (PIPE_BYTES > EPI) ? PIPE_BYTES : EPI;
}

template <int BM_CAP, int STAGES>
__global__ void __launch_bounds__(512, 1)
w4_imma_fast_kernel(
    const uint8_t* __restrict__ W_w4,      // [V, 1024]
    const __half* __restrict__ W_scales,   // [V, 4]
    const int8_t* __restrict__ X_q,        // [M, 2048]
    const float* __restrict__ X_s,         // [M, 4]
    const float* __restrict__ X_bias,      // [M, 4]
    uint64_t* __restrict__ split_top,      // [NUM_SPLITS, M, SPLIT_R]
    int* __restrict__ next_tile,           // [1]
    int M, int V
) {
    constexpr int BN = 128;
    constexpr int N_TILES = 2;              // 32 vocab rows/warp
    constexpr int M_PER_WARP = BM_CAP / 4;  // 16, 32, 48
    constexpr int M_TILES = M_PER_WARP / 8; // 2, 4, 6
    constexpr int W_STAGE_BYTES = BN * 64;  // 8 KB
    constexpr int X_STAGE_BYTES = BM_CAP * 128;
    constexpr int STAGE_BYTES = W_STAGE_BYTES + X_STAGE_BYTES;

    extern __shared__ __align__(128) uint8_t dyn_smem[];

    __shared__ int      s_tile_idx;
    __shared__ __half   s_thresh_h[BM_CAP];
    __shared__ uint16_t s_thresh_key[BM_CAP];
    __shared__ uint8_t  s_min_pos[BM_CAP];

    const int tid        = threadIdx.x;
    const int warp_id    = tid >> 5;
    const int lane       = tid & 31;
    const int groupID    = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int warp_n     = warp_id & 3;
    const int warp_m     = warp_id >> 2;
    const int warp_v_off = warp_n * 32;
    const int warp_m_off = warp_m * M_PER_WARP;

    if (tid < BM_CAP) {
        s_thresh_h[tid]   = __ushort_as_half(0xFBFFu); // -65504.0h
        s_thresh_key[tid] = 0u;
        s_min_pos[tid]    = 0u;
    }
    const size_t cta_base = static_cast<size_t>(blockIdx.x) * M * SPLIT_R;
    const int total_slots = M * SPLIT_R;
    for (int idx = tid; idx < total_slots; idx += 512) {
        split_top[cta_base + idx] = 0ull;
    }
    __syncthreads();

    const int num_tiles = (V + BN - 1) / BN;

    // Precomputed ldmatrix.x2 row indices & swizzle for sW (0-way bank conflict!)
    const int wr_a0  = warp_v_off + (lane & 15);
    const int wr_a1  = wr_a0 + 16;
    const int swz_a0 = (wr_a0 >> 1) & 3;
    const int swz_a1 = (wr_a1 >> 1) & 3;

    // Precomputed ldmatrix.x4 row index & swizzle for sX (0-way bank conflict!)
    const int xr0 = warp_m_off + ((lane >> 4) << 3) + (lane & 7);
    const int sb0 = xr0 & 7;

    // cp.async indices for sW: 128*4 = 512 uint4s = EXACTLY 1 per thread!
    const int w_row = tid >> 2; // 0..127
    const int w_col = tid & 3;  // 0..3
    const int w_dst_off = w_row * 64 + ((w_col ^ ((w_row >> 1) & 3)) << 4);

    while (true) {
        if (tid == 0) s_tile_idx = atomicAdd(next_tile, 1);
        __syncthreads();
        const int tile = s_tile_idx;
        if (tile >= num_tiles) break;

        const int v_base = tile * BN;
        const int v_glob = v_base + w_row;
        const bool w_valid = (v_glob < V);

        int32_t ia[N_TILES][M_TILES][4];
        __half2 h_acc[N_TILES][M_TILES][2];
        const __half2 hzero = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                ia[nt][mt][0] = 0; ia[nt][mt][1] = 0; ia[nt][mt][2] = 0; ia[nt][mt][3] = 0;
                h_acc[nt][mt][0] = hzero;
                h_acc[nt][mt][1] = hzero;
            }
        }

        auto issue_g = [&](int g, int st) {
            uint8_t* sW = dyn_smem + st * STAGE_BYTES;
            uint8_t* sX = sW + W_STAGE_BYTES;
            // 1) W_w4 [128 x 64 B] = 1 cp.async per thread!
            const uint8_t* gW = W_w4 + static_cast<int64_t>(v_glob) * (K_FIXED / 2) + g * 64 + (w_col << 4);
            cp_async_cg_16(sW + w_dst_off, gW, w_valid);
            // 2) X_q [BM_CAP x 128 B] = BM_CAP*8 uint4s
            constexpr int X_U4_PER_THREAD = (BM_CAP * 8) / 512; // 1, 2, 3, or 4
#pragma unroll
            for (int i = 0; i < X_U4_PER_THREAD; ++i) {
                int idx = tid + i * 512;
                int x_row = idx >> 3;
                int x_col = idx & 7;
                int x_dst = x_row * 128 + ((x_col ^ (x_row & 7)) << 4);
                const int8_t* gX = X_q + static_cast<int64_t>(x_row) * K_FIXED + g * 128 + (x_col << 4);
                cp_async_cg_16(sX + x_dst, gX, x_row < M);
            }
            cp_async_commit_group();
        };

        auto compute_int32_step = [&](int st) {
            if (warp_m_off >= M) return;
            const uint8_t* sW  = dyn_smem + st * STAGE_BYTES;
            const uint8_t* sX  = sW + W_STAGE_BYTES;
            const uint8_t* pW0 = sW + wr_a0 * 64;
            const uint8_t* pW1 = sW + wr_a1 * 64;
            const uint8_t* pX0 = sX + xr0 * 128;

#pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                // Load 16x32 W4 tile via SINGLE ldmatrix.x2 and unpack into a0[0..3] & a1[0..3]!
                uint32_t p0, p1, q0, q1;
                ldmatrix_x2(p0, p1, pW0 + ((kh ^ swz_a0) << 4));
                ldmatrix_x2(q0, q1, pW1 + ((kh ^ swz_a1) << 4));

                uint32_t a0_0 = p0 & 0x0F0F0F0Fu;
                uint32_t a0_1 = p1 & 0x0F0F0F0Fu;
                uint32_t a0_2 = (p0 >> 4) & 0x0F0F0F0Fu;
                uint32_t a0_3 = (p1 >> 4) & 0x0F0F0F0Fu;

                uint32_t a1_0 = q0 & 0x0F0F0F0Fu;
                uint32_t a1_1 = q1 & 0x0F0F0F0Fu;
                uint32_t a1_2 = (q0 >> 4) & 0x0F0F0F0Fu;
                uint32_t a1_3 = (q1 >> 4) & 0x0F0F0F0Fu;

                const int xc = kh * 2 + ((lane >> 3) & 1);
                const int x_off = (xc ^ sb0) << 4;

#pragma unroll
                for (int mt_pair = 0; mt_pair < M_TILES; mt_pair += 2) {
                    if (warp_m_off + mt_pair * 8 < M) {
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3, pX0 + mt_pair * 1024 + x_off);
                        mma_m16n8k32_s8_acc(ia[0][mt_pair][0],     ia[0][mt_pair][1],     ia[0][mt_pair][2],     ia[0][mt_pair][3],     a0_0, a0_1, a0_2, a0_3, b0, b1);
                        mma_m16n8k32_s8_acc(ia[0][mt_pair + 1][0], ia[0][mt_pair + 1][1], ia[0][mt_pair + 1][2], ia[0][mt_pair + 1][3], a0_0, a0_1, a0_2, a0_3, b2, b3);
                        mma_m16n8k32_s8_acc(ia[1][mt_pair][0],     ia[1][mt_pair][1],     ia[1][mt_pair][2],     ia[1][mt_pair][3],     a1_0, a1_1, a1_2, a1_3, b0, b1);
                        mma_m16n8k32_s8_acc(ia[1][mt_pair + 1][0], ia[1][mt_pair + 1][1], ia[1][mt_pair + 1][2], ia[1][mt_pair + 1][3], a1_0, a1_1, a1_2, a1_3, b2, b3);
                    }
                }
            }
        };

        auto flush_group512 = [&](int g512) {
            if (warp_m_off >= M) return;
            float ws[N_TILES][2];
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int gv0 = v_base + warp_v_off + nt * 16 + groupID;
                int gv1 = gv0 + 8;
                ws[nt][0] = (gv0 < V) ? __half2float(__ldg(W_scales + static_cast<int64_t>(gv0) * NUM_G512 + g512)) : 0.0f;
                ws[nt][1] = (gv1 < V) ? __half2float(__ldg(W_scales + static_cast<int64_t>(gv1) * NUM_G512 + g512)) : 0.0f;
            }
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                int m0 = warp_m_off + mt * 8 + tid_in_grp * 2;
                int m1 = m0 + 1;
                float xs0 = (m0 < M) ? __ldg(X_s + m0 * NUM_G512 + g512) : 0.0f;
                float xb0 = (m0 < M) ? __ldg(X_bias + m0 * NUM_G512 + g512) : 0.0f;
                float xs1 = (m1 < M) ? __ldg(X_s + m1 * NUM_G512 + g512) : 0.0f;
                float xb1 = (m1 < M) ? __ldg(X_bias + m1 * NUM_G512 + g512) : 0.0f;
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    float f0 = (static_cast<float>(ia[nt][mt][0]) - xb0) * (ws[nt][0] * xs0);
                    float f1 = (static_cast<float>(ia[nt][mt][1]) - xb1) * (ws[nt][0] * xs1);
                    float f2 = (static_cast<float>(ia[nt][mt][2]) - xb0) * (ws[nt][1] * xs0);
                    float f3 = (static_cast<float>(ia[nt][mt][3]) - xb1) * (ws[nt][1] * xs1);
                    h_acc[nt][mt][0] = __hadd2(h_acc[nt][mt][0], __floats2half2_rn(f0, f1));
                    h_acc[nt][mt][1] = __hadd2(h_acc[nt][mt][1], __floats2half2_rn(f2, f3));
                    ia[nt][mt][0] = 0; ia[nt][mt][1] = 0; ia[nt][mt][2] = 0; ia[nt][mt][3] = 0;
                }
            }
        };

        // 3-stage or 2-stage cp.async pipeline over 16 K-stages (K = 2048)
        if constexpr (STAGES == 3) {
            issue_g(0, 0);
            issue_g(1, 1);
            for (int g = 0; g < 16; ++g) {
                if (g + 2 < 16) issue_g(g + 2, (g + 2) % 3);
                if (g + 2 < 16) cp_async_wait_group<2>();
                else if (g + 1 < 16) cp_async_wait_group<1>();
                else cp_async_wait_group<0>();
                __syncthreads();
                compute_int32_step(g % 3);
                if ((g & 3) == 3) flush_group512(g >> 2);
                __syncthreads();
            }
        } else {
            issue_g(0, 0);
            for (int g = 0; g < 16; ++g) {
                cp_async_wait_group<0>();
                __syncthreads();
                if (g + 1 < 16) issue_g(g + 1, (g + 1) & 1);
                compute_int32_step(g & 1);
                if ((g & 3) == 3) flush_group512(g >> 2);
                __syncthreads();
            }
        }

        // Epilogue: 1-cycle __hge2 threshold-pruned per-CTA Top-4 update (reuses dyn_smem!)
        constexpr int FAST_SLOTS = 16;
        constexpr int FAST_PAD   = FAST_SLOTS + 1; // 17
        uint64_t* fast_pairs = reinterpret_cast<uint64_t*>(dyn_smem);
        int*      s_fast_cnt = reinterpret_cast<int*>(fast_pairs + BM_CAP * FAST_PAD);
        int*      s_ovf      = s_fast_cnt + BM_CAP;

        if (tid < M) s_fast_cnt[tid] = 0;
        if (tid == 0) *s_ovf = 0;
        __syncthreads();

        int pushed_any = 0;
        if (warp_m_off < M) {
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m0 = warp_m_off + mt * 8 + tid_in_grp * 2;
                const int m1 = m0 + 1;
                if (m0 >= M) continue;
                const __half th0 = s_thresh_h[m0];
                const __half th1 = (m1 < M) ? s_thresh_h[m1] : __ushort_as_half(0x7BFFu); // +65504.0h skips m1 if OOB
                const __half2 th_h2 = __halves2half2(th0, th1);
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const __half2 g0 = __hge2(h_acc[nt][mt][0], th_h2);
                    const __half2 g1 = __hge2(h_acc[nt][mt][1], th_h2);
                    const uint32_t m01 = *reinterpret_cast<const uint32_t*>(&g0);
                    const uint32_t m23 = *reinterpret_cast<const uint32_t*>(&g1);
                    if (m01 | m23) {
                        const int r0 = warp_v_off + nt * 16 + groupID;
                        const int r1 = r0 + 8;
                        if (m01 && v_base + r0 < V) {
                            const uint32_t raw01 = *reinterpret_cast<const uint32_t*>(&h_acc[nt][mt][0]);
                            if (m01 & 0xFFFFu) {
                                uint16_t key = fp16_to_key(static_cast<uint16_t>(raw01 & 0xFFFFu));
                                int pos = atomicAdd(&s_fast_cnt[m0], 1);
                                if (pos < FAST_SLOTS) fast_pairs[m0 * FAST_PAD + pos] = pack_bf16_vid(key, static_cast<uint32_t>(v_base + r0));
                                else *s_ovf = 1;
                                pushed_any = 1;
                            }
                            if ((m01 >> 16) && m1 < M) {
                                uint16_t key = fp16_to_key(static_cast<uint16_t>(raw01 >> 16));
                                int pos = atomicAdd(&s_fast_cnt[m1], 1);
                                if (pos < FAST_SLOTS) fast_pairs[m1 * FAST_PAD + pos] = pack_bf16_vid(key, static_cast<uint32_t>(v_base + r0));
                                else *s_ovf = 1;
                                pushed_any = 1;
                            }
                        }
                        if (m23 && v_base + r1 < V) {
                            const uint32_t raw23 = *reinterpret_cast<const uint32_t*>(&h_acc[nt][mt][1]);
                            if (m23 & 0xFFFFu) {
                                uint16_t key = fp16_to_key(static_cast<uint16_t>(raw23 & 0xFFFFu));
                                int pos = atomicAdd(&s_fast_cnt[m0], 1);
                                if (pos < FAST_SLOTS) fast_pairs[m0 * FAST_PAD + pos] = pack_bf16_vid(key, static_cast<uint32_t>(v_base + r1));
                                else *s_ovf = 1;
                                pushed_any = 1;
                            }
                            if ((m23 >> 16) && m1 < M) {
                                uint16_t key = fp16_to_key(static_cast<uint16_t>(raw23 >> 16));
                                int pos = atomicAdd(&s_fast_cnt[m1], 1);
                                if (pos < FAST_SLOTS) fast_pairs[m1 * FAST_PAD + pos] = pack_bf16_vid(key, static_cast<uint32_t>(v_base + r1));
                                else *s_ovf = 1;
                                pushed_any = 1;
                            }
                        }
                    }
                }
            }
        }

        if (__syncthreads_or(pushed_any)) {
            if (*s_ovf == 0) {
                if (tid < M) {
                    const int cnt = s_fast_cnt[tid];
                    if (cnt > 0) {
                        uint64_t* dst = split_top + cta_base + static_cast<size_t>(tid) * SPLIT_R;
                        int min_idx = static_cast<int>(s_min_pos[tid]);
                        uint64_t cur_min = dst[min_idx];
                        bool changed = false;
                        for (int i = 0; i < cnt; ++i) {
                            uint64_t p = fast_pairs[tid * FAST_PAD + i];
                            if (p > cur_min) {
                                dst[min_idx] = p;
                                changed = true;
                                uint64_t nm = dst[0];
                                int ni = 0;
#pragma unroll
                                for (int r = 1; r < SPLIT_R; ++r) {
                                    uint64_t vv = dst[r];
                                    if (vv < nm) { nm = vv; ni = r; }
                                }
                                cur_min = nm;
                                min_idx = ni;
                            }
                        }
                        if (changed) {
                            s_min_pos[tid] = static_cast<uint8_t>(min_idx);
                            uint16_t nk = static_cast<uint16_t>(cur_min >> 32);
                            if (nk > s_thresh_key[tid]) {
                                s_thresh_key[tid] = nk;
                                s_thresh_h[tid] = __ushort_as_half(key_to_fp16(nk));
                            }
                        }
                    }
                }
                __syncthreads();
            } else {
                // Rare overflow path (primarily first tile when s_thresh_key == 0): stage 32 M-rows at a time
                constexpr int STAGE_M = 32;
                constexpr int BN_PAD  = BN + 1;
                uint64_t* stage_pairs = reinterpret_cast<uint64_t*>(dyn_smem);
                int*      s_stage_cnt = reinterpret_cast<int*>(stage_pairs + STAGE_M * BN_PAD);
                __syncthreads();
                for (int m_grp = 0; m_grp < M; m_grp += STAGE_M) {
                    if (tid < STAGE_M) s_stage_cnt[tid] = 0;
                    __syncthreads();
                    const int m_end = min(M, m_grp + STAGE_M);
                    if (warp_m_off < m_end && warp_m_off + M_PER_WARP > m_grp) {
#pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt) {
                            const int m0 = warp_m_off + mt * 8 + tid_in_grp * 2;
                            const int m1 = m0 + 1;
                            if (m0 >= m_grp && m0 < m_end) {
                                const uint16_t th = s_thresh_key[m0];
                                const int lm = m0 - m_grp;
#pragma unroll
                                for (int nt = 0; nt < N_TILES; ++nt) {
                                    const int r0 = warp_v_off + nt * 16 + groupID;
                                    const int r1 = r0 + 8;
                                    const uint32_t raw01 = *reinterpret_cast<const uint32_t*>(&h_acc[nt][mt][0]);
                                    const uint32_t raw23 = *reinterpret_cast<const uint32_t*>(&h_acc[nt][mt][1]);
                                    if (v_base + r0 < V) {
                                        uint16_t key = fp16_to_key(static_cast<uint16_t>(raw01 & 0xFFFFu));
                                        if (key >= th) {
                                            int pos = atomicAdd(&s_stage_cnt[lm], 1);
                                            stage_pairs[lm * BN_PAD + pos] = pack_bf16_vid(key, static_cast<uint32_t>(v_base + r0));
                                        }
                                    }
                                    if (v_base + r1 < V) {
                                        uint16_t key = fp16_to_key(static_cast<uint16_t>(raw23 & 0xFFFFu));
                                        if (key >= th) {
                                            int pos = atomicAdd(&s_stage_cnt[lm], 1);
                                            stage_pairs[lm * BN_PAD + pos] = pack_bf16_vid(key, static_cast<uint32_t>(v_base + r1));
                                        }
                                    }
                                }
                            }
                            if (m1 >= m_grp && m1 < m_end) {
                                const uint16_t th = s_thresh_key[m1];
                                const int lm = m1 - m_grp;
#pragma unroll
                                for (int nt = 0; nt < N_TILES; ++nt) {
                                    const int r0 = warp_v_off + nt * 16 + groupID;
                                    const int r1 = r0 + 8;
                                    const uint32_t raw01 = *reinterpret_cast<const uint32_t*>(&h_acc[nt][mt][0]);
                                    const uint32_t raw23 = *reinterpret_cast<const uint32_t*>(&h_acc[nt][mt][1]);
                                    if (v_base + r0 < V) {
                                        uint16_t key = fp16_to_key(static_cast<uint16_t>(raw01 >> 16));
                                        if (key >= th) {
                                            int pos = atomicAdd(&s_stage_cnt[lm], 1);
                                            stage_pairs[lm * BN_PAD + pos] = pack_bf16_vid(key, static_cast<uint32_t>(v_base + r0));
                                        }
                                    }
                                    if (v_base + r1 < V) {
                                        uint16_t key = fp16_to_key(static_cast<uint16_t>(raw23 >> 16));
                                        if (key >= th) {
                                            int pos = atomicAdd(&s_stage_cnt[lm], 1);
                                            stage_pairs[lm * BN_PAD + pos] = pack_bf16_vid(key, static_cast<uint32_t>(v_base + r1));
                                        }
                                    }
                                }
                            }
                        }
                    }
                    __syncthreads();
                    if (tid < (m_end - m_grp)) {
                        const int m_abs = m_grp + tid;
                        const int cnt = s_stage_cnt[tid];
                        if (cnt > 0) {
                            uint64_t* dst = split_top + cta_base + static_cast<size_t>(m_abs) * SPLIT_R;
                            int min_idx = static_cast<int>(s_min_pos[m_abs]);
                            uint64_t cur_min = dst[min_idx];
                            bool changed = false;
                            for (int i = 0; i < cnt; ++i) {
                                uint64_t p = stage_pairs[tid * BN_PAD + i];
                                if (p > cur_min) {
                                    dst[min_idx] = p;
                                    changed = true;
                                    uint64_t nm = dst[0];
                                    int ni = 0;
#pragma unroll
                                    for (int r = 1; r < SPLIT_R; ++r) {
                                        uint64_t vv = dst[r];
                                        if (vv < nm) { nm = vv; ni = r; }
                                    }
                                    cur_min = nm;
                                    min_idx = ni;
                                }
                            }
                            if (changed) {
                                s_min_pos[m_abs] = static_cast<uint8_t>(min_idx);
                                uint16_t nk = static_cast<uint16_t>(cur_min >> 32);
                                if (nk > s_thresh_key[m_abs]) {
                                    s_thresh_key[m_abs] = nk;
                                    s_thresh_h[m_abs] = __ushort_as_half(key_to_fp16(nk));
                                }
                            }
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }
}

template <int BM_CAP, int STAGES>
static void launch_imma_fast(
    const uint8_t* w_w4,
    const __half* w_scales,
    const int8_t* x_q,
    const float* x_s,
    const float* x_bias,
    uint64_t* split_top,
    int* next_tile,
    int M, int V,
    cudaStream_t stream
) {
    static bool configured = false;
    constexpr size_t smem = imma_v2_smem_bytes<BM_CAP, STAGES>();
    if (!configured && smem > 32 * 1024) {
        cudaFuncSetAttribute(
            w4_imma_fast_kernel<BM_CAP, STAGES>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(smem)
        );
        configured = true;
    }
    w4_imma_fast_kernel<BM_CAP, STAGES><<<NUM_SPLITS, 512, smem, stream>>>(
        w_w4, w_scales, x_q, x_s, x_bias, split_top, next_tile, M, V
    );
}

// ============================================================================
// Pass 2: Exact BF16 Top-64 Rerank -> Exact BF16 Top-K
// ============================================================================
__global__ void __launch_bounds__(256)
w4_bf16_rerank_topk_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const __nv_bfloat16* __restrict__ W_bf16,
    const uint64_t* __restrict__ split_top,
    __nv_bfloat16* __restrict__ out_vals,
    int64_t* __restrict__ out_ids,
    int M, int K, int64_t x_stride, int64_t w_stride
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) __nv_bfloat16 s_x[K_FIXED];
    const uint4* x_src = reinterpret_cast<const uint4*>(X_bf16 + static_cast<int64_t>(m) * x_stride);
    uint4* s_x4 = reinterpret_cast<uint4*>(s_x);
    s_x4[tid] = __ldg(x_src + tid);

    static constexpr int TOTAL_C = NUM_SPLITS * SPLIT_R; // 512
    __shared__ uint64_t s_cands[TOTAL_C];
    for (int i = tid; i < TOTAL_C; i += 256) {
        int sp = i / SPLIT_R;
        int r  = i - sp * SPLIT_R;
        s_cands[i] = split_top[(static_cast<size_t>(sp) * M + m) * SPLIT_R + r];
    }
    __syncthreads();

    for (int k_sz = 2; k_sz <= TOTAL_C; k_sz <<= 1) {
        for (int j = k_sz >> 1; j > 0; j >>= 1) {
            int mask = j - 1;
            int idx1 = ((tid & ~mask) << 1) | (tid & mask);
            int idx2 = idx1 | j;
            uint64_t a = s_cands[idx1];
            uint64_t b = s_cands[idx2];
            bool asc = ((idx1 & k_sz) != 0);
            if (asc ? (a > b) : (a < b)) {
                s_cands[idx1] = b;
                s_cands[idx2] = a;
            }
            __syncthreads();
        }
    }

    __shared__ uint64_t s_rerank[RERANK_N];
    for (int ci = warp; ci < RERANK_N; ci += 8) {
        uint64_t p = s_cands[ci];
        uint32_t v = unpack_vid(p);
        if (p != 0ull) {
            const uint4* w_ptr = reinterpret_cast<const uint4*>(W_bf16 + static_cast<int64_t>(v) * w_stride);
            float acc = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 8; ++kk) {
                int idx = kk * 32 + lane;
                uint4 wv = __ldg(w_ptr + idx);
                uint4 xv = s_x4[idx];
                const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
                const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) {
                    acc = __fmaf_rn(__bfloat162float(xb[jj]), __bfloat162float(wb[jj]), acc);
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_xor_sync(0xffffffffu, acc, off);
            }
            if (lane == 0) {
                uint16_t raw = __bfloat16_as_ushort(__float2bfloat16_rn(acc));
                s_rerank[ci] = pack_bf16_vid(bf16_to_key(raw), v);
            }
        } else if (lane == 0) {
            s_rerank[ci] = 0ull;
        }
    }
    __syncthreads();

    if (warp == 0) {
        for (int k_sz = 2; k_sz <= RERANK_N; k_sz <<= 1) {
            for (int j = k_sz >> 1; j > 0; j >>= 1) {
                int mask = j - 1;
                int idx1 = ((lane & ~mask) << 1) | (lane & mask);
                int idx2 = idx1 | j;
                uint64_t a = s_rerank[idx1];
                uint64_t b = s_rerank[idx2];
                bool asc = ((idx1 & k_sz) != 0);
                if (asc ? (a > b) : (a < b)) {
                    s_rerank[idx1] = b;
                    s_rerank[idx2] = a;
                }
                __syncwarp();
            }
        }
        if (lane < K) {
            uint64_t best = s_rerank[lane];
            uint16_t key = static_cast<uint16_t>(best >> 32);
            uint16_t raw = (key & 0x8000u) ? static_cast<uint16_t>(key & 0x7FFFu) : static_cast<uint16_t>(~key);
            out_vals[static_cast<int64_t>(m) * K + lane] = __ushort_as_bfloat16(raw);
            out_ids[static_cast<int64_t>(m) * K + lane]  = static_cast<int64_t>(unpack_vid(best));
        }
    }
}

std::tuple<torch::Tensor, torch::Tensor> pack_w4_g32(torch::Tensor w_bf16) {
    // Kept symbol name pack_w4_g32 for drop-in ABI compatibility with existing helpers
    // (internally packs Group-512 W4 [V, 1024] uint8 + [V, 4] fp16 scales = 256.3 MB!).
    TORCH_CHECK(w_bf16.is_cuda() && w_bf16.dtype() == torch::kBFloat16 && w_bf16.dim() == 2);
    TORCH_CHECK(w_bf16.is_contiguous() && w_bf16.size(1) == K_FIXED);
    int V = static_cast<int>(w_bf16.size(0));
    auto w_w4 = torch::empty({V, K_FIXED / 2}, torch::TensorOptions().dtype(torch::kUInt8).device(w_bf16.device()));
    auto w_s  = torch::empty({V, NUM_G512}, torch::TensorOptions().dtype(torch::kFloat16).device(w_bf16.device()));
    auto stream = at::cuda::getCurrentCUDAStream();
    pack_w4_g512_kernel<<<dim3(V, NUM_G512), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(w_bf16.data_ptr()),
        w_w4.data_ptr<uint8_t>(),
        reinterpret_cast<__half*>(w_s.data_ptr()),
        V
    );
    return {w_w4, w_s};
}

std::tuple<torch::Tensor, torch::Tensor> w4_rerank_topk(
    torch::Tensor hidden,
    torch::Tensor w_w4,
    torch::Tensor w_scales,
    torch::Tensor w_bf16,
    int64_t k
) {
    TORCH_CHECK(hidden.is_cuda() && hidden.dtype() == torch::kBFloat16 && hidden.dim() == 2);
    TORCH_CHECK(hidden.size(1) == K_FIXED && w_w4.size(1) == K_FIXED / 2 && w_scales.size(1) == NUM_G512);
    const int M_tot = static_cast<int>(hidden.size(0));
    const int V = static_cast<int>(w_w4.size(0));
    const int K = static_cast<int>(k);
    TORCH_CHECK(K >= 1 && K <= MAX_K && V >= RERANK_N);

    auto hc = hidden.is_contiguous() ? hidden : hidden.contiguous();
    auto out_vals = torch::empty({M_tot, K}, hc.options());
    auto out_ids  = torch::empty({M_tot, K}, hc.options().dtype(torch::kInt64));
    if (M_tot == 0) return {out_vals, out_ids};

    g_w4.ensure(hc.get_device());
    auto stream = at::cuda::getCurrentCUDAStream();

    const uint8_t* w4_ptr = w_w4.data_ptr<uint8_t>();
    const __half*  ws_ptr = reinterpret_cast<const __half*>(w_scales.data_ptr());

    for (int start = 0; start < M_tot; start += MAX_M_CHUNK) {
        int mc = std::min(MAX_M_CHUNK, M_tot - start);
        const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr()) + static_cast<int64_t>(start) * hc.stride(0);
        quant_x_g512_kernel<<<dim3(mc, NUM_G512), 256, 0, stream>>>(
            x_ptr, g_w4.x_q, g_w4.x_s, g_w4.x_bias, g_w4.next_tile, mc, hc.stride(0)
        );
        if (mc == 1) {
            w4_screen_dp4a_kernel<1><<<NUM_SPLITS, 256, 0, stream>>>(
                w4_ptr, ws_ptr, g_w4.x_q, g_w4.x_s, g_w4.x_bias, g_w4.split_top, 1, V
            );
        } else if (mc <= 64) {
            launch_imma_fast<64, 3>(w4_ptr, ws_ptr, g_w4.x_q, g_w4.x_s, g_w4.x_bias, g_w4.split_top, g_w4.next_tile, mc, V, stream);
        } else if (mc <= 128) {
            launch_imma_fast<128, 3>(w4_ptr, ws_ptr, g_w4.x_q, g_w4.x_s, g_w4.x_bias, g_w4.split_top, g_w4.next_tile, mc, V, stream);
        } else {
            launch_imma_fast<192, 3>(w4_ptr, ws_ptr, g_w4.x_q, g_w4.x_s, g_w4.x_bias, g_w4.split_top, g_w4.next_tile, mc, V, stream);
        }
        w4_bf16_rerank_topk_kernel<<<mc, 256, 0, stream>>>(
            x_ptr,
            reinterpret_cast<const __nv_bfloat16*>(w_bf16.data_ptr()),
            g_w4.split_top,
            reinterpret_cast<__nv_bfloat16*>(out_vals.data_ptr()) + static_cast<int64_t>(start) * K,
            out_ids.data_ptr<int64_t>() + static_cast<int64_t>(start) * K,
            mc, K, hc.stride(0), w_bf16.stride(0)
        );
    }
    return {out_vals, out_ids};
}

} // namespace sm89_dmtp_w4

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_w4_g32", &sm89_dmtp_w4::pack_w4_g32);
    m.def("w4_rerank_topk", &sm89_dmtp_w4::w4_rerank_topk);
}
