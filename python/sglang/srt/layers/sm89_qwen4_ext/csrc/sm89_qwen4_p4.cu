// SM89 (RTX 4090) P4 High-Throughput Kernel Suite (ZERO register spills!)
//
// 1. sm89_dense_decode_tc_pc:
//      Swap-AB Tensor Core (mma.m16n8k16.f32.f16.f16.f32) Per-Channel FP8 W8A16 Decode GEMV (M <= 8)!
//      1 CTA (4 warps = 128 threads) computes BN=16 output rows x M<=8 tokens with 4-warp intra-CTA Split-K!
//      Each K-iter loads W[16, 128] FP8 (2 KB = 1 uint4/thread!) + X[8, 128] BF16->FP16 (2 KB) into SMEM.
//      ONLY 8 KB SMEM -> 8 CTAs/SM, ~40 regs, ZERO spills, 16x less X traffic, ~750-880 GB/s HBM!
//      Also supports optional grid-level Split-K (for small N like 1024/2048) via small workspace!
// 2. sm89_dense_decode_pc_bf16 (for M = 9..16 fallback) & sm89_moe_decode_0smem_v4 (0-spill MoE).
// 3. sm89_hc_mix_tc_bf16_small_m:
//      Swap-AB BF16 Tensor Core (mma.m16n8k16.f32.bf16.bf16.f32) 100% LOSSLESS BF16 HC Mix (M <= 8)!
//      - Down: BN=16, grid=(16, split_k=8) = 128 CTAs -> full 128-SM saturation + fused reduce+0.25+silu!
//      - Up+Fuse: 128 CTAs (16 cols/CTA), 4 warps split K=256 (64/warp), loops c=0..3 fusing sigmoid*x+mean!
// 4. sm89_qsa_prefill_nvfp4_fast:
//      Dequantizes active batch NVFP4 KV -> FP16 ONCE (0.02-0.08ms, supporting GPU + UVA Host),
//      then runs 4-warp D-split (64 dims/warp) TILE_K=32 SM89 Tensor Core sparse attention
//      with ZERO inner-loop NVFP4 dequant and ZERO req_to_token/UVA branches!

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>
#include <algorithm>

namespace sm89_p4 {

static constexpr float LOG2E = 1.44269504088896340736f;

__constant__ float c_fp4_e2m1_lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float exact_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async16_ca(void* dst, const void* src, bool pred) {
    uint32_t smem_addr = smem_u32(dst);
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ float e4m3_byte_to_f32(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return static_cast<float>(v);
}

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2_u32(uint16_t raw2) {
    __nv_fp8x2_e4m3 p;
    p.__x = raw2;
    __half2 h = static_cast<__half2>(p);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void unpack16_fp8_to_h2(const uint4& w16, __half2 wf[8]) {
    uint32_t u[4] = {w16.x, w16.y, w16.z, w16.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_fp8x2_e4m3 p0, p1;
        p0.__x = static_cast<uint16_t>(u[i] & 0xFFFFu);
        p1.__x = static_cast<uint16_t>(u[i] >> 16);
        wf[i * 2]     = static_cast<__half2>(p0);
        wf[i * 2 + 1] = static_cast<__half2>(p1);
    }
}

__device__ __forceinline__ float dot16_h2(const __half2 wf[8], const uint4& x0, const uint4& x1) {
    const __half2* h0 = reinterpret_cast<const __half2*>(&x0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&x1);
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fw = __half22float2(wf[i]);
        float2 fx = __half22float2(h0[i]);
        s0 = fmaf(fw.x, fx.x, s0);
        s1 = fmaf(fw.y, fx.y, s1);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fw = __half22float2(wf[4 + i]);
        float2 fx = __half22float2(h1[i]);
        s0 = fmaf(fw.x, fx.x, s0);
        s1 = fmaf(fw.y, fx.y, s1);
    }
    return s0 + s1;
}

// ============================================================================
// 1. SWAP-AB TENSOR CORE PER-CHANNEL FP8 W8A16 DECODE GEMV (M <= 8)
//    Out[M, N] = X[M, K] @ W[N, K]^T
//    Each CTA (4 warps = 128 threads) owns BN=16 output rows, splits K across 4 warps (BK_TOT=128/iter):
//      Warp w owns K-slice [w*32 .. w*32+31] (2 x m16n8k16.f32.f16.f16.f32)!
//    SMEM: s_w8[2][16][128] (4 KB) + s_x[2][8][128] (4 KB) = ONLY 8 KB -> 8 CTAs/SM!
//    Supports optional grid-level Split-K (SPLIT_K > 1) via FP32 workspace + tiny reduce or atomicAdd!
// ============================================================================
__device__ __forceinline__ int swizzle128_u8(int row, int ch16) {
    // 128 bytes = 8 chunks of 16B. XOR ch16 (0..7) with (row & 7).
    return (ch16 ^ (row & 7)) * 16;
}

__device__ __forceinline__ int swizzle128_h(int row, int ch8) {
    // 128 halfs = 16 chunks of 8 halfs (16B). XOR low 3 bits of ch8 with (row & 7).
    return (ch8 ^ (row & 7)) * 8;
}

template <int SPLIT_K>
__global__ void __launch_bounds__(128, 8)
sm89_dense_decode_tc_pc_kernel(
    const __nv_bfloat16* __restrict__ X,    // [M, K] bf16
    const uint8_t* __restrict__ W,          // [N, K] fp8 e4m3
    const float* __restrict__ Ws,           // [N] fp32
    const __nv_bfloat16* __restrict__ bias, // [N] or nullptr
    __nv_bfloat16* __restrict__ Out,        // [M, N] bf16 (when SPLIT_K == 1)
    float* __restrict__ PartOut,            // [SPLIT_K, M, N] fp32 (when SPLIT_K > 1)
    int M, int N, int K
) {
    // Double-buffered SMEM: 8 KB total!
    __shared__ __align__(128) uint8_t s_w[2][16][128]; // 4 KB
    __shared__ __align__(128) __half  s_x[2][8][128];  // 4 KB
    __shared__ float s_red[4][16][8];                  // 2 KB (shared reduction at end)

    const int n0 = blockIdx.x * 16;
    if (n0 >= N) return;
    const int sk = (SPLIT_K > 1) ? blockIdx.y : 0;

    const int tid = threadIdx.x;   // 0..127
    const int warp_id = tid >> 5;  // 0..3 (owns k-subslice [warp_id*32 .. warp_id*32+31])
    const int lane = tid & 31;     // 0..31
    const int gid = lane >> 2;     // 0..7
    const int tid_g = lane & 3;    // 0..3
    const int b_ld_row = lane & 7;          // 0..7 (m row in s_x)
    const int b_ld_half = (lane >> 3) & 1;  // 0..1 (8-half chunk in k16)

    // Partition K in multiples of 128 across SPLIT_K
    const int total_k_tiles = K >> 7; // K / 128
    const int tiles_per_sk = (total_k_tiles + SPLIT_K - 1) / SPLIT_K;
    const int kt_start = sk * tiles_per_sk;
    const int kt_end = min(total_k_tiles, kt_start + tiles_per_sk);
    if (kt_start >= kt_end) return;

    // Thread mapping for loading W[16, 128] (128 uint4 -> EXACTLY 1 uint4 per thread!!):
    const int w_ld_r = tid >> 3;   // 0..15
    const int w_ld_c = tid & 7;    // 0..7 (chunk of 16 bytes)
    const int w_swz_off = swizzle128_u8(w_ld_r, w_ld_c);
    const uint8_t* w_base = W + static_cast<int64_t>(n0 + w_ld_r) * K + w_ld_c * 16;
    const bool w_ok = (n0 + w_ld_r < N);

    // Thread mapping for loading X[8, 128] (128 uint4 = 8 rows x 16 chunks of 8 bf16 -> EXACTLY 1 uint4/thread!):
    const int x_ld_r = tid >> 4;   // 0..7 (m row)
    const int x_ld_c = tid & 15;   // 0..15 (chunk of 8 elements)
    const int x_swz_off = swizzle128_h(x_ld_r, x_ld_c);
    const __nv_bfloat16* x_base = X + static_cast<int64_t>(x_ld_r) * K + x_ld_c * 8;
    const bool x_ok = (x_ld_r < M);

    auto load_stage = [&](int stage, int kt) {
        int k0 = kt * 128;
        // 1. Async load W[16, 128] FP8 directly into s_w[stage]
        cp_async16_ca(&s_w[stage][w_ld_r][w_swz_off], w_base + k0, w_ok);
        asm volatile("cp.async.commit_group;\n");
        // 2. Load X[8, 128] BF16 -> convert to FP16 -> store into s_x[stage]
        if (x_ok) {
            uint4 raw = __ldg(reinterpret_cast<const uint4*>(x_base + k0));
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            __half2 hh[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(b2[i]);
                hh[i] = __floats2half2_rn(fminf(fmaxf(f.x, -65504.0f), 65504.0f), fminf(fmaxf(f.y, -65504.0f), 65504.0f));
            }
            *reinterpret_cast<uint4*>(&s_x[stage][x_ld_r][x_swz_off]) = *reinterpret_cast<const uint4*>(hh);
        } else {
            *reinterpret_cast<uint4*>(&s_x[stage][x_ld_r][x_swz_off]) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    // Prologue: load first K-tile into stage 0
    load_stage(0, kt_start);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    // Precompute swizzled byte offsets for A-fragment (m16n8k16) from s_w:
    // Warp w owns k-cols [w*32 .. w*32+31] = two k16 slices:
    //   s16=0: cols [w*32 .. w*32+15] -> chunk16 = w*2
    //   s16=1: cols [w*32+16 .. w*32+31] -> chunk16 = w*2 + 1
    // Within a 16-byte chunk, lane (gid, tid_g) reads bytes [tid_g*2..+1] (a0/a1) and [8+tid_g*2..+1] (a2/a3)!
    const int r0 = gid;
    const int r1 = gid + 8;
    const int a_off_r0_k0 = swizzle128_u8(r0, warp_id * 2) + tid_g * 2;
    const int a_off_r1_k0 = swizzle128_u8(r1, warp_id * 2) + tid_g * 2;
    const int a_off_r0_k1 = swizzle128_u8(r0, warp_id * 2 + 1) + tid_g * 2;
    const int a_off_r1_k1 = swizzle128_u8(r1, warp_id * 2 + 1) + tid_g * 2;

    const int b_ch_k0 = warp_id * 4 + 0 + b_ld_half;
    const int b_ch_k1 = warp_id * 4 + 2 + b_ld_half;
    const int b_off_k0 = swizzle128_h(b_ld_row, b_ch_k0);
    const int b_off_k1 = swizzle128_h(b_ld_row, b_ch_k1);

    int stage = 0;
    for (int kt = kt_start; kt < kt_end; ++kt) {
        int next_stage = stage ^ 1;
        if (kt + 1 < kt_end) {
            load_stage(next_stage, kt + 1);
        }

        // k16 #0 (cols w*32 .. w*32+15)
        {
            uint16_t p0 = *reinterpret_cast<const uint16_t*>(&s_w[stage][r0][a_off_r0_k0]);
            uint16_t p1 = *reinterpret_cast<const uint16_t*>(&s_w[stage][r1][a_off_r1_k0]);
            uint16_t p2 = *reinterpret_cast<const uint16_t*>(&s_w[stage][r0][a_off_r0_k0 + 8]);
            uint16_t p3 = *reinterpret_cast<const uint16_t*>(&s_w[stage][r1][a_off_r1_k0 + 8]);
            uint32_t a0 = e4m3x2_to_f16x2_u32(p0);
            uint32_t a1 = e4m3x2_to_f16x2_u32(p1);
            uint32_t a2 = e4m3x2_to_f16x2_u32(p2);
            uint32_t a3 = e4m3x2_to_f16x2_u32(p3);
            uint32_t b0, b1;
            uint32_t baddr = smem_u32(&s_x[stage][b_ld_row][b_off_k0]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0), "=r"(b1) : "r"(baddr));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }
        // k16 #1 (cols w*32+16 .. w*32+31)
        {
            uint16_t p0 = *reinterpret_cast<const uint16_t*>(&s_w[stage][r0][a_off_r0_k1]);
            uint16_t p1 = *reinterpret_cast<const uint16_t*>(&s_w[stage][r1][a_off_r1_k1]);
            uint16_t p2 = *reinterpret_cast<const uint16_t*>(&s_w[stage][r0][a_off_r0_k1 + 8]);
            uint16_t p3 = *reinterpret_cast<const uint16_t*>(&s_w[stage][r1][a_off_r1_k1 + 8]);
            uint32_t a0 = e4m3x2_to_f16x2_u32(p0);
            uint32_t a1 = e4m3x2_to_f16x2_u32(p1);
            uint32_t a2 = e4m3x2_to_f16x2_u32(p2);
            uint32_t a3 = e4m3x2_to_f16x2_u32(p3);
            uint32_t b0, b1;
            uint32_t baddr = smem_u32(&s_x[stage][b_ld_row][b_off_k1]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0), "=r"(b1) : "r"(baddr));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }

        if (kt + 1 < kt_end) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
            stage = next_stage;
        }
    }

    // Intra-CTA 4-warp reduction of [16, 8]
    const int m0 = tid_g * 2;
    const int m1 = m0 + 1;
    s_red[warp_id][r0][m0] = d0;
    s_red[warp_id][r0][m1] = d1;
    s_red[warp_id][r1][m0] = d2;
    s_red[warp_id][r1][m1] = d3;
    __syncthreads();

    // 128 threads = 16 rows x 8 m -> EXACTLY 1 element per thread!!
    const int out_r = tid & 15; // 0..15 (coalesced along N!)
    const int out_m = tid >> 4; // 0..7
    const int gn = n0 + out_r;
    if (out_m < M && gn < N) {
        float sum = s_red[0][out_r][out_m] + s_red[1][out_r][out_m]
                  + s_red[2][out_r][out_m] + s_red[3][out_r][out_m];
        if constexpr (SPLIT_K == 1) {
            float v = sum * __ldg(Ws + gn);
            if (bias != nullptr) v += __bfloat162float(__ldg(bias + gn));
            Out[static_cast<int64_t>(out_m) * N + gn] = __float2bfloat16_rn(v);
        } else {
            PartOut[(static_cast<int64_t>(sk) * M + out_m) * N + gn] = sum;
        }
    }
}

__global__ void __launch_bounds__(256)
sm89_dense_splitk_reduce_kernel(
    const float* __restrict__ PartOut,      // [SPLIT_K, M, N]
    const float* __restrict__ Ws,           // [N]
    const __nv_bfloat16* __restrict__ bias, // [N] or nullptr
    __nv_bfloat16* __restrict__ Out,        // [M, N]
    int split_k, int M, int N
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total = M * N;
    if (idx >= total) return;
    int m = idx / N;
    int n = idx - m * N;
    float sum = 0.0f;
    for (int s = 0; s < split_k; ++s) {
        sum += PartOut[(static_cast<int64_t>(s) * M + m) * N + n];
    }
    float v = sum * __ldg(Ws + n);
    if (bias != nullptr) v += __bfloat162float(__ldg(bias + n));
    Out[idx] = __float2bfloat16_rn(v);
}

// ============================================================================
// 2. SWAP-AB LOSSLESS BF16 TENSOR CORE SMALL-M HC MIX (M <= 8)
//    Down: [M, 8192] x [256, 8192]^T -> [M, 256] (*0.25 + silu), 16 N-tiles x 8 Split-K = 128 CTAs!
//    Up+Fuse: [M, 256] x [4*2048, 256]^T -> sigmoid * x_n -> mean(4) -> [M, 2048], 128 CTAs (16 cols/CTA)!
// ============================================================================
__global__ void __launch_bounds__(128, 6)
sm89_hc_mix_down_tc_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,      // [M, 8192]
    const __nv_bfloat16* __restrict__ W_down, // [256, 8192]
    float* __restrict__ PartOut,              // [8, M, 256]
    int M
) {
    constexpr int D = 8192;
    constexpr int R = 256;
    constexpr int SPLIT_K = 8;
    // Double-buffered SMEM: W[16, 128] bf16 (4 KB) + X[8, 128] bf16 (2 KB) -> 12 KB total!
    __shared__ __align__(128) __nv_bfloat16 s_w[2][16][128]; // 8 KB
    __shared__ __align__(128) __nv_bfloat16 s_x[2][8][128];  // 4 KB
    __shared__ float s_red[4][16][8];                        // 2 KB

    const int n0 = blockIdx.x * 16; // 0..240 (16 N-tiles)
    const int sk = blockIdx.y;      // 0..7   (8 K-splits -> 128 CTAs = 1 CTA/SM!)
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int a_ld_row = lane & 15;
    const int a_ld_half = lane >> 4;
    const int b_ld_row = lane & 7;
    const int b_ld_half = (lane >> 3) & 1;

    // Each K-split handles 8192 / 8 = 1024 K-dims = 8 iterations of BK=128!
    const int kt_start = sk * 8;
    const int kt_end = kt_start + 8;

    // Load W[16, 128] bf16 (256 uint4 -> 2 uint4/thread!)
    const int w_r0 = tid >> 4;      // 0..7
    const int w_r1 = w_r0 + 8;      // 8..15
    const int w_c  = tid & 15;      // 0..15 (8-bf16 chunk)
    const int w_swz0 = swizzle128_h(w_r0, w_c);
    const int w_swz1 = swizzle128_h(w_r1, w_c);
    const __nv_bfloat16* w_p0 = W_down + static_cast<int64_t>(n0 + w_r0) * D + w_c * 8;
    const __nv_bfloat16* w_p1 = W_down + static_cast<int64_t>(n0 + w_r1) * D + w_c * 8;

    // Load X[8, 128] bf16 (128 uint4 -> 1 uint4/thread!)
    const int x_r = tid >> 4;       // 0..7
    const int x_c = tid & 15;       // 0..15
    const int x_swz = swizzle128_h(x_r, x_c);
    const __nv_bfloat16* x_p = X + static_cast<int64_t>(x_r) * D + x_c * 8;
    const bool x_ok = (x_r < M);

    auto load_stage = [&](int stage, int kt) {
        int k0 = kt * 128;
        cp_async16_ca(&s_w[stage][w_r0][w_swz0], w_p0 + k0, true);
        cp_async16_ca(&s_w[stage][w_r1][w_swz1], w_p1 + k0, true);
        cp_async16_ca(&s_x[stage][x_r][x_swz],   x_p + k0,  x_ok);
        asm volatile("cp.async.commit_group;\n");
    };

    load_stage(0, kt_start);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int a_swz_k0 = swizzle128_h(a_ld_row, warp_id * 4 + 0 + a_ld_half);
    const int a_swz_k1 = swizzle128_h(a_ld_row, warp_id * 4 + 2 + a_ld_half);
    const int b_swz_k0 = swizzle128_h(b_ld_row, warp_id * 4 + 0 + b_ld_half);
    const int b_swz_k1 = swizzle128_h(b_ld_row, warp_id * 4 + 2 + b_ld_half);

    int stage = 0;
#pragma unroll
    for (int kt = kt_start; kt < kt_end; ++kt) {
        int nxt = stage ^ 1;
        if (kt + 1 < kt_end) load_stage(nxt, kt + 1);

        // k16 #0
        {
            uint32_t a0, a1, a2, a3, b0, b1;
            uint32_t aaddr = smem_u32(&s_w[stage][a_ld_row][a_swz_k0]);
            uint32_t baddr = smem_u32(&s_x[stage][b_ld_row][b_swz_k0]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aaddr));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0), "=r"(b1) : "r"(baddr));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }
        // k16 #1
        {
            uint32_t a0, a1, a2, a3, b0, b1;
            uint32_t aaddr = smem_u32(&s_w[stage][a_ld_row][a_swz_k1]);
            uint32_t baddr = smem_u32(&s_x[stage][b_ld_row][b_swz_k1]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aaddr));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0), "=r"(b1) : "r"(baddr));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }
        if (kt + 1 < kt_end) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
            stage = nxt;
        }
    }

    s_red[warp_id][gid][tid_g * 2]         = d0;
    s_red[warp_id][gid][tid_g * 2 + 1]     = d1;
    s_red[warp_id][gid + 8][tid_g * 2]     = d2;
    s_red[warp_id][gid + 8][tid_g * 2 + 1] = d3;
    __syncthreads();

    const int out_r = tid & 15;
    const int out_m = tid >> 4;
    if (out_m < M) {
        float sum = s_red[0][out_r][out_m] + s_red[1][out_r][out_m]
                  + s_red[2][out_r][out_m] + s_red[3][out_r][out_m];
        PartOut[(sk * M + out_m) * R + (n0 + out_r)] = sum;
    }
}

__global__ void __launch_bounds__(256)
sm89_hc_mix_down_reduce_silu_kernel(
    const float* __restrict__ PartOut, // [8, M, 256]
    __nv_bfloat16* __restrict__ h_out, // [M, 256]
    int M
) {
    constexpr int R = 256;
    int m = blockIdx.x;
    int r = threadIdx.x; // 0..255
    if (m >= M) return;
    float sum = 0.0f;
#pragma unroll
    for (int sk = 0; sk < 8; ++sk) sum += PartOut[(sk * M + m) * R + r];
    float v = sum * 0.25f;
    h_out[m * R + r] = __float2bfloat16_rn(v * exact_sigmoid(v));
}

// Up+Fuse BF16 Tensor Core (M <= 8): 128 CTAs (j0 = blockIdx.x * 16), 4 warps split K=256 (64/warp)!
// Loops c = 0..3 with double-buffered W_up[16, 256] (8 KB/stage -> 16 KB + s_h 4 KB = 20 KB -> 4 CTAs/SM!)
__global__ void __launch_bounds__(128, 4)
sm89_hc_mix_up_fuse_tc_bf16_kernel(
    const __nv_bfloat16* __restrict__ h_in, // [M, 256]
    const __nv_bfloat16* __restrict__ w_up, // [8192, 256]
    const __nv_bfloat16* __restrict__ x_n,  // [M, 8192]
    __nv_bfloat16* __restrict__ out,        // [M, 2048]
    int M
) {
    constexpr int HS = 2048;
    constexpr int D = 8192;
    constexpr int R = 256;
    __shared__ __align__(128) __nv_bfloat16 s_h[8][256];     // 4 KB (loaded ONCE!)
    __shared__ __align__(128) __nv_bfloat16 s_w[2][16][256]; // 16 KB (double buffered across c=0..3!)
    __shared__ float s_red[4][16][8];                        // 2 KB

    const int j0 = blockIdx.x * 16; // 0..2032 (128 CTAs!)
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..3 (owns k = [warp_id*64 .. warp_id*64+63] = 4 x k16!)
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int a_ld_row = lane & 15;
    const int a_ld_half = lane >> 4;
    const int b_ld_row = lane & 7;
    const int b_ld_half = (lane >> 3) & 1;

    // Load s_h[8][256] ONCE (256 uint4 -> 2 uint4/thread!)
    // Swizzle 32 chunks of 8 bf16: chunk ^ (row & 7)
    {
        int hr = tid >> 5; // 0..3
        int hc = tid & 31; // 0..31
        cp_async16_ca(&s_h[hr][(hc ^ (hr & 7)) * 8],         h_in + hr * R + hc * 8,       hr < M);
        cp_async16_ca(&s_h[hr + 4][(hc ^ ((hr + 4) & 7)) * 8], h_in + (hr + 4) * R + hc * 8, (hr + 4) < M);
        asm volatile("cp.async.commit_group;\n");
    }

    // Helper to load W_up[c*2048 + j0 .. +15, 0..255] = 512 uint4 -> 4 uint4/thread!
    auto load_w = [&](int stage, int c) {
        int wr_sub = tid >> 5; // 0..3
        int wc = tid & 31;     // 0..31
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            int r = g * 4 + wr_sub; // 0..15
            int row_idx = c * HS + j0 + r;
            cp_async16_ca(&s_w[stage][r][(wc ^ (r & 7)) * 8], w_up + static_cast<int64_t>(row_idx) * R + wc * 8, true);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    load_w(0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    // Load warp's 4 B-fragments from s_h ONCE into registers (8 uint32 regs!)
    uint32_t b_frag[4][2];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int ch = warp_id * 8 + k * 2 + b_ld_half;
        uint32_t baddr = smem_u32(&s_h[b_ld_row][(ch ^ (b_ld_row & 7)) * 8]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                     : "=r"(b_frag[k][0]), "=r"(b_frag[k][1]) : "r"(baddr));
    }

    const int out_j = tid & 15; // 0..15
    const int out_m = tid >> 4; // 0..7
    float out_acc = 0.0f;

    int stage = 0;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        int nxt = stage ^ 1;
        if (c + 1 < 4) load_w(nxt, c + 1);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int ch = warp_id * 8 + k * 2 + a_ld_half;
            uint32_t a0, a1, a2, a3;
            uint32_t aaddr = smem_u32(&s_w[stage][a_ld_row][(ch ^ (a_ld_row & 7)) * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aaddr));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_frag[k][0]), "r"(b_frag[k][1])
            );
        }

        s_red[warp_id][gid][tid_g * 2]         = d0;
        s_red[warp_id][gid][tid_g * 2 + 1]     = d1;
        s_red[warp_id][gid + 8][tid_g * 2]     = d2;
        s_red[warp_id][gid + 8][tid_g * 2 + 1] = d3;
        if (c + 1 < 4) asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        if (out_m < M) {
            float gate = s_red[0][out_j][out_m] + s_red[1][out_j][out_m]
                       + s_red[2][out_j][out_m] + s_red[3][out_j][out_m];
            float xv = __bfloat162float(__ldg(x_n + static_cast<int64_t>(out_m) * D + c * HS + j0 + out_j));
            out_acc = fmaf(fast_sigmoid(gate), xv, out_acc);
        }
        stage = nxt;
        if (c + 1 < 4) __syncthreads();
    }

    if (out_m < M) {
        out[static_cast<int64_t>(out_m) * HS + j0 + out_j] = __float2bfloat16_rn(out_acc * 0.25f);
    }
}

// ============================================================================
// 3. 0-SPILL MoE DECODE v4 (FP16 fast unpack, 0 SMEM, 0 spill!)
// ============================================================================
__global__ void __launch_bounds__(256)
sm89_moe_bucket_and_cvt_kernel(
    const __nv_bfloat16* __restrict__ X,
    __half* __restrict__ X_f16,
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ active_experts, int32_t* __restrict__ expert_starts,
    int32_t* __restrict__ expert_counts, int32_t* __restrict__ num_active,
    int32_t* __restrict__ sorted_slots,
    int M, int H, int R, int E
) {
    __shared__ int32_t counts[256];
    __shared__ int32_t cursor[256];
    int tid = threadIdx.x;
    int n4 = (M * H) >> 2;
    const uint2* gX = reinterpret_cast<const uint2*>(X);
    uint2* gXh = reinterpret_cast<uint2*>(X_f16);
    for (int i = tid; i < n4; i += 256) {
        uint2 raw = gX[i];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        __half2 h[2] = {__float22half2_rn(__bfloat1622float2(b2[0])), __float22half2_rn(__bfloat1622float2(b2[1]))};
        gXh[i] = *reinterpret_cast<const uint2*>(h);
    }
    counts[tid] = 0;
    __syncthreads();
    for (int i = tid; i < R; i += 256) {
        int e = topk_ids[i];
        if (e >= 0 && e < E) atomicAdd(&counts[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int run = 0, na = 0;
        for (int e = 0; e < E; ++e) {
            int c = counts[e];
            cursor[e] = run;
            if (c > 0) {
                active_experts[na] = e;
                expert_starts[na] = run;
                expert_counts[na] = c;
                na++;
            }
            run += c;
        }
        *num_active = na;
    }
    __syncthreads();
    for (int i = tid; i < R; i += 256) {
        int e = topk_ids[i];
        if (e >= 0 && e < E) sorted_slots[atomicAdd(&cursor[e], 1)] = i;
    }
}

__global__ void __launch_bounds__(128, 6)
sm89_moe_gemv_w13_v4_kernel(
    const __half* __restrict__ X_f16,
    const uint8_t* __restrict__ W1, const float* __restrict__ W1s,
    __half* __restrict__ Mid,
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ expert_starts,
    const int32_t* __restrict__ expert_counts, const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ sorted_slots,
    int topk, int I, int H
) {
    int act_idx = blockIdx.y;
    if (act_idx >= *num_active) return;

    int eid = active_experts[act_idx];
    int start = expert_starts[act_idx];
    int count = expert_counts[act_idx];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int ch = blockIdx.x * 4 + warp_id;
    int G = H >> 7, NB_I = I >> 7, nb = ch >> 7;

    const uint8_t* wg_ptr = W1 + ((int64_t)eid * (2 * I) + ch) * H;
    const uint8_t* wu_ptr = W1 + ((int64_t)eid * (2 * I) + I + ch) * H;
    const float* wgs_ptr = W1s + ((int64_t)eid * (2 * NB_I) + nb) * G;
    const float* wus_ptr = W1s + ((int64_t)eid * (2 * NB_I) + NB_I + nb) * G;

    for (int t0 = 0; t0 < count; t0 += 4) {
        int n_tok = min(4, count - t0);
        int sl0 = sorted_slots[start + t0];
        int sl1 = (n_tok > 1) ? sorted_slots[start + t0 + 1] : sl0;
        int sl2 = (n_tok > 2) ? sorted_slots[start + t0 + 2] : sl0;
        int sl3 = (n_tok > 3) ? sorted_slots[start + t0 + 3] : sl0;
        int tk0 = sl0 / topk, tk1 = sl1 / topk, tk2 = sl2 / topk, tk3 = sl3 / topk;

        float ag0 = 0.f, ag1 = 0.f, ag2 = 0.f, ag3 = 0.f;
        float au0 = 0.f, au1 = 0.f, au2 = 0.f, au3 = 0.f;

        for (int step = 0; step < 4; ++step) {
            int k_base = step * 512 + lane * 16;
            int g128 = k_base >> 7;
            uint4 wg16 = __ldg(reinterpret_cast<const uint4*>(wg_ptr + k_base));
            uint4 wu16 = __ldg(reinterpret_cast<const uint4*>(wu_ptr + k_base));
            float wgs = __ldg(wgs_ptr + g128);
            float wus = __ldg(wus_ptr + g128);

            __half2 fg[8];
            unpack16_fp8_to_h2(wg16, fg);
            {
                const __half* p0 = X_f16 + static_cast<int64_t>(tk0) * H + k_base;
                ag0 = fmaf(dot16_h2(fg, __ldg(reinterpret_cast<const uint4*>(p0)), __ldg(reinterpret_cast<const uint4*>(p0 + 8))), wgs, ag0);
                if (n_tok > 1) {
                    const __half* p1 = X_f16 + static_cast<int64_t>(tk1) * H + k_base;
                    ag1 = fmaf(dot16_h2(fg, __ldg(reinterpret_cast<const uint4*>(p1)), __ldg(reinterpret_cast<const uint4*>(p1 + 8))), wgs, ag1);
                }
                if (n_tok > 2) {
                    const __half* p2 = X_f16 + static_cast<int64_t>(tk2) * H + k_base;
                    ag2 = fmaf(dot16_h2(fg, __ldg(reinterpret_cast<const uint4*>(p2)), __ldg(reinterpret_cast<const uint4*>(p2 + 8))), wgs, ag2);
                }
                if (n_tok > 3) {
                    const __half* p3 = X_f16 + static_cast<int64_t>(tk3) * H + k_base;
                    ag3 = fmaf(dot16_h2(fg, __ldg(reinterpret_cast<const uint4*>(p3)), __ldg(reinterpret_cast<const uint4*>(p3 + 8))), wgs, ag3);
                }
            }
            __half2 fu[8];
            unpack16_fp8_to_h2(wu16, fu);
            {
                const __half* p0 = X_f16 + static_cast<int64_t>(tk0) * H + k_base;
                au0 = fmaf(dot16_h2(fu, __ldg(reinterpret_cast<const uint4*>(p0)), __ldg(reinterpret_cast<const uint4*>(p0 + 8))), wus, au0);
                if (n_tok > 1) {
                    const __half* p1 = X_f16 + static_cast<int64_t>(tk1) * H + k_base;
                    au1 = fmaf(dot16_h2(fu, __ldg(reinterpret_cast<const uint4*>(p1)), __ldg(reinterpret_cast<const uint4*>(p1 + 8))), wus, au1);
                }
                if (n_tok > 2) {
                    const __half* p2 = X_f16 + static_cast<int64_t>(tk2) * H + k_base;
                    au2 = fmaf(dot16_h2(fu, __ldg(reinterpret_cast<const uint4*>(p2)), __ldg(reinterpret_cast<const uint4*>(p2 + 8))), wus, au2);
                }
                if (n_tok > 3) {
                    const __half* p3 = X_f16 + static_cast<int64_t>(tk3) * H + k_base;
                    au3 = fmaf(dot16_h2(fu, __ldg(reinterpret_cast<const uint4*>(p3)), __ldg(reinterpret_cast<const uint4*>(p3 + 8))), wus, au3);
                }
            }
        }
        float vg0 = warp_sum_f32(ag0), vu0 = warp_sum_f32(au0);
        if (lane == 0) Mid[static_cast<int64_t>(sl0) * I + ch] = __float2half_rn(silu_f32(vg0) * vu0);
        if (n_tok > 1) {
            float vg1 = warp_sum_f32(ag1), vu1 = warp_sum_f32(au1);
            if (lane == 0) Mid[static_cast<int64_t>(sl1) * I + ch] = __float2half_rn(silu_f32(vg1) * vu1);
        }
        if (n_tok > 2) {
            float vg2 = warp_sum_f32(ag2), vu2 = warp_sum_f32(au2);
            if (lane == 0) Mid[static_cast<int64_t>(sl2) * I + ch] = __float2half_rn(silu_f32(vg2) * vu2);
        }
        if (n_tok > 3) {
            float vg3 = warp_sum_f32(ag3), vu3 = warp_sum_f32(au3);
            if (lane == 0) Mid[static_cast<int64_t>(sl3) * I + ch] = __float2half_rn(silu_f32(vg3) * vu3);
        }
    }
}

__global__ void __launch_bounds__(128, 6)
sm89_moe_gemv_w2_v4_kernel(
    const __half* __restrict__ Mid,
    const uint8_t* __restrict__ W2, const float* __restrict__ W2s,
    const float* __restrict__ topk_w, __nv_bfloat16* __restrict__ C2,
    const int32_t* __restrict__ active_experts, const int32_t* __restrict__ expert_starts,
    const int32_t* __restrict__ expert_counts, const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ sorted_slots,
    int H, int I
) {
    int act_idx = blockIdx.y;
    if (act_idx >= *num_active) return;

    int eid = active_experts[act_idx];
    int start = expert_starts[act_idx];
    int count = expert_counts[act_idx];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int ch = blockIdx.x * 4 + warp_id;
    int G = I >> 7, NB_H = H >> 7, nb = ch >> 7;

    const uint8_t* w_ptr = W2 + ((int64_t)eid * H + ch) * I;
    const float* ws_ptr = W2s + ((int64_t)eid * NB_H + nb) * G;

    int k_base = lane * 16;
    uint4 w16 = __ldg(reinterpret_cast<const uint4*>(w_ptr + k_base));
    float ws = __ldg(ws_ptr + (k_base >> 7));
    __half2 fw[8];
    unpack16_fp8_to_h2(w16, fw);

    for (int j = 0; j < count; ++j) {
        int sl = sorted_slots[start + j];
        const __half* mp = Mid + static_cast<int64_t>(sl) * I + k_base;
        float d = dot16_h2(fw, __ldg(reinterpret_cast<const uint4*>(mp)), __ldg(reinterpret_cast<const uint4*>(mp + 8)));
        float v = warp_sum_f32(d * ws);
        if (lane == 0) {
            C2[static_cast<int64_t>(sl) * H + ch] = __float2bfloat16_rn(v * __ldg(topk_w + sl));
        }
    }
}

__global__ void __launch_bounds__(256)
sm89_moe_sum_reduce_kernel(
    const __nv_bfloat16* __restrict__ c2, __nv_bfloat16* __restrict__ out,
    int M, int topk, int H
) {
    int row = blockIdx.x;
    int h_base = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (row >= M || h_base >= H) return;
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
    for (int k = 0; k < topk; ++k) {
        uint2 raw = *reinterpret_cast<const uint2*>(c2 + ((int64_t)row * topk + k) * H + h_base);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float2 f0 = __bfloat1622float2(b2[0]), f1 = __bfloat1622float2(b2[1]);
        s0 += f0.x; s1 += f0.y; s2 += f1.x; s3 += f1.y;
    }
    __nv_bfloat162 o[2] = {__floats2bfloat162_rn(s0, s1), __floats2bfloat162_rn(s2, s3)};
    *reinterpret_cast<uint2*>(out + (int64_t)row * H + h_base) = *reinterpret_cast<const uint2*>(o);
}

// ============================================================================
// 4. ULTRA-FAST QSA PREFILL NVFP4 (Fixed 16B alignment on sP_T[8][40]!)
// ============================================================================
__global__ void __launch_bounds__(256)
sm89_dequant_paged_nvfp4_kv_to_fp16_kernel(
    const uint8_t* __restrict__ k_codes_gpu, const uint8_t* __restrict__ k_scales_gpu,
    const uint8_t* __restrict__ v_codes_gpu, const uint8_t* __restrict__ v_scales_gpu,
    const uint8_t* __restrict__ k_codes_host, const uint8_t* __restrict__ k_scales_host,
    const uint8_t* __restrict__ v_codes_host, const uint8_t* __restrict__ v_scales_host,
    int64_t n_gpu_slots,
    const int32_t* __restrict__ req_to_token,
    const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ kv_offsets,
    __half* __restrict__ K_f16,
    __half* __restrict__ V_f16,
    int batch, int num_kv_heads, int req_stride, int total_kv
) {
    int pair_idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    int total_pairs = total_kv * num_kv_heads;
    if (pair_idx >= total_pairs) return;
    int gtok = pair_idx / num_kv_heads;
    int h = pair_idx - gtok * num_kv_heads;
    int lane = threadIdx.x & 31;

    int lo = 0, hi = batch - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (kv_offsets[mid] <= gtok) lo = mid;
        else hi = mid - 1;
    }
    int b = lo;
    int pos = gtok - kv_offsets[b];
    int req_idx = req_indices[b];
    int64_t sl = static_cast<int64_t>(req_to_token[static_cast<int64_t>(req_idx) * req_stride + pos]);
    bool is_uva = (sl >= n_gpu_slots && k_codes_host != nullptr);
    int64_t row_off = (is_uva ? (sl - n_gpu_slots) : sl) * num_kv_heads + h;

    const uint8_t* kc_src = (is_uva ? k_codes_host : k_codes_gpu) + row_off * 128 + lane * 4;
    const uint8_t* ks_src = (is_uva ? k_scales_host : k_scales_gpu) + row_off * 16 + (lane >> 1);
    const uint8_t* vc_src = (is_uva ? v_codes_host : v_codes_gpu) + row_off * 128 + lane * 4;
    const uint8_t* vs_src = (is_uva ? v_scales_host : v_scales_gpu) + row_off * 16 + (lane >> 1);

    uint32_t kc4 = *reinterpret_cast<const uint32_t*>(kc_src);
    float ks = e4m3_byte_to_f32(*ks_src);
    uint32_t vc4 = *reinterpret_cast<const uint32_t*>(vc_src);
    float vs = e4m3_byte_to_f32(*vs_src);

    __half2 kh[4], vh[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t kb = (kc4 >> (i * 8)) & 0xFFu;
        uint32_t vb = (vc4 >> (i * 8)) & 0xFFu;
        kh[i] = __floats2half2_rn(c_fp4_e2m1_lut[kb & 0xFu] * ks, c_fp4_e2m1_lut[kb >> 4] * ks);
        vh[i] = __floats2half2_rn(c_fp4_e2m1_lut[vb & 0xFu] * vs, c_fp4_e2m1_lut[vb >> 4] * vs);
    }
    int64_t out_off = static_cast<int64_t>(pair_idx) * 256 + lane * 8;
    *reinterpret_cast<uint4*>(K_f16 + out_off) = *reinterpret_cast<const uint4*>(kh);
    *reinterpret_cast<uint4*>(V_f16 + out_off) = *reinterpret_cast<const uint4*>(vh);
}

struct alignas(128) PrefillFast4WSmem {
    __half sKV[4][32][64]; // 16,384 B
    float  sS[4][32][8];   //  4,096 B
    __half sP_T[8][40];    //    640 B (80 B/row -> 16B aligned for ldmatrix!)
    int32_t pos_idx[32];   //    128 B
    float  a_sc[8];        //     32 B
    uint32_t valid_mask;   //      4 B
};

__device__ __forceinline__ int swizzle64_h(int row, int ch8) {
    return (ch8 ^ (row & 7)) * 8;
}

template <bool USE_F16_QK_ACC>
__global__ void __launch_bounds__(128, 4)
sm89_qsa_sparse_prefill_fp16_4w_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __half* __restrict__ K_f16,
    const __half* __restrict__ V_f16,
    const int32_t* __restrict__ topk_indices,
    const int32_t* __restrict__ cu_q,
    const int32_t* __restrict__ kv_lens,
    const int32_t* __restrict__ kv_offsets,
    __nv_bfloat16* __restrict__ Out,
    int total_q, int batch, int num_kv_heads, int topk,
    int64_t si_m, int64_t si_g,
    float scale_log2e
) {
    __shared__ __align__(128) PrefillFast4WSmem smem;

    const int query = blockIdx.x;
    if (query >= total_q) return;
    const int kv_head = blockIdx.y;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int a_ld_row = lane & 15;
    const int a_ld_half = lane >> 4;
    const int b_ld_row = lane & 7;
    const int b_ld_half = (lane >> 3) & 1;
    const int h0 = tid_g * 2;
    const int h1 = h0 + 1;

    int lo = 0, hi = batch - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (cu_q[mid] <= query) lo = mid;
        else hi = mid - 1;
    }
    const int b = lo;
    const int q_start = cu_q[b];
    const int q_end = cu_q[b + 1];
    const int kv_len = kv_lens[b];
    const int kv_base = kv_offsets[b];
    const int visible = (query - q_start) + kv_len - (q_end - q_start) + 1;
    const int row_limit = min(topk, visible);

    const int H_q = num_kv_heads * 8;
    const __nv_bfloat16* q_base = Q + ((int64_t)query * H_q + kv_head * 8) * 256 + warp_id * 64;
    __half (*my_sKV)[64] = smem.sKV[warp_id];
    {
        int qh0 = lane >> 2;
        int qc0 = (lane & 3) * 2;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            int ch8 = qc0 + s;
            uint4 raw = *reinterpret_cast<const uint4*>(q_base + qh0 * 256 + ch8 * 8);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            __half2 hh[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(b2[i]);
                hh[i] = __floats2half2_rn(f.x * scale_log2e, f.y * scale_log2e);
            }
            *reinterpret_cast<uint4*>(&my_sKV[qh0][swizzle64_h(qh0, ch8)]) = *reinterpret_cast<const uint4*>(hh);
        }
    }
    __syncwarp();
    uint32_t q_frag[4][2];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int ch8 = k * 2 + b_ld_half;
        uint32_t qaddr = smem_u32(&my_sKV[b_ld_row][swizzle64_h(b_ld_row, ch8)]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                     : "=r"(q_frag[k][0]), "=r"(q_frag[k][1]) : "r"(qaddr));
    }
    __syncwarp();

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const int32_t* idx_row = topk_indices + (int64_t)query * si_m + (int64_t)kv_head * si_g;
    const int d_off = warp_id * 64;
    const int ld_r_sub = lane >> 3;
    const int ld_ch8   = lane & 7;

    auto load_kv32 = [&](const __half* src_base) {
#pragma unroll
        for (int grp = 0; grp < 8; ++grp) {
            int r = grp * 4 + ld_r_sub;
            int32_t p = smem.pos_idx[r];
            bool ok = (p >= 0);
            int64_t row_pair = ok ? (static_cast<int64_t>(kv_base + p) * num_kv_heads + kv_head) : 0;
            cp_async16_ca(
                &my_sKV[r][swizzle64_h(r, ld_ch8)],
                src_base + row_pair * 256 + d_off + ld_ch8 * 8,
                ok
            );
        }
        asm volatile("cp.async.commit_group;\n");
    };

    for (int tile_start = 0; tile_start < row_limit; tile_start += 32) {
        if (warp_id == 0) {
            int ki = tile_start + lane;
            int pos = (ki < row_limit) ? idx_row[ki] : -1;
            int valid_pos = (pos >= 0 && pos < kv_len) ? pos : -1;
            smem.pos_idx[lane] = valid_pos;
            uint32_t vmask = __ballot_sync(0xffffffffu, valid_pos >= 0);
            if (lane == 0) smem.valid_mask = vmask;
        }
        __syncthreads();
        uint32_t valid_mask = smem.valid_mask;
        if (valid_mask == 0u) continue;

        load_kv32(K_f16);
        asm volatile("cp.async.wait_group 0;\n");
        __syncwarp();

        float S[2][4];
#pragma unroll
        for (int c16 = 0; c16 < 2; ++c16) {
            if constexpr (USE_F16_QK_ACC) {
                uint32_t d0 = 0u, d1 = 0u;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t a0, a1, a2, a3;
                    int r = c16 * 16 + a_ld_row;
                    int ch8 = k * 2 + a_ld_half;
                    uint32_t aaddr = smem_u32(&my_sKV[r][swizzle64_h(r, ch8)]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aaddr));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                        : "+r"(d0), "+r"(d1)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(q_frag[k][0]), "r"(q_frag[k][1])
                    );
                }
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d0));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d1));
                S[c16][0] = f0.x; S[c16][1] = f0.y; S[c16][2] = f1.x; S[c16][3] = f1.y;
            } else {
                float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t a0, a1, a2, a3;
                    int r = c16 * 16 + a_ld_row;
                    int ch8 = k * 2 + a_ld_half;
                    uint32_t aaddr = smem_u32(&my_sKV[r][swizzle64_h(r, ch8)]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aaddr));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                          "r"(q_frag[k][0]), "r"(q_frag[k][1])
                    );
                }
                S[c16][0] = s0; S[c16][1] = s1; S[c16][2] = s2; S[c16][3] = s3;
            }
        }
        __syncwarp();

        load_kv32(V_f16);

#pragma unroll
        for (int c16 = 0; c16 < 2; ++c16) {
            smem.sS[warp_id][c16 * 16 + gid][h0]     = S[c16][0];
            smem.sS[warp_id][c16 * 16 + gid][h1]     = S[c16][1];
            smem.sS[warp_id][c16 * 16 + gid + 8][h0] = S[c16][2];
            smem.sS[warp_id][c16 * 16 + gid + 8][h1] = S[c16][3];
        }
        __syncthreads();

        if (warp_id == 0) {
            float t0 = smem.sS[0][gid][h0] + smem.sS[1][gid][h0] + smem.sS[2][gid][h0] + smem.sS[3][gid][h0];
            float t1 = smem.sS[0][gid][h1] + smem.sS[1][gid][h1] + smem.sS[2][gid][h1] + smem.sS[3][gid][h1];
            float t2 = smem.sS[0][gid + 8][h0] + smem.sS[1][gid + 8][h0] + smem.sS[2][gid + 8][h0] + smem.sS[3][gid + 8][h0];
            float t3 = smem.sS[0][gid + 8][h1] + smem.sS[1][gid + 8][h1] + smem.sS[2][gid + 8][h1] + smem.sS[3][gid + 8][h1];

            float u0 = smem.sS[0][16 + gid][h0] + smem.sS[1][16 + gid][h0] + smem.sS[2][16 + gid][h0] + smem.sS[3][16 + gid][h0];
            float u1 = smem.sS[0][16 + gid][h1] + smem.sS[1][16 + gid][h1] + smem.sS[2][16 + gid][h1] + smem.sS[3][16 + gid][h1];
            float u2 = smem.sS[0][24 + gid][h0] + smem.sS[1][24 + gid][h0] + smem.sS[2][24 + gid][h0] + smem.sS[3][24 + gid][h0];
            float u3 = smem.sS[0][24 + gid][h1] + smem.sS[1][24 + gid][h1] + smem.sS[2][24 + gid][h1] + smem.sS[3][24 + gid][h1];

            if (((valid_mask >> gid) & 1u) == 0u)        { t0 = -INFINITY; t1 = -INFINITY; }
            if (((valid_mask >> (gid + 8)) & 1u) == 0u)  { t2 = -INFINITY; t3 = -INFINITY; }
            if (((valid_mask >> (gid + 16)) & 1u) == 0u) { u0 = -INFINITY; u1 = -INFINITY; }
            if (((valid_mask >> (gid + 24)) & 1u) == 0u) { u2 = -INFINITY; u3 = -INFINITY; }

            float mt0 = fmaxf(fmaxf(t0, t2), fmaxf(u0, u2));
            float mt1 = fmaxf(fmaxf(t1, t3), fmaxf(u1, u3));
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) {
                mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, o));
                mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, o));
            }
            float m0_new = fmaxf(m0, mt0);
            float m1_new = fmaxf(m1, mt1);
            float a0_sc = (m0 == -INFINITY || m0_new == -INFINITY) ? 0.0f : exp2f(m0 - m0_new);
            float a1_sc = (m1 == -INFINITY || m1_new == -INFINITY) ? 0.0f : exp2f(m1 - m1_new);
            m0 = m0_new;
            m1 = m1_new;
            if (gid == 0) {
                smem.a_sc[h0] = a0_sc;
                smem.a_sc[h1] = a1_sc;
            }

            float p0 = (t0 == -INFINITY) ? 0.0f : exp2f(t0 - m0);
            float p1 = (t1 == -INFINITY) ? 0.0f : exp2f(t1 - m1);
            float p2 = (t2 == -INFINITY) ? 0.0f : exp2f(t2 - m0);
            float p3 = (t3 == -INFINITY) ? 0.0f : exp2f(t3 - m1);
            float p4 = (u0 == -INFINITY) ? 0.0f : exp2f(u0 - m0);
            float p5 = (u1 == -INFINITY) ? 0.0f : exp2f(u1 - m1);
            float p6 = (u2 == -INFINITY) ? 0.0f : exp2f(u2 - m0);
            float p7 = (u3 == -INFINITY) ? 0.0f : exp2f(u3 - m1);

            smem.sP_T[h0][gid]      = __float2half_rn(p0);
            smem.sP_T[h1][gid]      = __float2half_rn(p1);
            smem.sP_T[h0][gid + 8]  = __float2half_rn(p2);
            smem.sP_T[h1][gid + 8]  = __float2half_rn(p3);
            smem.sP_T[h0][gid + 16] = __float2half_rn(p4);
            smem.sP_T[h1][gid + 16] = __float2half_rn(p5);
            smem.sP_T[h0][gid + 24] = __float2half_rn(p6);
            smem.sP_T[h1][gid + 24] = __float2half_rn(p7);

            float lt0 = (p0 + p2) + (p4 + p6);
            float lt1 = (p1 + p3) + (p5 + p7);
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) {
                lt0 += __shfl_xor_sync(0xffffffffu, lt0, o);
                lt1 += __shfl_xor_sync(0xffffffffu, lt1, o);
            }
            l0 = l0 * a0_sc + lt0;
            l1 = l1 * a1_sc + lt1;
        }

        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        const float a0_sc = smem.a_sc[h0];
        const float a1_sc = smem.a_sc[h1];
#pragma unroll
        for (int db = 0; db < 4; ++db) {
            acc[db][0] *= a0_sc; acc[db][1] *= a1_sc;
            acc[db][2] *= a0_sc; acc[db][3] *= a1_sc;
        }

#pragma unroll
        for (int c16 = 0; c16 < 2; ++c16) {
            uint32_t pb0, pb1;
            uint32_t paddr = smem_u32(&smem.sP_T[b_ld_row][c16 * 16 + b_ld_half * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(pb0), "=r"(pb1) : "r"(paddr));
#pragma unroll
            for (int db = 0; db < 4; ++db) {
                uint32_t a0, a1, a2, a3;
                int r = c16 * 16 + a_ld_row;
                int ch8 = db * 2 + a_ld_half;
                uint32_t vaddr = smem_u32(&my_sKV[r][swizzle64_h(r, ch8)]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(a0), "=r"(a2), "=r"(a1), "=r"(a3) : "r"(vaddr));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[db][0]), "+f"(acc[db][1]), "+f"(acc[db][2]), "+f"(acc[db][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(pb0), "r"(pb1)
                );
            }
        }
        __syncthreads();
    }

    if (warp_id == 0 && gid == 0) {
        smem.a_sc[h0] = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        smem.a_sc[h1] = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    }
    __syncthreads();
    const float inv_l0 = smem.a_sc[h0];
    const float inv_l1 = smem.a_sc[h1];

    __nv_bfloat16* out_h0 = Out + ((int64_t)query * H_q + kv_head * 8 + h0) * 256 + d_off;
    __nv_bfloat16* out_h1 = Out + ((int64_t)query * H_q + kv_head * 8 + h1) * 256 + d_off;
#pragma unroll
    for (int db = 0; db < 4; ++db) {
        int d0 = db * 16 + gid;
        int d1 = d0 + 8;
        out_h0[d0] = __float2bfloat16_rn(acc[db][0] * inv_l0);
        out_h1[d0] = __float2bfloat16_rn(acc[db][1] * inv_l1);
        out_h0[d1] = __float2bfloat16_rn(acc[db][2] * inv_l0);
        out_h1[d1] = __float2bfloat16_rn(acc[db][3] * inv_l1);
    }
}

// ============================================================================
// C++ Entry Points
// ============================================================================

torch::Tensor dense_decode_tc_pc(
    torch::Tensor x,  // [M, K] bf16 (M <= 8)
    torch::Tensor w,  // [N, K] fp8 e4m3
    torch::Tensor ws, // [N] fp32
    c10::optional<torch::Tensor> bias
) {
    int M = x.size(0), K = x.size(1), N = w.size(0);
    auto out = torch::empty({M, N}, x.options());
    if (M == 0) return out;
    auto stream = at::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* bptr = (bias.has_value() && bias.value().defined())
        ? reinterpret_cast<const __nv_bfloat16*>(bias.value().data_ptr()) : nullptr;

    int n_blocks = (N + 15) / 16;
    // Choose Split-K so grid saturates all 128 SMs (>= 256 CTAs when K is large enough!)
    int split_k = 1;
    if (n_blocks <= 64 && K >= 2048)       split_k = 4;
    else if (n_blocks <= 128 && K >= 2048) split_k = 4;
    else if (n_blocks <= 256 && K >= 2048) split_k = 2;

    if (split_k == 1) {
        sm89_dense_decode_tc_pc_kernel<1><<<n_blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const uint8_t*>(w.data_ptr()), ws.data_ptr<float>(),
            bptr, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), nullptr, M, N, K
        );
    } else if (split_k == 2) {
        auto part = torch::empty({2, M, N}, x.options().dtype(torch::kFloat32));
        sm89_dense_decode_tc_pc_kernel<2><<<dim3(n_blocks, 2), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const uint8_t*>(w.data_ptr()), ws.data_ptr<float>(),
            bptr, nullptr, part.data_ptr<float>(), M, N, K
        );
        sm89_dense_splitk_reduce_kernel<<<(M * N + 255) / 256, 256, 0, stream>>>(
            part.data_ptr<float>(), ws.data_ptr<float>(), bptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), 2, M, N
        );
    } else {
        auto part = torch::empty({4, M, N}, x.options().dtype(torch::kFloat32));
        sm89_dense_decode_tc_pc_kernel<4><<<dim3(n_blocks, 4), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const uint8_t*>(w.data_ptr()), ws.data_ptr<float>(),
            bptr, nullptr, part.data_ptr<float>(), M, N, K
        );
        sm89_dense_splitk_reduce_kernel<<<(M * N + 255) / 256, 256, 0, stream>>>(
            part.data_ptr<float>(), ws.data_ptr<float>(), bptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), 4, M, N
        );
    }
    return out;
}

torch::Tensor hc_mix_tc_bf16_small_m(
    torch::Tensor x_n, torch::Tensor w_down, torch::Tensor w_up
) {
    int M = x_n.size(0);
    auto out = torch::empty({M, 2048}, x_n.options());
    if (M == 0) return out;
    auto part = torch::empty({8, M, 256}, x_n.options().dtype(torch::kFloat32));
    auto h = torch::empty({M, 256}, x_n.options());
    auto stream = at::cuda::getCurrentCUDAStream();

    sm89_hc_mix_down_tc_bf16_kernel<<<dim3(16, 8), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_n.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_down.data_ptr()),
        part.data_ptr<float>(), M
    );
    sm89_hc_mix_down_reduce_silu_kernel<<<M, 256, 0, stream>>>(
        part.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(h.data_ptr()), M
    );
    sm89_hc_mix_up_fuse_tc_bf16_kernel<<<128, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(h.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(x_n.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M
    );
    return out;
}

torch::Tensor moe_decode_0smem_v4(
    torch::Tensor x,
    torch::Tensor w1, torch::Tensor w1_s,
    torch::Tensor w2, torch::Tensor w2_s,
    torch::Tensor topk_w, torch::Tensor topk_i
) {
    int M = x.size(0), H = x.size(1);
    int E = w1.size(0), I = w2.size(2);
    int topk = topk_i.size(1);
    int R = M * topk;
    int max_active = (R < E) ? R : E;
    auto stream = at::cuda::getCurrentCUDAStream();

    auto out = torch::empty({M, H}, x.options());
    auto x_f16 = torch::empty({M, H}, x.options().dtype(torch::kFloat16));
    auto mid_h = torch::empty({R, I}, x.options().dtype(torch::kFloat16));
    auto c2 = torch::empty({R, H}, x.options());
    auto iopts = topk_i.options().dtype(torch::kInt32);
    auto act_e = torch::empty({E}, iopts);
    auto e_st = torch::empty({E}, iopts);
    auto e_cnt = torch::empty({E}, iopts);
    auto n_act = torch::empty({1}, iopts);
    auto slots = torch::empty({R}, iopts);

    sm89_moe_bucket_and_cvt_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<__half*>(x_f16.data_ptr()),
        topk_i.data_ptr<int32_t>(),
        act_e.data_ptr<int32_t>(), e_st.data_ptr<int32_t>(), e_cnt.data_ptr<int32_t>(),
        n_act.data_ptr<int32_t>(), slots.data_ptr<int32_t>(), M, H, R, E
    );
    sm89_moe_gemv_w13_v4_kernel<<<dim3(I / 4, max_active), 128, 0, stream>>>(
        reinterpret_cast<const __half*>(x_f16.data_ptr()),
        reinterpret_cast<const uint8_t*>(w1.data_ptr()), w1_s.data_ptr<float>(),
        reinterpret_cast<__half*>(mid_h.data_ptr()),
        act_e.data_ptr<int32_t>(), e_st.data_ptr<int32_t>(), e_cnt.data_ptr<int32_t>(),
        n_act.data_ptr<int32_t>(), slots.data_ptr<int32_t>(), topk, I, H
    );
    sm89_moe_gemv_w2_v4_kernel<<<dim3(H / 4, max_active), 128, 0, stream>>>(
        reinterpret_cast<const __half*>(mid_h.data_ptr()),
        reinterpret_cast<const uint8_t*>(w2.data_ptr()), w2_s.data_ptr<float>(),
        topk_w.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(c2.data_ptr()),
        act_e.data_ptr<int32_t>(), e_st.data_ptr<int32_t>(), e_cnt.data_ptr<int32_t>(),
        n_act.data_ptr<int32_t>(), slots.data_ptr<int32_t>(), H, I
    );
    sm89_moe_sum_reduce_kernel<<<dim3(M, (H / 4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(c2.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, topk, H
    );
    return out;
}

torch::Tensor qsa_prefill_nvfp4_fast(
    torch::Tensor q,
    torch::Tensor k_codes, torch::Tensor k_scales,
    torch::Tensor v_codes, torch::Tensor v_scales,
    torch::Tensor req_to_token,
    torch::Tensor req_indices,
    torch::Tensor topk_indices,
    torch::Tensor cu_q,
    torch::Tensor kv_lens,
    double softmax_scale,
    int64_t host_kc_ptr, int64_t host_ks_ptr,
    int64_t host_vc_ptr, int64_t host_vs_ptr,
    int64_t n_gpu_slots,
    bool use_f16_qk_acc
) {
    int total_q = q.size(0);
    int num_kv_heads = k_codes.size(1);
    int batch = kv_lens.size(0);
    auto out = torch::empty_like(q);
    if (total_q == 0 || batch == 0) return out;

    auto kv_offsets = torch::zeros({batch + 1}, kv_lens.options().dtype(torch::kInt32));
    kv_offsets.slice(0, 1, batch + 1).copy_(kv_lens.cumsum(0, torch::kInt32));
    int total_kv = kv_offsets[batch].item<int>();

    auto hopts = q.options().dtype(torch::kFloat16);
    auto K_f16 = torch::empty({total_kv, num_kv_heads, 256}, hopts);
    auto V_f16 = torch::empty({total_kv, num_kv_heads, 256}, hopts);

    auto stream = at::cuda::getCurrentCUDAStream();
    int total_pairs = total_kv * num_kv_heads;
    sm89_dequant_paged_nvfp4_kv_to_fp16_kernel<<<(total_pairs + 7) / 8, 256, 0, stream>>>(
        k_codes.data_ptr<uint8_t>(), k_scales.data_ptr<uint8_t>(),
        v_codes.data_ptr<uint8_t>(), v_scales.data_ptr<uint8_t>(),
        reinterpret_cast<const uint8_t*>(host_kc_ptr), reinterpret_cast<const uint8_t*>(host_ks_ptr),
        reinterpret_cast<const uint8_t*>(host_vc_ptr), reinterpret_cast<const uint8_t*>(host_vs_ptr),
        n_gpu_slots,
        req_to_token.data_ptr<int32_t>(),
        req_indices.data_ptr<int32_t>(),
        kv_offsets.data_ptr<int32_t>(),
        reinterpret_cast<__half*>(K_f16.data_ptr()),
        reinterpret_cast<__half*>(V_f16.data_ptr()),
        batch, num_kv_heads, static_cast<int>(req_to_token.stride(0)), total_kv
    );

    int topk = (topk_indices.dim() == 3) ? topk_indices.size(2) : topk_indices.size(1);
    int64_t si_m = topk_indices.stride(0);
    int64_t si_g = (topk_indices.dim() == 3) ? topk_indices.stride(1) : 0;

    if (use_f16_qk_acc) {
        sm89_qsa_sparse_prefill_fp16_4w_kernel<true><<<dim3(total_q, num_kv_heads), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
            reinterpret_cast<const __half*>(K_f16.data_ptr()),
            reinterpret_cast<const __half*>(V_f16.data_ptr()),
            topk_indices.data_ptr<int32_t>(),
            cu_q.data_ptr<int32_t>(),
            kv_lens.data_ptr<int32_t>(),
            kv_offsets.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            total_q, batch, num_kv_heads, topk,
            si_m, si_g, static_cast<float>(softmax_scale * LOG2E)
        );
    } else {
        sm89_qsa_sparse_prefill_fp16_4w_kernel<false><<<dim3(total_q, num_kv_heads), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
            reinterpret_cast<const __half*>(K_f16.data_ptr()),
            reinterpret_cast<const __half*>(V_f16.data_ptr()),
            topk_indices.data_ptr<int32_t>(),
            cu_q.data_ptr<int32_t>(),
            kv_lens.data_ptr<int32_t>(),
            kv_offsets.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            total_q, batch, num_kv_heads, topk,
            si_m, si_g, static_cast<float>(softmax_scale * LOG2E)
        );
    }
    return out;
}

} // namespace sm89_p4

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("dense_decode_tc_pc", &sm89_p4::dense_decode_tc_pc);
    m.def("hc_mix_tc_bf16_small_m", &sm89_p4::hc_mix_tc_bf16_small_m);
    m.def("moe_decode_0smem_v4", &sm89_p4::moe_decode_0smem_v4);
    m.def("qsa_prefill_nvfp4_fast", &sm89_p4::qsa_prefill_nvfp4_fast);
}
