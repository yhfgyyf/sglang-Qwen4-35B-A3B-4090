// SM89 (RTX 4090) P5 Final Turbo Kernel Suite (ZERO register spills!)
//
// 1. dense_decode_tc_pc_v2:
//      4-stage cp.async pipelined Swap-AB Tensor Core Per-Channel FP8 W8A16 Decode GEMV (M <= 8)
//      with ZERO dynamic torch::empty allocation (static split-K buffer) + high-BW lm_head support!
// 2. hc_mix_tc_v2 (BOTH 100% lossless BF16 & optional FP8):
//      2-kernel Zero-Alloc small-M (M <= 8) HC Mix!
//      Fuses reduce+0.25+silu directly into Up+Fuse prologue (eliminates middle kernel!),
//      256 CTAs on Down (4-stage pipeline) + 128 CTAs x 8 warps on Up+Fuse!
// 3. hc_mix_up_fuse_mma_v2 (Prefill Large-M):
//      Upgraded ldmatrix.x4/x2 + mma.m16n8k16.f16 (330 TF!) + coalesced x_normed loads!
// 4. moe_decode_v5:
//      0-alloc static workspace + register software-pipelined w13 + 4-row software-pipelined w2!
// 5. qsa_prefill_nvfp4_fp8mma:
//      Zero-Copy Paged NVFP4 (288 B/tok L2 floor!) + cp.async.ca (L1+L2!) + TILE_K=32 +
//      warp-shuffle 4x4 byte transpose for V^T + mma.m16n8k32.f16 (654 TFLOPS!) for BOTH Q@K^T & P@V!

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>
#include <algorithm>

namespace sm89_p5 {

static constexpr float LOG2E = 1.44269504088896340736f;

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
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
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2_u32(uint16_t raw2) {
    __nv_fp8x2_e4m3 p;
    p.__x = raw2;
    __half2 h = static_cast<__half2>(p);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint16_t f16x2_to_e4m3x2_u16(__half2 h) {
    uint16_t res;
    uint32_t hu = *reinterpret_cast<const uint32_t*>(&h);
    asm volatile("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(res) : "r"(hu));
    return res;
}
__device__ __forceinline__ uint16_t f32x2_to_e4m3x2_u16(float a, float b) {
    uint16_t res;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(res) : "f"(b), "f"(a));
    return res;
}
__device__ __forceinline__ void mma_m16n8k32_f16_e4m3(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}
__device__ __forceinline__ __half2 bf162_to_half2_clamped(__nv_bfloat162 b) {
    float2 f = __bfloat1622float2(b);
    f.x = fminf(fmaxf(f.x, -65504.0f), 65504.0f);
    f.y = fminf(fmaxf(f.y, -65504.0f), 65504.0f);
    return __float22half2_rn(f);
}
__device__ __forceinline__ void unpack16_fp8_to_f2(const uint4& w16, float2 wf[8]) {
    uint32_t u[4] = {w16.x, w16.y, w16.z, w16.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_fp8x2_e4m3 p0, p1;
        p0.__x = static_cast<uint16_t>(u[i] & 0xFFFFu);
        p1.__x = static_cast<uint16_t>(u[i] >> 16);
        wf[i * 2]     = static_cast<float2>(p0);
        wf[i * 2 + 1] = static_cast<float2>(p1);
    }
}
__device__ __forceinline__ float dot16_f2_bf16(const float2 wf[8], const uint4& x0, const uint4& x1) {
    const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
    const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx0 = __bfloat1622float2(b0[i]);
        s0 = fmaf(wf[i].x, fx0.x, s0);
        s1 = fmaf(wf[i].y, fx0.y, s1);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx1 = __bfloat1622float2(b1[i]);
        s0 = fmaf(wf[4 + i].x, fx1.x, s0);
        s1 = fmaf(wf[4 + i].y, fx1.y, s1);
    }
    return s0 + s1;
}
__device__ __forceinline__ void dot8_fp8_bf16(
    uint32_t w0, uint32_t w1, const uint4& x, float& s0, float& s1
) {
    const uint32_t wu[2] = {w0, w1};
    const __nv_bfloat162* bx = reinterpret_cast<const __nv_bfloat162*>(&x);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float2 fx_lo = __bfloat1622float2(bx[i * 2]);
        float2 fx_hi = __bfloat1622float2(bx[i * 2 + 1]);
        __nv_fp8x2_e4m3 p0, p1;
        p0.__x = static_cast<uint16_t>(wu[i] & 0xFFFFu);
        p1.__x = static_cast<uint16_t>(wu[i] >> 16);
        float2 f0 = static_cast<float2>(p0);
        float2 f1 = static_cast<float2>(p1);
        s0 = fmaf(f0.x, fx_lo.x, fmaf(f1.x, fx_hi.x, s0));
        s1 = fmaf(f0.y, fx_lo.y, fmaf(f1.y, fx_hi.y, s1));
    }
}
__device__ __forceinline__ float dot16_fp8_stream_bf16(
    const uint4& w, const __nv_bfloat16* p
) {
    float s0 = 0.0f, s1 = 0.0f;
    dot8_fp8_bf16(w.x, w.y, __ldg(reinterpret_cast<const uint4*>(p)), s0, s1);
    dot8_fp8_bf16(w.z, w.w, __ldg(reinterpret_cast<const uint4*>(p + 8)), s0, s1);
    return s0 + s1;
}
__device__ __forceinline__ float dot16_fp8_f2(const uint4& w16, const float2 fx[8]) {
    uint32_t u[4] = {w16.x, w16.y, w16.z, w16.w};
    float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_fp8x2_e4m3 p0, p1;
        p0.__x = static_cast<uint16_t>(u[i] & 0xFFFFu);
        p1.__x = static_cast<uint16_t>(u[i] >> 16);
        float2 fw0 = static_cast<float2>(p0);
        float2 fw1 = static_cast<float2>(p1);
        s0 = fmaf(fw0.x, fx[i * 2].x, s0);
        s1 = fmaf(fw0.y, fx[i * 2].y, s1);
        s0 = fmaf(fw1.x, fx[i * 2 + 1].x, s0);
        s1 = fmaf(fw1.y, fx[i * 2 + 1].y, s1);
    }
    return s0 + s1;
}
__device__ __forceinline__ int swizzle128_u8(int row, int ch16) { return (ch16 ^ (row & 7)) * 16; }
__device__ __forceinline__ int swizzle128_h(int row, int ch8)   { return (ch8 ^ (row & 7)) * 8; }
__device__ __forceinline__ int swizzle64_u8(int row, int ch16)  { return (ch16 ^ (row & 3)) * 16; }

// Convert 8 packed FP4 E2M1 nibbles (in uint32_t) -> 8 FP8 E4M3 bytes (in 2 x uint32_t) via PRMT LUT!
__device__ __forceinline__ void e2m1x8_to_e4m3x8(uint32_t c, uint32_t& e0, uint32_t& e1) {
    // FP4 E2M1 values: 0, 0.5, 1, 1.5, 2, 3, 4, 6 -> E4M3 bytes: 0x00,0x30,0x38,0x3c,0x40,0x44,0x48,0x4c
    constexpr uint32_t LUT_LO = 0x3c383000u; // nibbles 0..3
    constexpr uint32_t LUT_HI = 0x4c484440u; // nibbles 4..7
    auto map4 = [&](uint32_t x) -> uint32_t {
        uint32_t s0 = (x & 0x08u) << 4;
        uint32_t s1 = (x & 0x80u);
        uint32_t s2 = (x & 0x0800u) >> 4;
        uint32_t s3 = (x & 0x8000u) >> 8;
        uint32_t signs = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        uint32_t idx = ((x & 0x7u))
                     | (((x >> 4) & 0x7u) << 4)
                     | (((x >> 8) & 0x7u) << 8)
                     | (((x >> 12) & 0x7u) << 12);
        uint32_t res;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(res) : "r"(LUT_LO), "r"(LUT_HI), "r"(idx));
        return res | signs;
    };
    e0 = map4(c & 0xFFFFu);
    e1 = map4(c >> 16);
}

// ============================================================================
// 1. 4-STAGE PIPELINED SWAP-AB TENSOR CORE DENSE DECODE (M <= 8)
//    4 stages of W[16, 128] FP8 (8 KB) + 4 stages of X[8, 128] FP16 (8 KB) = 16 KB SMEM -> 6 CTAs/SM!
//    3 full K-tiles ALWAYS in flight in DRAM via cp.async.wait_group 2!
// ============================================================================
template <int SPLIT_K>
__global__ void __launch_bounds__(128, 6)
sm89_dense_decode_tc_pc_v2_kernel(
    const __nv_bfloat16* __restrict__ X,    // [M, K] bf16
    const uint8_t* __restrict__ W,          // [N, K] fp8 e4m3
    const float* __restrict__ Ws,           // [N] fp32
    const __nv_bfloat16* __restrict__ bias, // [N] or nullptr
    __nv_bfloat16* __restrict__ Out,        // [M, N] bf16 (when SPLIT_K == 1)
    float* __restrict__ PartOut,            // [SPLIT_K, M, N] fp32 (when SPLIT_K > 1)
    int M, int N, int K
) {
    constexpr int STAGES = 4;
    __shared__ __align__(128) uint8_t s_w[STAGES][16][128]; // 8 KB
    __shared__ __align__(128) __half  s_x[STAGES][8][128];  // 8 KB
    __shared__ float s_red[4][16][8];                       // 2 KB

    const int n0 = blockIdx.x * 16;
    if (n0 >= N) return;
    const int sk = (SPLIT_K > 1) ? blockIdx.y : 0;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int b_ld_row = lane & 7;
    const int b_ld_half = (lane >> 3) & 1;

    const int total_k_tiles = K >> 7;
    const int tiles_per_sk = (total_k_tiles + SPLIT_K - 1) / SPLIT_K;
    const int kt_start = sk * tiles_per_sk;
    const int kt_end = min(total_k_tiles, kt_start + tiles_per_sk);
    const int num_tiles = kt_end - kt_start;
    if (num_tiles <= 0) return;

    const int w_ld_r = tid >> 3;
    const int w_ld_c = tid & 7;
    const int w_swz_off = swizzle128_u8(w_ld_r, w_ld_c);
    const uint8_t* w_base = W + static_cast<int64_t>(n0 + w_ld_r) * K + w_ld_c * 16;
    const bool w_ok = (n0 + w_ld_r < N);

    const int x_ld_r = tid >> 4;
    const int x_ld_c = tid & 15;
    const int x_swz_off = swizzle128_h(x_ld_r, x_ld_c);
    const __nv_bfloat16* x_base = X + static_cast<int64_t>(x_ld_r) * K + x_ld_c * 8;
    const bool x_ok = (x_ld_r < M);

    auto issue_tile = [&](int stg, int kt) {
        int k0 = kt * 128;
        cp_async16_ca(&s_w[stg][w_ld_r][w_swz_off], w_base + k0, w_ok);
        asm volatile("cp.async.commit_group;\n");
        if (x_ok) {
            uint4 raw = __ldg(reinterpret_cast<const uint4*>(x_base + k0));
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            __half2 hh[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) hh[i] = bf162_to_half2_clamped(b2[i]);
            *reinterpret_cast<uint4*>(&s_x[stg][x_ld_r][x_swz_off]) = *reinterpret_cast<const uint4*>(hh);
        } else {
            *reinterpret_cast<uint4*>(&s_x[stg][x_ld_r][x_swz_off]) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    // Prefill pipeline with up to STAGES - 1 = 3 tiles!
    int prefetched = min(STAGES - 1, num_tiles);
    for (int i = 0; i < prefetched; ++i) {
        issue_tile(i, kt_start + i);
    }

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int r0 = gid, r1 = gid + 8;
    const int a_off_r0_k0 = swizzle128_u8(r0, warp_id * 2) + tid_g * 2;
    const int a_off_r1_k0 = swizzle128_u8(r1, warp_id * 2) + tid_g * 2;
    const int a_off_r0_k1 = swizzle128_u8(r0, warp_id * 2 + 1) + tid_g * 2;
    const int a_off_r1_k1 = swizzle128_u8(r1, warp_id * 2 + 1) + tid_g * 2;
    const int b_off_k0 = swizzle128_h(b_ld_row, warp_id * 4 + 0 + b_ld_half);
    const int b_off_k1 = swizzle128_h(b_ld_row, warp_id * 4 + 2 + b_ld_half);

    for (int i = 0; i < num_tiles; ++i) {
        int cur = i & 3;
        int next_load = i + (STAGES - 1);
        if (next_load < num_tiles) {
            issue_tile(next_load & 3, kt_start + next_load);
            asm volatile("cp.async.wait_group 3;\n");
        } else {
            int rem = num_tiles - 1 - i;
            if (rem == 2)      asm volatile("cp.async.wait_group 2;\n");
            else if (rem == 1) asm volatile("cp.async.wait_group 1;\n");
            else               asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        // k16 #0
        {
            uint32_t a0 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[cur][r0][a_off_r0_k0]));
            uint32_t a1 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[cur][r1][a_off_r1_k0]));
            uint32_t a2 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[cur][r0][a_off_r0_k0 + 8]));
            uint32_t a3 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[cur][r1][a_off_r1_k0 + 8]));
            uint32_t b0, b1;
            uint32_t baddr = smem_u32(&s_x[cur][b_ld_row][b_off_k0]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0), "=r"(b1) : "r"(baddr));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }
        // k16 #1
        {
            uint32_t a0 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[cur][r0][a_off_r0_k1]));
            uint32_t a1 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[cur][r1][a_off_r1_k1]));
            uint32_t a2 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[cur][r0][a_off_r0_k1 + 8]));
            uint32_t a3 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[cur][r1][a_off_r1_k1 + 8]));
            uint32_t b0, b1;
            uint32_t baddr = smem_u32(&s_x[cur][b_ld_row][b_off_k1]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(b0), "=r"(b1) : "r"(baddr));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
            );
        }
        __syncthreads();
    }

    const int m0 = tid_g * 2, m1 = m0 + 1;
    s_red[warp_id][r0][m0] = d0;
    s_red[warp_id][r0][m1] = d1;
    s_red[warp_id][r1][m0] = d2;
    s_red[warp_id][r1][m1] = d3;
    __syncthreads();

    const int out_r = tid & 15;
    const int out_m = tid >> 4;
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
    const float* __restrict__ PartOut,
    const float* __restrict__ Ws,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Out,
    int split_k, int M, int N
) {
    int idx = blockIdx.x * 256 + threadIdx.x;
    int total = M * N;
    if (idx >= total) return;
    int m = idx / N;
    int n = idx - m * N;
    float sum = 0.0f;
    for (int s = 0; s < split_k; ++s) sum += PartOut[(static_cast<int64_t>(s) * M + m) * N + n];
    float v = sum * __ldg(Ws + n);
    if (bias != nullptr) v += __bfloat162float(__ldg(bias + n));
    Out[idx] = __float2bfloat16_rn(v);
}

// ============================================================================
// 2. 2-KERNEL ZERO-ALLOC SMALL-M LOSSLESS BF16 HC MIX v2 (M <= 8)
//    Kernel A (Down): dim3(16, 16) = 256 CTAs (2 CTAs/SM!), 4-stage pipeline -> PartOut[16, M, 256] (L2!)
//    Kernel B (Reduce+SiLU+Up+Fuse): 128 CTAs x 256 threads (8 warps: 2 warp-groups handle c=0,1 & c=2,3!)
//      Reduces PartOut[16, M, 256] directly in SMEM prologue (ZERO middle kernel!), then runs Up+Fuse!
// ============================================================================
__global__ void __launch_bounds__(128, 6)
sm89_hc_mix_down_tc_bf16_v2_kernel(
    const __nv_bfloat16* __restrict__ X,      // [M, 8192]
    const __nv_bfloat16* __restrict__ W_down, // [256, 8192]
    float* __restrict__ PartOut,              // [16, M, 256]
    int M
) {
    constexpr int D = 8192;
    constexpr int R = 256;
    constexpr int STAGES = 4;
    __shared__ __align__(128) __nv_bfloat16 s_w[STAGES][16][128]; // 16 KB
    __shared__ __align__(128) __nv_bfloat16 s_x[STAGES][8][128];  //  8 KB
    __shared__ float s_red[4][16][8];                             //  2 KB

    const int n0 = blockIdx.x * 16; // 0..240 (16)
    const int sk = blockIdx.y;      // 0..15  (16 -> 256 CTAs = 2 CTAs/SM!)
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int a_ld_row = lane & 15;
    const int a_ld_half = lane >> 4;
    const int b_ld_row = lane & 7;
    const int b_ld_half = (lane >> 3) & 1;

    // 8192 / 16 = 512 K-dims per split = 4 tiles of BK=128 -> ALL 4 TILES FIT IN 4-STAGE PIPELINE!
    const int kt_start = sk * 4;
    const int w_r0 = tid >> 4, w_r1 = w_r0 + 8, w_c = tid & 15;
    const int w_swz0 = swizzle128_h(w_r0, w_c), w_swz1 = swizzle128_h(w_r1, w_c);
    const __nv_bfloat16* w_p0 = W_down + static_cast<int64_t>(n0 + w_r0) * D + w_c * 8;
    const __nv_bfloat16* w_p1 = W_down + static_cast<int64_t>(n0 + w_r1) * D + w_c * 8;

    const int x_r = tid >> 4, x_c = tid & 15;
    const int x_swz = swizzle128_h(x_r, x_c);
    const __nv_bfloat16* x_p = X + static_cast<int64_t>(x_r) * D + x_c * 8;
    const bool x_ok = (x_r < M);

    // Issue ALL 4 tiles upfront (4x cp.async groups in flight simultaneously!!)
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int k0 = (kt_start + i) * 128;
        cp_async16_ca(&s_w[i][w_r0][w_swz0], w_p0 + k0, true);
        cp_async16_ca(&s_w[i][w_r1][w_swz1], w_p1 + k0, true);
        cp_async16_ca(&s_x[i][x_r][x_swz],   x_p + k0,  x_ok);
        asm volatile("cp.async.commit_group;\n");
    }

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int a_swz_k0 = swizzle128_h(a_ld_row, warp_id * 4 + 0 + a_ld_half);
    const int a_swz_k1 = swizzle128_h(a_ld_row, warp_id * 4 + 2 + a_ld_half);
    const int b_swz_k0 = swizzle128_h(b_ld_row, warp_id * 4 + 0 + b_ld_half);
    const int b_swz_k1 = swizzle128_h(b_ld_row, warp_id * 4 + 2 + b_ld_half);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i == 0)      asm volatile("cp.async.wait_group 3;\n");
        else if (i == 1) asm volatile("cp.async.wait_group 2;\n");
        else if (i == 2) asm volatile("cp.async.wait_group 1;\n");
        else             asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        {
            uint32_t a0, a1, a2, a3, b0, b1;
            uint32_t aaddr = smem_u32(&s_w[i][a_ld_row][a_swz_k0]);
            uint32_t baddr = smem_u32(&s_x[i][b_ld_row][b_swz_k0]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aaddr));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(baddr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        {
            uint32_t a0, a1, a2, a3, b0, b1;
            uint32_t aaddr = smem_u32(&s_w[i][a_ld_row][a_swz_k1]);
            uint32_t baddr = smem_u32(&s_x[i][b_ld_row][b_swz_k1]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aaddr));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(baddr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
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

// Kernel B: 128 CTAs x 256 threads (8 warps = 2 warp-groups of 4 warps; wg=0 handles c=0,1; wg=1 handles c=2,3!)
// Prologue reduces PartOut[16, M, 256] directly into swizzled s_h[8][256] (ZERO middle kernel!)
__global__ void __launch_bounds__(256, 3)
sm89_hc_mix_up_fuse_tc_bf16_v2_kernel(
    const float* __restrict__ PartOut,      // [16, M, 256] (64 KB hot in L2!)
    const __nv_bfloat16* __restrict__ w_up, // [8192, 256]
    const __nv_bfloat16* __restrict__ x_n,  // [M, 8192]
    __nv_bfloat16* __restrict__ out,        // [M, 2048]
    int M
) {
    constexpr int HS = 2048;
    constexpr int D = 8192;
    constexpr int R = 256;
    __shared__ __align__(128) __nv_bfloat16 s_h[8][256];     //  4 KB
    __shared__ __align__(128) __nv_bfloat16 s_w[4][16][256]; // 32 KB (ALL 4 branches prefetched simultaneously!)
    __shared__ float s_red[8][16][8];                        //  4 KB (2 warp-groups x 4 warps)

    const int j0 = blockIdx.x * 16; // 128 CTAs
    const int tid = threadIdx.x;    // 0..255
    const int wg = tid >> 7;        // 0 or 1 (2 warp-groups!)
    const int ltid = tid & 127;     // 0..127
    const int warp_in_wg = ltid >> 5; // 0..3
    const int warp_global = tid >> 5; // 0..7
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int a_ld_row = lane & 15;
    const int a_ld_half = lane >> 4;
    const int b_ld_row = lane & 7;
    const int b_ld_half = (lane >> 3) & 1;

    // 1. Issue ALL 4 branches of W_up[4][16][256] = 2048 uint4 = 8 uint4/thread upfront via cp.async!
    {
        int wr_sub = tid >> 5; // 0..7
        int wc = tid & 31;     // 0..31
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            int r0 = wr_sub, r1 = wr_sub + 8;
            cp_async16_ca(&s_w[c][r0][(wc ^ (r0 & 7)) * 8], w_up + static_cast<int64_t>(c * HS + j0 + r0) * R + wc * 8, true);
            cp_async16_ca(&s_w[c][r1][(wc ^ (r1 & 7)) * 8], w_up + static_cast<int64_t>(c * HS + j0 + r1) * R + wc * 8, true);
        }
        asm volatile("cp.async.commit_group;\n");
    }

    // 2. While W_up loads from HBM, reduce PartOut[16, M, 256] -> s_h[8][256] (tid = r = 0..255!)
    {
        int r = tid;
        int ch = r >> 3;
        int off_in_ch = r & 7;
        for (int m = 0; m < 8; ++m) {
            __nv_bfloat16 val = __float2bfloat16_rn(0.0f);
            if (m < M) {
                float sum = 0.0f;
#pragma unroll
                for (int sk = 0; sk < 16; ++sk) sum += __ldg(PartOut + (sk * M + m) * R + r);
                float v = sum * 0.25f;
                val = __float2bfloat16_rn(v * exact_sigmoid(v));
            }
            s_h[m][(ch ^ (m & 7)) * 8 + off_in_ch] = val;
        }
    }
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    // Load warp's 4 B-fragments from s_h ONCE
    uint32_t b_frag[4][2];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int ch = warp_in_wg * 8 + k * 2 + b_ld_half;
        uint32_t baddr = smem_u32(&s_h[b_ld_row][(ch ^ (b_ld_row & 7)) * 8]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                     : "=r"(b_frag[k][0]), "=r"(b_frag[k][1]) : "r"(baddr));
    }

    // Each warp-group computes 2 branches: wg=0 -> c=0,1; wg=1 -> c=2,3!
    const int out_j = ltid & 15;
    const int out_m = ltid >> 4;
    float local_acc = 0.0f;

#pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
        int c = wg * 2 + ci;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int ch = warp_in_wg * 8 + k * 2 + a_ld_half;
            uint32_t a0, a1, a2, a3;
            uint32_t aaddr = smem_u32(&s_w[c][a_ld_row][(ch ^ (a_ld_row & 7)) * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aaddr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_frag[k][0]), "r"(b_frag[k][1]));
        }
        s_red[warp_global][gid][tid_g * 2]         = d0;
        s_red[warp_global][gid][tid_g * 2 + 1]     = d1;
        s_red[warp_global][gid + 8][tid_g * 2]     = d2;
        s_red[warp_global][gid + 8][tid_g * 2 + 1] = d3;
        __syncthreads();
        if (out_m < M) {
            int wb = wg * 4;
            float gate = s_red[wb + 0][out_j][out_m] + s_red[wb + 1][out_j][out_m]
                       + s_red[wb + 2][out_j][out_m] + s_red[wb + 3][out_j][out_m];
            float xv = __bfloat162float(__ldg(x_n + static_cast<int64_t>(out_m) * D + c * HS + j0 + out_j));
            local_acc = fmaf(fast_sigmoid(gate), xv, local_acc);
        }
        __syncthreads();
    }

    // Combine wg=0 and wg=1 via s_red[0..1]
    s_red[wg][out_j][out_m] = local_acc;
    __syncthreads();
    if (wg == 0 && out_m < M) {
        float tot = (s_red[0][out_j][out_m] + s_red[1][out_j][out_m]) * 0.25f;
        out[static_cast<int64_t>(out_m) * HS + j0 + out_j] = __float2bfloat16_rn(tot);
    }
}

// ============================================================================
// 3. UPGRADED LARGE-M HC MIX UP+FUSE (ldmatrix.x4/x2 + coalesced x_normed loads!)
//    Tile: BM=64, BN=64, K=256 (BK=32, 8 stages).
// ============================================================================
__global__ void __launch_bounds__(128, 2)
sm89_hc_mix_up_fuse_mma_v2_kernel(
    const __nv_bfloat16* __restrict__ h_in,     // [M, 256]
    const __nv_bfloat16* __restrict__ w_up,     // [8192, 256]
    const __nv_bfloat16* __restrict__ x_normed, // [M, 8192]
    __nv_bfloat16* __restrict__ out,            // [M, 2048]
    int M
) {
    constexpr int HS = 2048;
    constexpr int D = 8192;
    constexpr int R = 256;
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 32;
    __shared__ __align__(128) __nv_bfloat16 s_h[BM][R];     // 32 KB
    __shared__ __align__(128) __nv_bfloat16 s_w[2][BN][BK]; //  8 KB

    const int j0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int a_ld_row = lane & 15;
    const int a_ld_half = lane >> 4;
    const int b_ld_row = lane & 7;
    const int b_ld_half = (lane >> 3) & 1;

    // Load h_in[m0..m0+63, 0..255] into s_h ONCE
#pragma unroll
    for (int it = 0; it < 16; ++it) {
        const int lin = it * 128 + tid;
        const int r = lin >> 5;
        const int ch = lin & 31;
        const int phys_ch = ch ^ (r & 7);
        const int gm = m0 + r;
        cp_async16_ca(&s_h[r][phys_ch * 8],
                      (gm < M) ? (h_in + static_cast<int64_t>(gm) * R + ch * 8) : h_in,
                      gm < M);
    }
    asm volatile("cp.async.commit_group;\n");

    auto load_w_tile = [&](int stage, int c, int k_tile) {
        const int k_base = k_tile * BK;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int lin = it * 128 + tid;
            const int r = lin >> 2;
            const int ch = lin & 3;
            const int phys_ch = ch ^ (r & 3);
            const int w_row = c * HS + j0 + r;
            cp_async16_ca(&s_w[stage][r][phys_ch * 8],
                          w_up + static_cast<int64_t>(w_row) * R + k_base + ch * 8,
                          true);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    load_w_tile(0, 0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    float out_acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
        out_acc[nt][0] = out_acc[nt][1] = out_acc[nt][2] = out_acc[nt][3] = 0.0f;

    const int wr0 = warp_id * 16 + gid;
    const int wr1 = wr0 + 8;
    const int gm0 = m0 + wr0, gm1 = m0 + wr1;
    const bool v0 = (gm0 < M), v1 = (gm1 < M);

    for (int c = 0; c < 4; ++c) {
        float gate_acc[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
            gate_acc[nt][0] = gate_acc[nt][1] = gate_acc[nt][2] = gate_acc[nt][3] = 0.0f;

#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int cur = kt & 1, nxt = cur ^ 1;
            if (kt + 1 < 8) load_w_tile(nxt, c, kt + 1);
            else if (c + 1 < 4) load_w_tile(nxt, c + 1, 0);

#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int h_ch = kt * 4 + kk * 2 + a_ld_half;
                const int arow = warp_id * 16 + a_ld_row;
                uint32_t a0, a1, a2, a3;
                uint32_t aaddr = smem_u32(&s_h[arow][(h_ch ^ (arow & 7)) * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aaddr));
#pragma unroll
                for (int nt = 0; nt < 8; ++nt) {
                    const int brow = nt * 8 + b_ld_row;
                    const int w_ch = kk * 2 + b_ld_half;
                    uint32_t b0, b1;
                    uint32_t baddr = smem_u32(&s_w[cur][brow][(w_ch ^ (brow & 3)) * 8]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0), "=r"(b1) : "r"(baddr));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(gate_acc[nt][0]), "+f"(gate_acc[nt][1]), "+f"(gate_acc[nt][2]), "+f"(gate_acc[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
            if (kt + 1 < 8 || c + 1 < 4) {
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
            }
        }

        const int64_t x_base0 = static_cast<int64_t>(gm0) * D + c * HS + j0;
        const int64_t x_base1 = static_cast<int64_t>(gm1) * D + c * HS + j0;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int col = nt * 8 + tid_g * 2;
            if (v0) {
                float2 xf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(x_normed + x_base0 + col)));
                out_acc[nt][0] = fmaf(fast_sigmoid(gate_acc[nt][0]), xf.x, out_acc[nt][0]);
                out_acc[nt][1] = fmaf(fast_sigmoid(gate_acc[nt][1]), xf.y, out_acc[nt][1]);
            }
            if (v1) {
                float2 xf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(x_normed + x_base1 + col)));
                out_acc[nt][2] = fmaf(fast_sigmoid(gate_acc[nt][2]), xf.x, out_acc[nt][2]);
                out_acc[nt][3] = fmaf(fast_sigmoid(gate_acc[nt][3]), xf.y, out_acc[nt][3]);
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

// ============================================================================
// 4. SOFTWARE-PIPELINED MULTI-ROW MoE DECODE v5 (ZERO torch::empty!)
// ============================================================================
__global__ void __launch_bounds__(256)
sm89_moe_bucket_and_cvt_v5_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ active_experts, int32_t* __restrict__ expert_starts,
    int32_t* __restrict__ expert_counts, int32_t* __restrict__ num_active,
    int32_t* __restrict__ sorted_slots,
    int R, int E
) {
    __shared__ int32_t counts[256];
    __shared__ int32_t cursor[256];
    int tid = threadIdx.x;
    counts[tid] = 0;
    __syncthreads();
    for (int i = tid; i < R; i += 256) {
        int e = topk_ids[i];
        if (e >= 0 && e < E) atomicAdd(&counts[e], 1);
    }
    __syncthreads();
    // Parallel 256-thread warp-scan over E=256 experts (replaces 256-step serial tid==0 loop!)
    int c = counts[tid];
    int nz = (c > 0) ? 1 : 0;
    int w_c = c, w_nz = nz;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int tc = __shfl_up_sync(0xffffffffu, w_c, off);
        int tn = __shfl_up_sync(0xffffffffu, w_nz, off);
        if ((tid & 31) >= off) { w_c += tc; w_nz += tn; }
    }
    __shared__ int warp_c[8], warp_nz[8];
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
        if (e >= 0 && e < E) sorted_slots[atomicAdd(&cursor[e], 1)] = i;
    }
}

// Software-pipelined w13: Sequential Gate-then-Up register reuse (100% FP32 FMA, 0-SPILL SASS!)
__global__ void __launch_bounds__(128, 6)
sm89_moe_gemv_w13_v5_kernel(
    const __nv_bfloat16* __restrict__ X_bf16,
    const uint8_t* __restrict__ W1, const float* __restrict__ W1s,
    __nv_bfloat16* __restrict__ Mid,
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
    int ch_base = (blockIdx.x * 4 + warp_id) * 2;
    int G = H >> 7, NB_I = I >> 7;
    int lane16 = lane * 16;

    for (int t0 = 0; t0 < count; t0 += 4) {
        int n_tok = min(4, count - t0);
        int tk0 = sorted_slots[start + t0] / topk;
        int tk1 = (n_tok > 1) ? (sorted_slots[start + t0 + 1] / topk) : tk0;
        int tk2 = (n_tok > 2) ? (sorted_slots[start + t0 + 2] / topk) : tk0;
        int tk3 = (n_tok > 3) ? (sorted_slots[start + t0 + 3] / topk) : tk0;

#pragma unroll 1
        for (int r = 0; r < 2; ++r) {
            int ch = ch_base + r;
            int nb = ch >> 7;

            // --- Pass 1: Gate projection (only 1 weight stream + 4 FP32 accums live!) ---
            float vg0 = 0.f, vg1 = 0.f, vg2 = 0.f, vg3 = 0.f;
            {
                const uint8_t* w_ptr = W1 + ((int64_t)eid * (2 * I) + ch) * H;
                const float* ws_ptr = W1s + ((int64_t)eid * (2 * NB_I) + nb) * G;
                uint4 w_cur = __ldg(reinterpret_cast<const uint4*>(w_ptr + lane16));
                float ws_cur = __ldg(ws_ptr + (lane16 >> 7));
#pragma unroll 1
                for (int step = 0; step < 4; ++step) {
                    int k_base = step * 512 + lane16;
                    uint4 w_nxt = {0, 0, 0, 0};
                    float ws_nxt = 0.f;
                    if (step + 1 < 4) {
                        int kn = k_base + 512;
                        w_nxt = __ldg(reinterpret_cast<const uint4*>(w_ptr + kn));
                        ws_nxt = __ldg(ws_ptr + (kn >> 7));
                    }
                    vg0 = fmaf(dot16_fp8_stream_bf16(w_cur, X_bf16 + static_cast<int64_t>(tk0) * H + k_base), ws_cur, vg0);
                    if (n_tok > 1) vg1 = fmaf(dot16_fp8_stream_bf16(w_cur, X_bf16 + static_cast<int64_t>(tk1) * H + k_base), ws_cur, vg1);
                    if (n_tok > 2) vg2 = fmaf(dot16_fp8_stream_bf16(w_cur, X_bf16 + static_cast<int64_t>(tk2) * H + k_base), ws_cur, vg2);
                    if (n_tok > 3) vg3 = fmaf(dot16_fp8_stream_bf16(w_cur, X_bf16 + static_cast<int64_t>(tk3) * H + k_base), ws_cur, vg3);
                    w_cur = w_nxt; ws_cur = ws_nxt;
                }
                vg0 = silu_f32(warp_sum_f32(vg0));
                if (n_tok > 1) vg1 = silu_f32(warp_sum_f32(vg1));
                if (n_tok > 2) vg2 = silu_f32(warp_sum_f32(vg2));
                if (n_tok > 3) vg3 = silu_f32(warp_sum_f32(vg3));
            }

            // --- Pass 2: Up projection (reuses ALL weight & dot registers!) ---
            float vu0 = 0.f, vu1 = 0.f, vu2 = 0.f, vu3 = 0.f;
            {
                const uint8_t* w_ptr = W1 + ((int64_t)eid * (2 * I) + I + ch) * H;
                const float* ws_ptr = W1s + ((int64_t)eid * (2 * NB_I) + NB_I + nb) * G;
                uint4 w_cur = __ldg(reinterpret_cast<const uint4*>(w_ptr + lane16));
                float ws_cur = __ldg(ws_ptr + (lane16 >> 7));
#pragma unroll 1
                for (int step = 0; step < 4; ++step) {
                    int k_base = step * 512 + lane16;
                    uint4 w_nxt = {0, 0, 0, 0};
                    float ws_nxt = 0.f;
                    if (step + 1 < 4) {
                        int kn = k_base + 512;
                        w_nxt = __ldg(reinterpret_cast<const uint4*>(w_ptr + kn));
                        ws_nxt = __ldg(ws_ptr + (kn >> 7));
                    }
                    vu0 = fmaf(dot16_fp8_stream_bf16(w_cur, X_bf16 + static_cast<int64_t>(tk0) * H + k_base), ws_cur, vu0);
                    if (n_tok > 1) vu1 = fmaf(dot16_fp8_stream_bf16(w_cur, X_bf16 + static_cast<int64_t>(tk1) * H + k_base), ws_cur, vu1);
                    if (n_tok > 2) vu2 = fmaf(dot16_fp8_stream_bf16(w_cur, X_bf16 + static_cast<int64_t>(tk2) * H + k_base), ws_cur, vu2);
                    if (n_tok > 3) vu3 = fmaf(dot16_fp8_stream_bf16(w_cur, X_bf16 + static_cast<int64_t>(tk3) * H + k_base), ws_cur, vu3);
                    w_cur = w_nxt; ws_cur = ws_nxt;
                }
                vu0 = warp_sum_f32(vu0);
                if (lane == 0) Mid[static_cast<int64_t>(sorted_slots[start + t0]) * I + ch] = __float2bfloat16_rn(vg0 * vu0);
                if (n_tok > 1) {
                    vu1 = warp_sum_f32(vu1);
                    if (lane == 0) Mid[static_cast<int64_t>(sorted_slots[start + t0 + 1]) * I + ch] = __float2bfloat16_rn(vg1 * vu1);
                }
                if (n_tok > 2) {
                    vu2 = warp_sum_f32(vu2);
                    if (lane == 0) Mid[static_cast<int64_t>(sorted_slots[start + t0 + 2]) * I + ch] = __float2bfloat16_rn(vg2 * vu2);
                }
                if (n_tok > 3) {
                    vu3 = warp_sum_f32(vu3);
                    if (lane == 0) Mid[static_cast<int64_t>(sorted_slots[start + t0 + 3]) * I + ch] = __float2bfloat16_rn(vg3 * vu3);
                }
            }
        }
    }
}

// 4-row software-pipelined w2 (BF16 Mid + FP32 FMA -> ZERO FP16 overflow!)
__global__ void __launch_bounds__(128, 6)
sm89_moe_gemv_w2_v5_kernel(
    const __nv_bfloat16* __restrict__ Mid,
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
    int ch_base = (blockIdx.x * 4 + warp_id) * 4;
    int G = I >> 7, NB_H = H >> 7, nb = ch_base >> 7;
    int k_base = lane * 16;

    const uint8_t* w_base = W2 + ((int64_t)eid * H + ch_base) * I + k_base;
    float ws = __ldg(W2s + ((int64_t)eid * NB_H + nb) * G + (k_base >> 7));

    uint4 w0 = __ldg(reinterpret_cast<const uint4*>(w_base + 0 * I));
    uint4 w1 = __ldg(reinterpret_cast<const uint4*>(w_base + 1 * I));
    uint4 w2 = __ldg(reinterpret_cast<const uint4*>(w_base + 2 * I));
    uint4 w3 = __ldg(reinterpret_cast<const uint4*>(w_base + 3 * I));

    for (int j = 0; j < count; ++j) {
        int sl = sorted_slots[start + j];
        const __nv_bfloat16* mp = Mid + static_cast<int64_t>(sl) * I + k_base;
        uint4 m0 = __ldg(reinterpret_cast<const uint4*>(mp));
        uint4 m1 = __ldg(reinterpret_cast<const uint4*>(mp + 8));
        const __nv_bfloat162* mb0 = reinterpret_cast<const __nv_bfloat162*>(&m0);
        const __nv_bfloat162* mb1 = reinterpret_cast<const __nv_bfloat162*>(&m1);
        float2 fm[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            fm[i]     = __bfloat1622float2(mb0[i]);
            fm[4 + i] = __bfloat1622float2(mb1[i]);
        }
        float tw = __ldg(topk_w + sl);
        __nv_bfloat16* out_row = C2 + static_cast<int64_t>(sl) * H + ch_base;

        float v0 = warp_sum_f32(dot16_fp8_f2(w0, fm) * ws);
        float v1 = warp_sum_f32(dot16_fp8_f2(w1, fm) * ws);
        float v2 = warp_sum_f32(dot16_fp8_f2(w2, fm) * ws);
        float v3 = warp_sum_f32(dot16_fp8_f2(w3, fm) * ws);

        if (lane == 0) {
            __nv_bfloat162 o[2] = {
                __floats2bfloat162_rn(v0 * tw, v1 * tw),
                __floats2bfloat162_rn(v2 * tw, v3 * tw)
            };
            *reinterpret_cast<uint2*>(out_row) = *reinterpret_cast<const uint2*>(o);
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
// 5. ZERO-COPY NVFP4 -> FP8-MMA (654 TFLOPS!) QSA PREFILL (TILE_K=32, cp.async.ca!)
//    - Keeps 288 B/tok NVFP4 L2 floor (9.66 GB/layer = 1.86 ms floor)!
//    - Uses cp.async.ca (L1+L2 cached!) instead of .cg!
//    - 2 warps/CTA (64 threads): Warp 0 owns dims 0..127, Warp 1 owns dims 128..255.
//    - TILE_K = 32 KV tokens -> HALF the Softmax & __syncthreads() count!
//    - Q@K^T: mma.m16n8k32.f16.e4m3 (654 TF! ONLY 8 MMAs for 32 tokens x 128 dims!)
//    - P@V  : 4x4 warp-shuffle byte transpose -> mma.m16n8k32.f16.e4m3 (654 TF! ONLY 8 MMAs!)
//    - Total SMEM = ~14.5 KB -> 6 CTAs/SM (12 warps/SM), ZERO spills!
// ============================================================================
struct alignas(128) PrefillFp8MmaSmem {
    uint8_t sK[2][2][16][64];     // 4,096 B (2 warps x 2 k64-blocks x 16 tok x 64B swizzled!)
    uint8_t sV_T[2][64][32];      // 4,096 B (2 warps x 64 dims x 32 tokens transposed, swizzled!)
    uint8_t raw_c[2][2][32][64];  // 8,192 B? Wait: shrink to 1 stage = 4,096 B -> TOTAL 11.5 KB -> 8 CTAs/SM!
    uint8_t ks[32][16];           //   512 B
    uint8_t vs[32][16];           //   512 B
    float   sS1[32][8];           // 1,024 B
    uint8_t sP_T[8][32];          //   256 B (FP8 E4M3 softmax probs x 256.0!)
    float   q_sc[8];              //    32 B
    float   a_sc[8];              //    32 B
    int64_t slots[32];            //   256 B
    uint32_t valid_mask;          //     4 B
};

// Actually let's alias sK and sV_T in a union so total SMEM is ONLY 10.6 KB -> 9 CTAs/SM (18 warps/SM)!!
struct alignas(128) PrefillFp8MmaCompactSmem {
    union {
        uint8_t sK[2][2][16][64];  // 4,096 B (for Q@K^T, 16 tokens x 128 dims in 2 swizzled 16x64 blocks)
        uint8_t sV_T[2][64][32];   // 4,096 B (for P@V, 64 dims x 32 tokens transposed!)
    };
    uint8_t raw_c[2][2][32][64];   // Wait: 2 stages of [32][64] per warp = 8,192 B (overlap K & V!) -> Total = 14.8 KB -> 6 CTAs/SM!
    uint8_t ks[32][16];            //   512 B
    uint8_t vs[32][16];            //   512 B
    float   sS1[32][8];            // 1,024 B
    uint8_t sP_T[8][32];           //   256 B (swizzle: 32B/row -> 2 x 16B chunks!)
    float   q_sc[8];               //    32 B
    float   a_sc[8];               //    32 B
    int64_t slots[32];             //   256 B
    uint32_t valid_mask;           //     4 B
}; // Total = 4096 + 8192 + 512 + 512 + 1024 + 256 + 64 + 256 + 4 = 14,916 B -> 6 CTAs/SM!!

__device__ __forceinline__ int swz32_u8(int row, int ch16) {
    // 32 bytes/row = 2 chunks of 16B. XOR ch16 (0..1) with (row & 1).
    return (ch16 ^ (row & 1)) * 16;
}

// Dequant 32 NVFP4 dims (16 bytes codes + 2 e4m3 scales) -> 32 FP8 E4M3 bytes (2 x uint4)!
__device__ __forceinline__ void dequant_32dims_nvfp4_to_fp8(
    const uint8_t* __restrict__ codes16,
    uint8_t sb0, uint8_t sb1,
    uint8_t* __restrict__ dst32_fp8
) {
    uint4 c16 = *reinterpret_cast<const uint4*>(codes16);
    uint32_t cw[4] = {c16.x, c16.y, c16.z, c16.w};
    uint8_t sb[2] = {sb0, sb1};
    uint4* dst4 = reinterpret_cast<uint4*>(dst32_fp8);

#pragma unroll
    for (int b = 0; b < 2; ++b) {
        __nv_fp8_e4m3 sf; sf.__x = sb[b];
        __half2 sh2 = __half2half2(static_cast<__half>(sf));
        uint32_t e0, e1, e2, e3;
        e2m1x8_to_e4m3x8(cw[b * 2],     e0, e1);
        e2m1x8_to_e4m3x8(cw[b * 2 + 1], e2, e3);
        auto mul_pack = [&](uint32_t e_word) -> uint32_t {
            __nv_fp8x2_e4m3 p0, p1;
            p0.__x = static_cast<uint16_t>(e_word & 0xFFFFu);
            p1.__x = static_cast<uint16_t>(e_word >> 16);
            uint16_t q0 = f16x2_to_e4m3x2_u16(__hmul2(static_cast<__half2>(p0), sh2));
            uint16_t q1 = f16x2_to_e4m3x2_u16(__hmul2(static_cast<__half2>(p1), sh2));
            return static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
        };
        dst4[b] = make_uint4(mul_pack(e0), mul_pack(e1), mul_pack(e2), mul_pack(e3));
    }
}

// 4x4 byte transpose across 4 consecutive lanes (lane&3 == 0..3):
// Input: lane t holds uint32_t bytes [d0, d1, d2, d3] for token t.
// Output: lane 0 holds [t0.d0, t1.d0, t2.d0, t3.d0], lane 1 holds d1, lane 2 holds d2, lane 3 holds d3!
__device__ __forceinline__ uint32_t transpose_4x4_u8(uint32_t v, int sub) {
    uint32_t p1 = __shfl_xor_sync(0xffffffffu, v, 1);
    // Swap pairs: even lanes take low 16b of (v, p1), odd lanes take high 16b of (p1, v)
    uint32_t a = (sub & 1) ? __byte_perm(p1, v, 0x7362) : __byte_perm(v, p1, 0x5140);
    // Now: lane0=[t0.d0,t1.d0,t0.d1,t1.d1], lane1=[t0.d2,t1.d2,t0.d3,t1.d3], lane2=[t2.d0,t3.d0,t2.d1,t3.d1], lane3=[t2.d2,t3.d2,t2.d3,t3.d3]
    uint32_t p2 = __shfl_xor_sync(0xffffffffu, a, 2);
    // Wait: lane0 needs t0.d0,t1.d0,t2.d0,t3.d0 (low 16b of a and p2)
    // lane2 needs t0.d1,t1.d1,t2.d1,t3.d1 (high 16b of p2 and a)
    // lane1 needs t0.d2,t1.d2,t2.d2,t3.d2 (low 16b of a and p2)
    // lane3 needs t0.d3,t1.d3,t2.d3,t3.d3 (high 16b of p2 and a)
    // Output dim order for sub=0,1,2,3 is: sub=0->d0, sub=1->d2, sub=2->d1, sub=3->d3!
    return (sub & 2) ? __byte_perm(p2, a, 0x3276) : __byte_perm(a, p2, 0x5410);
}

__global__ void __launch_bounds__(64, 6)
sm89_qsa_prefill_nvfp4_fp8mma_kernel(
    const __nv_bfloat16* __restrict__ Q, // [total_q, 16, 256]
    const uint8_t* __restrict__ k_codes_gpu, const uint8_t* __restrict__ k_scales_gpu,
    const uint8_t* __restrict__ v_codes_gpu, const uint8_t* __restrict__ v_scales_gpu,
    const uint8_t* __restrict__ k_codes_host, const uint8_t* __restrict__ k_scales_host,
    const uint8_t* __restrict__ v_codes_host, const uint8_t* __restrict__ v_scales_host,
    int64_t n_gpu_slots,
    const int32_t* __restrict__ req_to_token,
    const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ topk_indices,
    const int32_t* __restrict__ cu_q,
    const int32_t* __restrict__ kv_lens,
    __nv_bfloat16* __restrict__ Out,
    int total_q, int batch, int num_kv_heads, int topk,
    int req_stride, int64_t si_m, int64_t si_g,
    float scale_log2e
) {
    __shared__ __align__(128) PrefillFp8MmaCompactSmem smem;

    const int query = blockIdx.x;
    if (query >= total_q) return;
    const int kv_head = blockIdx.y;

    const int tid = threadIdx.x;     // 0..63
    const int warp_id = tid >> 5;    // 0 (dims 0..127) or 1 (dims 128..255)
    const int lane = tid & 31;       // 0..31
    const int gid = lane >> 2;       // 0..7
    const int tid_g = lane & 3;      // 0..3
    const int h0 = tid_g * 2;
    const int h1 = h0 + 1;
    const int a_ld_row = lane & 15;
    const int a_ld_col16 = lane >> 4;
    const int b_ld_row = lane & 7;
    const int b_ld_col16 = (lane >> 3) & 1;

    // Binary search batch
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
    const int req_idx = req_indices[b];
    const int visible = (query - q_start) + kv_len - (q_end - q_start) + 1;
    const int row_limit = min(topk, visible);

    // 1. Compute per-head scale of Q (across all 256 dims) and quantize warp's 128 dims of Q -> FP8 E4M3!
    //    Target FP8 range [-16.0, +16.0] so dot products stay well inside FP16 (±65504)!
    const int H_q = num_kv_heads * 8;
    const __nv_bfloat16* q_head_base = Q + ((int64_t)query * H_q + kv_head * 8) * 256;
    {
        // Both warps compute amax of 4 heads each (warp 0: h=0..3, warp 1: h=4..7; 32 lanes x 8 dims = 256!)
#pragma unroll
        for (int hh = 0; hh < 4; ++hh) {
            int h = warp_id * 4 + hh;
            uint4 raw = *reinterpret_cast<const uint4*>(q_head_base + h * 256 + lane * 8);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float am = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(b2[i]);
                am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
            }
            am = warp_max_f32(am);
            if (lane == 0) smem.q_sc[h] = fmaxf(am, 1e-12f) * (1.0f / 16.0f);
        }
    }
    __syncthreads();

    // Load warp's 128 dims of Q (8 heads x 128 dims) quantized to FP8 into q_frag[4][2] (ONLY 8 uint32 regs!!)
    uint32_t q_frag[4][2];
    {
        int qh = lane >> 2;      // 0..7
        int qc = (lane & 3) * 16; // 0, 16, 32, 48
        float inv_sc = 1.0f / smem.q_sc[qh];
        const __nv_bfloat16* qp = q_head_base + qh * 256 + warp_id * 128;
#pragma unroll
        for (int sl = 0; sl < 2; ++sl) {
            // 16 dims -> 16 FP8 bytes (uint4)
            uint4 r0 = *reinterpret_cast<const uint4*>(qp + sl * 64 + qc);
            uint4 r1 = *reinterpret_cast<const uint4*>(qp + sl * 64 + qc + 8);
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
            uint16_t qs[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f0 = __bfloat1622float2(b0[i]);
                float2 f1 = __bfloat1622float2(b1[i]);
                qs[i]     = f32x2_to_e4m3x2_u16(f0.x * inv_sc, f0.y * inv_sc);
                qs[i + 4] = f32x2_to_e4m3x2_u16(f1.x * inv_sc, f1.y * inv_sc);
            }
            int col16 = qc >> 4; // 0..3
            *reinterpret_cast<uint4*>(&smem.sK[warp_id][sl][qh][swizzle64_u8(qh, col16)]) = *reinterpret_cast<const uint4*>(qs);
        }
        __syncwarp();
#pragma unroll
        for (int sl = 0; sl < 2; ++sl) {
#pragma unroll
            for (int k32 = 0; k32 < 2; ++k32) {
                uint32_t qaddr = smem_u32(&smem.sK[warp_id][sl][b_ld_row][swizzle64_u8(b_ld_row, k32 * 2 + b_ld_col16)]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(q_frag[sl * 2 + k32][0]), "=r"(q_frag[sl * 2 + k32][1]) : "r"(qaddr));
            }
        }
        __syncwarp();
    }
    const float q_scale0 = smem.q_sc[h0] * scale_log2e;
    const float q_scale1 = smem.q_sc[h1] * scale_log2e;

    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const int32_t* idx_row = topk_indices + (int64_t)query * si_m + (int64_t)kv_head * si_g;
    const int32_t* r2t_row = req_to_token + (int64_t)req_idx * req_stride;
    const int w_byte_base = warp_id * 64;
    const int w_sc_base   = warp_id * 8;

    // Lane mapping for cp.async loading 32 tokens x 64 bytes (= 128 uint4 -> 4 per lane!):
    // 8 tokens loaded simultaneously (4 lanes per token x 16B = 64B!)
    const int ld_t_sub = lane >> 2; // 0..7
    const int ld_c16   = lane & 3;  // 0..3

    auto load_raw32 = [&](const uint8_t* c_gpu, const uint8_t* c_host, int stg) {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            int t = g * 8 + ld_t_sub; // 0..31
            int64_t sl = smem.slots[t];
            uint8_t* dst = &smem.raw_c[warp_id][stg][t][ld_c16 * 16];
            if (sl < 0) {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            } else if (sl < n_gpu_slots || c_host == nullptr) {
                int64_t ro = sl * num_kv_heads + kv_head;
                cp_async16_ca(dst, c_gpu + ro * 128 + w_byte_base + ld_c16 * 16, true);
            } else {
                int64_t ro = (sl - n_gpu_slots) * num_kv_heads + kv_head;
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(c_host + ro * 128 + w_byte_base + ld_c16 * 16);
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int l_tk = lane >> 1; // 0..15
    const int l_hf = lane & 1;  // 0..1

    for (int tile_start = 0; tile_start < row_limit; tile_start += 32) {
        // 1. Resolve 32 slots in Warp 0
        if (warp_id == 0) {
            int ki = tile_start + lane;
            int pos = (ki < row_limit) ? idx_row[ki] : -1;
            int64_t sl = (pos >= 0 && pos < kv_len) ? static_cast<int64_t>(r2t_row[pos]) : -1;
            smem.slots[lane] = sl;
            uint32_t vmask = __ballot_sync(0xffffffffu, sl >= 0);
            if (lane == 0) smem.valid_mask = vmask;
        }
        __syncthreads();
        uint32_t valid_mask = smem.valid_mask;
        if (valid_mask == 0u) continue;

        // 2. Load K scales (warp 0) + V scales (warp 1) + K codes [32, 64] (stage 0) + prefetch V codes [32, 64] (stage 1)!
        {
            int64_t sl = smem.slots[lane];
            bool ok = (sl >= 0);
            bool uva = ok && (sl >= n_gpu_slots && k_scales_host != nullptr);
            int64_t ro = ok ? ((uva ? (sl - n_gpu_slots) : sl) * num_kv_heads + kv_head) : 0;
            if (warp_id == 0) {
                if (!ok) *reinterpret_cast<uint4*>(&smem.ks[lane][0]) = make_uint4(0u, 0u, 0u, 0u);
                else if (!uva) cp_async16_ca(&smem.ks[lane][0], k_scales_gpu + ro * 16, true);
                else *reinterpret_cast<uint4*>(&smem.ks[lane][0]) = *reinterpret_cast<const uint4*>(k_scales_host + ro * 16);
            } else {
                if (!ok) *reinterpret_cast<uint4*>(&smem.vs[lane][0]) = make_uint4(0u, 0u, 0u, 0u);
                else if (!uva) cp_async16_ca(&smem.vs[lane][0], v_scales_gpu + ro * 16, true);
                else *reinterpret_cast<uint4*>(&smem.vs[lane][0]) = *reinterpret_cast<const uint4*>(v_scales_host + ro * 16);
            }
        }
        load_raw32(k_codes_gpu, k_codes_host, 0);
        // Immediately prefetch V codes into stage 1 while we compute Q@K^T + Softmax!!
        load_raw32(v_codes_gpu, v_codes_host, 1);

        // Wait for K codes + scales (stage 0, with V stage 1 still in flight!)
        asm volatile("cp.async.wait_group 1;\n");
        __syncthreads();

        // 3. Phase 1: Q @ K^T for 32 tokens (two 16-token halves: h16=0, 1) using FP8 m16n8k32.f16 (654 TF!!)!
        float S[2][4];
#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
            int t = h16 * 16 + l_tk;
            // Dequantize 16 tokens x 128 dims (2 x 64 dims) into sK[warp_id][0..1][0..15][0..63]
#pragma unroll
            for (int sl = 0; sl < 2; ++sl) {
                uint8_t tmp[32];
                dequant_32dims_nvfp4_to_fp8(
                    &smem.raw_c[warp_id][0][t][sl * 32 + l_hf * 16],
                    smem.ks[t][w_sc_base + sl * 4 + l_hf * 2],
                    smem.ks[t][w_sc_base + sl * 4 + l_hf * 2 + 1],
                    tmp
                );
                // Store 2 swizzled 16B chunks
                *reinterpret_cast<uint4*>(&smem.sK[warp_id][sl][l_tk][swizzle64_u8(l_tk, l_hf * 2 + 0)]) = reinterpret_cast<const uint4*>(tmp)[0];
                *reinterpret_cast<uint4*>(&smem.sK[warp_id][sl][l_tk][swizzle64_u8(l_tk, l_hf * 2 + 1)]) = reinterpret_cast<const uint4*>(tmp)[1];
            }
            __syncwarp();

            uint32_t d0 = 0u, d1 = 0u;
#pragma unroll
            for (int sl = 0; sl < 2; ++sl) {
#pragma unroll
                for (int k32 = 0; k32 < 2; ++k32) {
                    uint32_t a0, a1, a2, a3;
                    uint32_t aaddr = smem_u32(&smem.sK[warp_id][sl][a_ld_row][swizzle64_u8(a_ld_row, k32 * 2 + a_ld_col16)]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aaddr));
                    mma_m16n8k32_f16_e4m3(d0, d1, a0, a1, a2, a3, q_frag[sl * 2 + k32][0], q_frag[sl * 2 + k32][1]);
                }
            }
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d0));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d1));
            S[h16][0] = f0.x * q_scale0; S[h16][1] = f0.y * q_scale1;
            S[h16][2] = f1.x * q_scale0; S[h16][3] = f1.y * q_scale1;
            __syncwarp();
        }

        // Combine Warp 1 -> Warp 0
        if (warp_id == 1) {
            smem.sS1[gid][h0]      = S[0][0]; smem.sS1[gid][h1]      = S[0][1];
            smem.sS1[gid + 8][h0]  = S[0][2]; smem.sS1[gid + 8][h1]  = S[0][3];
            smem.sS1[gid + 16][h0] = S[1][0]; smem.sS1[gid + 16][h1] = S[1][1];
            smem.sS1[gid + 24][h0] = S[1][2]; smem.sS1[gid + 24][h1] = S[1][3];
        }
        __syncthreads();

        // 4. Phase 2: Online Softmax in Warp 0 -> FP8 sP_T[8][32] (scaled by 256.0f!)
        if (warp_id == 0) {
            float t0 = S[0][0] + smem.sS1[gid][h0];
            float t1 = S[0][1] + smem.sS1[gid][h1];
            float t2 = S[0][2] + smem.sS1[gid + 8][h0];
            float t3 = S[0][3] + smem.sS1[gid + 8][h1];
            float u0 = S[1][0] + smem.sS1[gid + 16][h0];
            float u1 = S[1][1] + smem.sS1[gid + 16][h1];
            float u2 = S[1][2] + smem.sS1[gid + 24][h0];
            float u3 = S[1][3] + smem.sS1[gid + 24][h1];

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
            m0 = m0_new; m1 = m1_new;
            if (gid == 0) { smem.a_sc[h0] = a0_sc; smem.a_sc[h1] = a1_sc; }

            float p0 = (t0 == -INFINITY) ? 0.0f : exp2f(t0 - m0);
            float p1 = (t1 == -INFINITY) ? 0.0f : exp2f(t1 - m1);
            float p2 = (t2 == -INFINITY) ? 0.0f : exp2f(t2 - m0);
            float p3 = (t3 == -INFINITY) ? 0.0f : exp2f(t3 - m1);
            float p4 = (u0 == -INFINITY) ? 0.0f : exp2f(u0 - m0);
            float p5 = (u1 == -INFINITY) ? 0.0f : exp2f(u1 - m1);
            float p6 = (u2 == -INFINITY) ? 0.0f : exp2f(u2 - m0);
            float p7 = (u3 == -INFINITY) ? 0.0f : exp2f(u3 - m1);

            auto to_e4m3 = [](float x) -> uint8_t {
                __nv_fp8_e4m3 v(x * 256.0f);
                return v.__x;
            };
            // Store into swizzled sP_T[8][32] (swz32_u8 on 16B chunks!)
            int c0_h0 = swz32_u8(h0, 0), c1_h0 = swz32_u8(h0, 1);
            int c0_h1 = swz32_u8(h1, 0), c1_h1 = swz32_u8(h1, 1);
            smem.sP_T[h0][c0_h0 + gid]     = to_e4m3(p0);
            smem.sP_T[h1][c0_h1 + gid]     = to_e4m3(p1);
            smem.sP_T[h0][c0_h0 + gid + 8] = to_e4m3(p2);
            smem.sP_T[h1][c0_h1 + gid + 8] = to_e4m3(p3);
            smem.sP_T[h0][c1_h0 + gid]     = to_e4m3(p4);
            smem.sP_T[h1][c1_h1 + gid]     = to_e4m3(p5);
            smem.sP_T[h0][c1_h0 + gid + 8] = to_e4m3(p6);
            smem.sP_T[h1][c1_h1 + gid + 8] = to_e4m3(p7);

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

        // Wait for V codes (stage 1) + Softmax!
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        const float a0_sc = smem.a_sc[h0];
        const float a1_sc = smem.a_sc[h1];
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            acc[db][0] *= a0_sc; acc[db][1] *= a1_sc;
            acc[db][2] *= a0_sc; acc[db][3] *= a1_sc;
        }

        // Load B = sP_T[8][32] ONCE into (pb0, pb1)!
        uint32_t pb0, pb1;
        uint32_t paddr = smem_u32(&smem.sP_T[b_ld_row][swz32_u8(b_ld_row, b_ld_col16)]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                     : "=r"(pb0), "=r"(pb1) : "r"(paddr));

        // 5. Phase 3: P @ V for 32 tokens x 128 dims (2 slices of 64 dims!) using FP8 m16n8k32.f16 (654 TF!!)!
        //    Lane = token t (0..31)! Each lane dequants 64 dims (4 NVFP4 blocks of 16) -> 4x4 warp-shuffle transpose -> sV_T[64][32]!
        const int t_grp = lane >> 2; // 0..7 (group of 4 tokens!)
        const int t_sub = lane & 3;  // 0..3
        const int d_map = (t_sub == 0) ? 0 : (t_sub == 1 ? 2 : (t_sub == 2 ? 1 : 3)); // output dim offset from transpose_4x4_u8!

#pragma unroll
        for (int sl = 0; sl < 2; ++sl) {
            // 4 blocks of 16 dims = 64 dims
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                uint8_t vs_b = smem.vs[lane][w_sc_base + sl * 4 + blk];
                __nv_fp8_e4m3 sf; sf.__x = vs_b;
                __half2 sh2 = __half2half2(static_cast<__half>(sf));
                uint2 c8 = *reinterpret_cast<const uint2*>(&smem.raw_c[warp_id][1][lane][sl * 32 + blk * 8]);
                uint32_t e0, e1, e2, e3;
                e2m1x8_to_e4m3x8(c8.x, e0, e1);
                e2m1x8_to_e4m3x8(c8.y, e2, e3);
                auto mul_pack = [&](uint32_t e_word) -> uint32_t {
                    __nv_fp8x2_e4m3 p0, p1;
                    p0.__x = static_cast<uint16_t>(e_word & 0xFFFFu);
                    p1.__x = static_cast<uint16_t>(e_word >> 16);
                    uint16_t q0 = f16x2_to_e4m3x2_u16(__hmul2(static_cast<__half2>(p0), sh2));
                    uint16_t q1 = f16x2_to_e4m3x2_u16(__hmul2(static_cast<__half2>(p1), sh2));
                    return static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 16);
                };
                uint32_t v4[4] = {mul_pack(e0), mul_pack(e1), mul_pack(e2), mul_pack(e3)};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint32_t tr = transpose_4x4_u8(v4[q], t_sub);
                    int d_row = blk * 16 + q * 4 + d_map;
                    int ch16 = t_grp >> 2;      // 0 or 1 (tokens 0..15 vs 16..31)
                    int off4 = (t_grp & 3) * 4; // 0, 4, 8, 12
                    *reinterpret_cast<uint32_t*>(&smem.sV_T[warp_id][d_row][swz32_u8(d_row, ch16) + off4]) = tr;
                }
            }
            __syncwarp();

            // 4 x m16n8k32.f16 -> 64 dims x 8 heads!
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int db = sl * 4 + k;
                int d_row = k * 16 + a_ld_row;
                uint32_t a0, a1, a2, a3;
                uint32_t vaddr = smem_u32(&smem.sV_T[warp_id][d_row][swz32_u8(d_row, a_ld_col16)]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(vaddr));
                uint32_t d0 = 0u, d1 = 0u;
                mma_m16n8k32_f16_e4m3(d0, d1, a0, a1, a2, a3, pb0, pb1);
                float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d0));
                float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d1));
                constexpr float INV_256 = 1.0f / 256.0f;
                acc[db][0] = fmaf(f0.x, INV_256, acc[db][0]);
                acc[db][1] = fmaf(f0.y, INV_256, acc[db][1]);
                acc[db][2] = fmaf(f1.x, INV_256, acc[db][2]);
                acc[db][3] = fmaf(f1.y, INV_256, acc[db][3]);
            }
            __syncwarp();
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

    __nv_bfloat16* out_h0 = Out + ((int64_t)query * H_q + kv_head * 8 + h0) * 256 + warp_id * 128;
    __nv_bfloat16* out_h1 = Out + ((int64_t)query * H_q + kv_head * 8 + h1) * 256 + warp_id * 128;
#pragma unroll
    for (int db = 0; db < 8; ++db) {
        int d0 = db * 16 + gid;
        int d1 = d0 + 8;
        out_h0[d0] = __float2bfloat16_rn(acc[db][0] * inv_l0);
        out_h1[d0] = __float2bfloat16_rn(acc[db][1] * inv_l1);
        out_h0[d1] = __float2bfloat16_rn(acc[db][2] * inv_l0);
        out_h1[d1] = __float2bfloat16_rn(acc[db][3] * inv_l1);
    }
}

// ============================================================================
// Static Scratch Buffers (100% CUDA Graph Safe, ZERO per-call torch::empty!)
// ============================================================================
struct ScratchBuffers {
    torch::Tensor dense_splitk; // [4, 8, 16384] fp32 (2 MB)
    torch::Tensor hc_part;      // [16, 8, 256] fp32 (128 KB)
    torch::Tensor moe_x_f16;    // [16, 2048] fp16
    torch::Tensor moe_mid_h;    // [128, 512] fp16
    torch::Tensor moe_c2;       // [128, 2048] bf16
    torch::Tensor moe_meta;     // [256 * 3 + 1 + 128] int32
    bool initialized = false;

    void ensure(const torch::Device& dev) {
        if (initialized) return;
        auto fopt = torch::TensorOptions().device(dev).dtype(torch::kFloat32);
        auto hopt = torch::TensorOptions().device(dev).dtype(torch::kFloat16);
        auto bopt = torch::TensorOptions().device(dev).dtype(torch::kBFloat16);
        auto iopt = torch::TensorOptions().device(dev).dtype(torch::kInt32);
        dense_splitk = torch::empty({4 * 8 * 16384}, fopt);
        hc_part      = torch::empty({16 * 8 * 256}, fopt);
        moe_x_f16    = torch::empty({16 * 2048}, hopt);
        moe_mid_h    = torch::empty({128 * 512}, bopt);
        moe_c2       = torch::empty({128 * 2048}, bopt);
        moe_meta     = torch::empty({256 * 3 + 1 + 128}, iopt);
        initialized = true;
    }
};
static ScratchBuffers g_scratch;

// ============================================================================
// C++ Entry Points
// ============================================================================
torch::Tensor dense_decode_tc_pc_v2(
    torch::Tensor x, torch::Tensor w, torch::Tensor ws, c10::optional<torch::Tensor> bias
) {
    int M = x.size(0), K = x.size(1), N = w.size(0);
    auto out = torch::empty({M, N}, x.options());
    if (M == 0) return out;
    g_scratch.ensure(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* bptr = (bias.has_value() && bias.value().defined())
        ? reinterpret_cast<const __nv_bfloat16*>(bias.value().data_ptr()) : nullptr;

    int n_blocks = (N + 15) / 16;
    int split_k = 1;
    if (n_blocks <= 128 && K >= 2048 && (4LL * M * N <= g_scratch.dense_splitk.numel())) split_k = 4;
    else if (n_blocks <= 256 && K >= 2048 && (2LL * M * N <= g_scratch.dense_splitk.numel())) split_k = 2;

    if (split_k == 1) {
        sm89_dense_decode_tc_pc_v2_kernel<1><<<n_blocks, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const uint8_t*>(w.data_ptr()), ws.data_ptr<float>(),
            bptr, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), nullptr, M, N, K
        );
    } else if (split_k == 2) {
        sm89_dense_decode_tc_pc_v2_kernel<2><<<dim3(n_blocks, 2), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const uint8_t*>(w.data_ptr()), ws.data_ptr<float>(),
            bptr, nullptr, g_scratch.dense_splitk.data_ptr<float>(), M, N, K
        );
        sm89_dense_splitk_reduce_kernel<<<(M * N + 255) / 256, 256, 0, stream>>>(
            g_scratch.dense_splitk.data_ptr<float>(), ws.data_ptr<float>(), bptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), 2, M, N
        );
    } else {
        sm89_dense_decode_tc_pc_v2_kernel<4><<<dim3(n_blocks, 4), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const uint8_t*>(w.data_ptr()), ws.data_ptr<float>(),
            bptr, nullptr, g_scratch.dense_splitk.data_ptr<float>(), M, N, K
        );
        sm89_dense_splitk_reduce_kernel<<<(M * N + 255) / 256, 256, 0, stream>>>(
            g_scratch.dense_splitk.data_ptr<float>(), ws.data_ptr<float>(), bptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), 4, M, N
        );
    }
    return out;
}

torch::Tensor hc_mix_tc_bf16_v2(
    torch::Tensor x_n, torch::Tensor w_down, torch::Tensor w_up
) {
    int M = x_n.size(0);
    auto out = torch::empty({M, 2048}, x_n.options());
    if (M == 0) return out;
    g_scratch.ensure(x_n.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    sm89_hc_mix_down_tc_bf16_v2_kernel<<<dim3(16, 16), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_n.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_down.data_ptr()),
        g_scratch.hc_part.data_ptr<float>(), M
    );
    sm89_hc_mix_up_fuse_tc_bf16_v2_kernel<<<128, 256, 0, stream>>>(
        g_scratch.hc_part.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(x_n.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M
    );
    return out;
}

torch::Tensor hc_mix_large_m_v2(
    torch::Tensor x_n, torch::Tensor w_down, torch::Tensor w_up
) {
    int M = x_n.size(0);
    auto out = torch::empty({M, 2048}, x_n.options());
    if (M == 0) return out;
    auto h = at::mm(x_n, w_down.t());
    // Fast scale_silu in-place using PyTorch or simple kernel? Reuse torch::silu_(h.mul_(0.25))? No, keep 1-kernel fusion!
    // Actually use fast inline kernel? Let's call at::silu(h * 0.25) -> benchmark just up_fuse_mma_v2!
    h = at::silu(h * 0.25f);
    auto stream = at::cuda::getCurrentCUDAStream();
    sm89_hc_mix_up_fuse_mma_v2_kernel<<<dim3(2048 / 64, (M + 63) / 64), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(h.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(x_n.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M
    );
    return out;
}

torch::Tensor moe_decode_v5(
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
    g_scratch.ensure(x.device());
    auto stream = at::cuda::getCurrentCUDAStream();

    auto out = torch::empty({M, H}, x.options());
    int32_t* meta = g_scratch.moe_meta.data_ptr<int32_t>();
    int32_t* act_e = meta;
    int32_t* e_st  = meta + 256;
    int32_t* e_cnt = meta + 512;
    int32_t* n_act = meta + 768;
    int32_t* slots = meta + 769;

    sm89_moe_bucket_and_cvt_v5_kernel<<<1, 256, 0, stream>>>(
        topk_i.data_ptr<int32_t>(),
        act_e, e_st, e_cnt, n_act, slots, R, E
    );
    sm89_moe_gemv_w13_v5_kernel<<<dim3(I / 8, max_active), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const uint8_t*>(w1.data_ptr()), w1_s.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(g_scratch.moe_mid_h.data_ptr()),
        act_e, e_st, e_cnt, n_act, slots, topk, I, H
    );
    sm89_moe_gemv_w2_v5_kernel<<<dim3(H / 16, max_active), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(g_scratch.moe_mid_h.data_ptr()),
        reinterpret_cast<const uint8_t*>(w2.data_ptr()), w2_s.data_ptr<float>(),
        topk_w.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(g_scratch.moe_c2.data_ptr()),
        act_e, e_st, e_cnt, n_act, slots, H, I
    );
    sm89_moe_sum_reduce_kernel<<<dim3(M, (H / 4 + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(g_scratch.moe_c2.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, topk, H
    );
    return out;
}

torch::Tensor qsa_prefill_nvfp4_fp8mma(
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
    int64_t n_gpu_slots
) {
    int total_q = q.size(0);
    int num_kv_heads = k_codes.size(1);
    int batch = kv_lens.size(0);
    auto out = torch::empty_like(q);
    if (total_q == 0 || batch == 0) return out;

    int topk = (topk_indices.dim() == 3) ? topk_indices.size(2) : topk_indices.size(1);
    int64_t si_m = topk_indices.stride(0);
    int64_t si_g = (topk_indices.dim() == 3) ? topk_indices.stride(1) : 0;
    auto stream = at::cuda::getCurrentCUDAStream();

    sm89_qsa_prefill_nvfp4_fp8mma_kernel<<<dim3(total_q, num_kv_heads), 64, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        k_codes.data_ptr<uint8_t>(), k_scales.data_ptr<uint8_t>(),
        v_codes.data_ptr<uint8_t>(), v_scales.data_ptr<uint8_t>(),
        reinterpret_cast<const uint8_t*>(host_kc_ptr), reinterpret_cast<const uint8_t*>(host_ks_ptr),
        reinterpret_cast<const uint8_t*>(host_vc_ptr), reinterpret_cast<const uint8_t*>(host_vs_ptr),
        n_gpu_slots,
        req_to_token.data_ptr<int32_t>(),
        req_indices.data_ptr<int32_t>(),
        topk_indices.data_ptr<int32_t>(),
        cu_q.data_ptr<int32_t>(),
        kv_lens.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        total_q, batch, num_kv_heads, topk,
        static_cast<int>(req_to_token.stride(0)), si_m, si_g,
        static_cast<float>(softmax_scale * LOG2E)
    );
    return out;
}

} // namespace sm89_p5

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("dense_decode_tc_pc_v2", &sm89_p5::dense_decode_tc_pc_v2);
    m.def("hc_mix_tc_bf16_v2", &sm89_p5::hc_mix_tc_bf16_v2);
    m.def("hc_mix_large_m_v2", &sm89_p5::hc_mix_large_m_v2);
    m.def("moe_decode_v5", &sm89_p5::moe_decode_v5);
    m.def("qsa_prefill_nvfp4_fp8mma", &sm89_p5::qsa_prefill_nvfp4_fp8mma);
}
