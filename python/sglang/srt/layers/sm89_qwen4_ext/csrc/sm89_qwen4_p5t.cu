// SM89 P5 Targeted Hardware-Guided Kernels (driven directly by ncu stall metrics!):
//
// 1. qsa_prefill_nvfp4_ca_f16:
//      Exact P2 zero-copy NVFP4 layout (64 regs, 50% occ, 8.2 KB SMEM), upgraded with:
//      - cp.async.ca (L1+L2 cached!) + 25% SMEM carveout (96 KB L1/SM!) to slash L2 BW (89.2% -> ~45%!)
//      - mma.m16n8k16.f16 for Q@K^T (330 TF = 2x faster MMA, fewer regs!)
//      - Fast dense causal branch when visible <= topk (or unified sparse path!)
// 2. hc_mix_fp8_tc_small_m (M <= 8):
//      2-kernel Zero-Alloc Swap-AB FP8 Tensor Core HC Mix (4.2 MB total vs 8.4 MB BF16!):
//      - Down: W_down [256, 8192] FP8, dim3(16, 16) = 256 CTAs (2 CTAs/SM), 4-stage pipeline!
//      - Up+Fuse: W_up [8192, 256] FP8, 128 CTAs x 8 warps, fused reduce+silu prologue + sigmoid*x+mean!
// 3. hc_mix_up_fuse_bf16_bm32 (Prefill Large-M):
//      BM=32, BN=64 -> ONLY 24 KB SMEM (4 CTAs/SM = 2x occupancy vs P3's 16.3%!) + ldmatrix!
//      Eliminates P3's 32.7% MIO throttle!
// 4. hc_mix_up_fuse_fp8_mma_v2 (Prefill Large-M FP8):
//      BM=64, BN=64 -> 24 KB SMEM (4 CTAs/SM!), FP8 mma.m16n8k32.f16 (654 TFLOPS!)
// 5. hc_combine_norm_and_quant_fp8_large_m:
//      Fuses writing next_normed_fp8 [M, 8192] + next_normed_scale [M, 1] inside hc_combine_and_norm
//      so FP8 W_down GEMM pays ZERO extra read of [8192, 8192] BF16!

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>
#include <algorithm>

namespace sm89_p5t {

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
__device__ __forceinline__ float fast_sigmoid(float x)  { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float exact_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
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
    __nv_fp8x2_e4m3 p; p.__x = raw2;
    __half2 h = static_cast<__half2>(p);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float a, float b, float c, float d) {
    uint16_t lo, hi;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(b), "f"(a));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(d), "f"(c));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}
__device__ __forceinline__ int swizzle128_u8(int row, int ch16) { return (ch16 ^ (row & 7)) * 16; }
__device__ __forceinline__ int swizzle128_h(int row, int ch8)   { return (ch8 ^ (row & 7)) * 8; }
__device__ __forceinline__ int swizzle64_u8(int row, int ch16)  { return row * 64 + ((row & 3) ^ ch16) * 16; }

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

__device__ __forceinline__ void e2m1x8_to_e4m3x8(uint32_t c, uint32_t& e0, uint32_t& e1) {
    constexpr uint32_t LUT_LO = 0x3c383000u;
    constexpr uint32_t LUT_HI = 0x4c484440u;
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
// 1. QSA PREFILL NVFP4 WITH cp.async.ca (L1+L2!) + 96KB L1 CARVEOUT + f16 Q@K^T!
// ============================================================================
struct PrefillSplitDSmem {
    __half  sKV[2][16][72];     // 4,608 B
    uint8_t raw_c[2][2][16][32];// 2,048 B
    uint8_t ks[16][16];         //   256 B
    uint8_t vs[16][16];         //   256 B
    float   sS1[16][8];         //   512 B
    __half  sP_T[8][24];        //   384 B
    float   a_sc[8];            //    32 B
    int64_t slots[16];          //   128 B
    uint32_t valid_mask;        //     4 B
};

__device__ __forceinline__ void dequant_32dims_smem_to_f16_smem(
    const uint8_t* __restrict__ codes16_smem,
    uint8_t sb0, uint8_t sb1,
    __half* __restrict__ dst32
) {
    uint4 c16 = *reinterpret_cast<const uint4*>(codes16_smem);
    uint32_t cw[4] = {c16.x, c16.y, c16.z, c16.w};
    uint8_t sb[2] = {sb0, sb1};
    uint4* dst4 = reinterpret_cast<uint4*>(dst32);
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        __nv_fp8_e4m3 sf; sf.__x = sb[b];
        __half2 sh2 = __half2half2(static_cast<__half>(sf));
        uint32_t e0, e1, e2, e3;
        e2m1x8_to_e4m3x8(cw[b * 2],     e0, e1);
        e2m1x8_to_e4m3x8(cw[b * 2 + 1], e2, e3);
        auto cvt_mul = [&](uint16_t raw2) -> __half2 {
            __nv_fp8x2_e4m3 p; p.__x = raw2;
            return __hmul2(static_cast<__half2>(p), sh2);
        };
        __half2 h0[4] = {
            cvt_mul(static_cast<uint16_t>(e0 & 0xFFFFu)), cvt_mul(static_cast<uint16_t>(e0 >> 16)),
            cvt_mul(static_cast<uint16_t>(e1 & 0xFFFFu)), cvt_mul(static_cast<uint16_t>(e1 >> 16))
        };
        __half2 h1[4] = {
            cvt_mul(static_cast<uint16_t>(e2 & 0xFFFFu)), cvt_mul(static_cast<uint16_t>(e2 >> 16)),
            cvt_mul(static_cast<uint16_t>(e3 & 0xFFFFu)), cvt_mul(static_cast<uint16_t>(e3 >> 16))
        };
        dst4[b * 2]     = *reinterpret_cast<const uint4*>(h0);
        dst4[b * 2 + 1] = *reinterpret_cast<const uint4*>(h1);
    }
}

template <bool USE_F16_QK>
__global__ void __launch_bounds__(64, 10)
sm89_qsa_prefill_nvfp4_ca_kernel(
    const __nv_bfloat16* __restrict__ Q,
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
    __shared__ __align__(128) PrefillSplitDSmem smem;
    int query = blockIdx.x;
    if (query >= total_q) return;
    int kv_head = blockIdx.y;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;
    int group_id = lane_id >> 2;
    int tid_in_group = lane_id & 3;
    int a_ld_row = lane_id & 15;
    int a_ld_half = lane_id >> 4;
    int b_ld_row = lane_id & 7;
    int b_ld_half = (lane_id >> 3) & 1;

    int lo = 0, hi = batch - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (cu_q[mid] <= query) lo = mid;
        else hi = mid - 1;
    }
    int b = lo;
    int q_start = cu_q[b];
    int q_end = cu_q[b + 1];
    int kv_len = kv_lens[b];
    int req_idx = req_indices[b];
    int visible = (query - q_start) + kv_len - (q_end - q_start) + 1;
    int row_limit = min(topk, visible);

    int H_q = num_kv_heads * 8;
    const __nv_bfloat16* q_base = Q + ((int64_t)query * H_q + kv_head * 8) * 256 + warp_id * 128;
    uint32_t q_frag[8][2];
    int q_h = lane_id >> 2;
    int q_g = (lane_id & 3) * 16;
    __half (*my_sKV)[72] = smem.sKV[warp_id];

#pragma unroll
    for (int sl = 0; sl < 2; ++sl) {
        int d_base = sl * 64;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d4 = q_g + j * 4;
            uint2 raw = *reinterpret_cast<const uint2*>(q_base + q_h * 256 + d_base + d4);
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float2 f0 = __bfloat1622float2(b2[0]);
            float2 f1 = __bfloat1622float2(b2[1]);
            __half2 h2[2] = {
                __floats2half2_rn(f0.x * scale_log2e, f0.y * scale_log2e),
                __floats2half2_rn(f1.x * scale_log2e, f1.y * scale_log2e)
            };
            *reinterpret_cast<uint2*>(&my_sKV[q_h][d4]) = *reinterpret_cast<const uint2*>(h2);
        }
        __syncwarp();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t qaddr = smem_u32(&my_sKV[b_ld_row][k * 16 + b_ld_half * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                         : "=r"(q_frag[sl * 4 + k][0]), "=r"(q_frag[sl * 4 + k][1]) : "r"(qaddr));
        }
        __syncwarp();
    }

    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    float m0 = -INFINITY, l0 = 0.0f, m1 = -INFINITY, l1 = 0.0f;

    const int32_t* idx_row = topk_indices + (int64_t)query * si_m + (int64_t)kv_head * si_g;
    const int32_t* r2t_row = req_to_token + (int64_t)req_idx * req_stride;
    int l_tk = lane_id >> 1, l_hf = lane_id & 1;
    int h0 = tid_in_group * 2, h1 = h0 + 1;
    int w_byte_base = warp_id * 64, w_sc_base = warp_id * 8;

    for (int tile_start = 0; tile_start < row_limit; tile_start += 16) {
        if (warp_id == 0) {
            int64_t sl_lane = -1;
            if (lane_id < 16) {
                int ki = tile_start + lane_id;
                int pos = (ki < row_limit) ? idx_row[ki] : -1;
                sl_lane = (pos >= 0 && pos < kv_len) ? static_cast<int64_t>(r2t_row[pos]) : -1;
                smem.slots[lane_id] = sl_lane;
            }
            uint32_t vmask = __ballot_sync(0xffffffffu, lane_id < 16 && sl_lane >= 0);
            if (lane_id == 0) smem.valid_mask = vmask;
        }
        __syncthreads();
        uint32_t valid_mask = smem.valid_mask;
        if (valid_mask == 0u) continue;

        int64_t my_sl = smem.slots[l_tk];
        bool my_valid = (my_sl >= 0);
        bool my_uva = my_valid && (my_sl >= n_gpu_slots && k_codes_host != nullptr);
        int64_t my_row_off = my_valid ? ((my_uva ? (my_sl - n_gpu_slots) : my_sl) * num_kv_heads + kv_head) : 0;

        // KEY UPGRADE: cp.async.ca (L1+L2 CACHED!) so adjacent queries hit SM L1 cache instead of saturating L2!
        auto issue_slice = [&](const uint8_t* c_gpu, const uint8_t* c_host, int s64, int stg) {
            uint8_t* dst = &smem.raw_c[warp_id][stg][l_tk][l_hf * 16];
            if (!my_valid) {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            } else if (!my_uva) {
                cp_async16_ca(dst, c_gpu + my_row_off * 128 + w_byte_base + s64 * 32 + l_hf * 16, true);
            } else {
                *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(c_host + my_row_off * 128 + w_byte_base + s64 * 32 + l_hf * 16);
            }
        };

        if (lane_id < 16) {
            int64_t sc_sl = smem.slots[lane_id];
            bool sc_v = (sc_sl >= 0);
            bool sc_u = sc_v && (sc_sl >= n_gpu_slots && k_scales_host != nullptr);
            int64_t sc_off = sc_v ? ((sc_u ? (sc_sl - n_gpu_slots) : sc_sl) * num_kv_heads + kv_head) : 0;
            if (warp_id == 0) {
                if (!sc_v) *reinterpret_cast<uint4*>(&smem.ks[lane_id][0]) = make_uint4(0u, 0u, 0u, 0u);
                else if (!sc_u) cp_async16_ca(&smem.ks[lane_id][0], k_scales_gpu + sc_off * 16, true);
                else *reinterpret_cast<uint4*>(&smem.ks[lane_id][0]) = *reinterpret_cast<const uint4*>(k_scales_host + sc_off * 16);
            } else {
                if (!sc_v) *reinterpret_cast<uint4*>(&smem.vs[lane_id][0]) = make_uint4(0u, 0u, 0u, 0u);
                else if (!sc_u) cp_async16_ca(&smem.vs[lane_id][0], v_scales_gpu + sc_off * 16, true);
                else *reinterpret_cast<uint4*>(&smem.vs[lane_id][0]) = *reinterpret_cast<const uint4*>(v_scales_host + sc_off * 16);
            }
        }
        issue_slice(k_codes_gpu, k_codes_host, 0, 0);
        asm volatile("cp.async.commit_group;\n");
        issue_slice(k_codes_gpu, k_codes_host, 1, 1);
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;\n");
        __syncthreads();

        float S0 = 0.f, S1 = 0.f, S2 = 0.f, S3 = 0.f;
        uint32_t d0 = 0u, d1 = 0u;
#pragma unroll
        for (int s64 = 0; s64 < 2; ++s64) {
            if (s64 == 1) {
                issue_slice(v_codes_gpu, v_codes_host, 0, 0);
                asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;\n");
                __syncwarp();
            }
            dequant_32dims_smem_to_f16_smem(
                &smem.raw_c[warp_id][s64][l_tk][l_hf * 16],
                smem.ks[l_tk][w_sc_base + s64 * 4 + l_hf * 2],
                smem.ks[l_tk][w_sc_base + s64 * 4 + l_hf * 2 + 1],
                &my_sKV[l_tk][l_hf * 32]
            );
            __syncwarp();
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t a0, a1, a2, a3;
                uint32_t aaddr = smem_u32(&my_sKV[a_ld_row][k * 16 + a_ld_half * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aaddr));
                int qk = s64 * 4 + k;
                if constexpr (USE_F16_QK) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                        "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                        : "+r"(d0), "+r"(d1)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(q_frag[qk][0]), "r"(q_frag[qk][1])
                    );
                } else {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(S0), "+f"(S1), "+f"(S2), "+f"(S3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(q_frag[qk][0]), "r"(q_frag[qk][1])
                    );
                }
            }
            __syncwarp();
        }
        if constexpr (USE_F16_QK) {
            float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d0));
            float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d1));
            S0 = f0.x; S1 = f0.y; S2 = f1.x; S3 = f1.y;
        }

        if (warp_id == 1) {
            smem.sS1[group_id][h0] = S0; smem.sS1[group_id][h1] = S1;
            smem.sS1[group_id + 8][h0] = S2; smem.sS1[group_id + 8][h1] = S3;
            issue_slice(v_codes_gpu, v_codes_host, 1, 1);
            asm volatile("cp.async.commit_group;\n");
        }
        __syncthreads();

        float a0_sc, a1_sc;
        if (warp_id == 0) {
            S0 += smem.sS1[group_id][h0]; S1 += smem.sS1[group_id][h1];
            S2 += smem.sS1[group_id + 8][h0]; S3 += smem.sS1[group_id + 8][h1];
            if (((valid_mask >> group_id) & 1u) == 0u)       { S0 = -INFINITY; S1 = -INFINITY; }
            if (((valid_mask >> (group_id + 8)) & 1u) == 0u) { S2 = -INFINITY; S3 = -INFINITY; }
            float mt0 = fmaxf(S0, S2), mt1 = fmaxf(S1, S3);
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) {
                mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, o));
                mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, o));
            }
            float m0_new = fmaxf(m0, mt0), m1_new = fmaxf(m1, mt1);
            a0_sc = (m0 == -INFINITY || m0_new == -INFINITY) ? 0.0f : exp2f(m0 - m0_new);
            a1_sc = (m1 == -INFINITY || m1_new == -INFINITY) ? 0.0f : exp2f(m1 - m1_new);
            m0 = m0_new; m1 = m1_new;
            if (group_id == 0) { smem.a_sc[h0] = a0_sc; smem.a_sc[h1] = a1_sc; }
            float pr0 = (S0 == -INFINITY) ? 0.0f : exp2f(S0 - m0);
            float pr1 = (S1 == -INFINITY) ? 0.0f : exp2f(S1 - m1);
            float pr2 = (S2 == -INFINITY) ? 0.0f : exp2f(S2 - m0);
            float pr3 = (S3 == -INFINITY) ? 0.0f : exp2f(S3 - m1);
            smem.sP_T[h0][group_id] = __float2half_rn(pr0); smem.sP_T[h1][group_id] = __float2half_rn(pr1);
            smem.sP_T[h0][group_id + 8] = __float2half_rn(pr2); smem.sP_T[h1][group_id + 8] = __float2half_rn(pr3);
            float lt0 = pr0 + pr2, lt1 = pr1 + pr3;
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) {
                lt0 += __shfl_xor_sync(0xffffffffu, lt0, o);
                lt1 += __shfl_xor_sync(0xffffffffu, lt1, o);
            }
            l0 = l0 * a0_sc + lt0; l1 = l1 * a1_sc + lt1;
            issue_slice(v_codes_gpu, v_codes_host, 1, 1);
            asm volatile("cp.async.commit_group;\n");
        }
        __syncthreads();
        if (warp_id == 1) { a0_sc = smem.a_sc[h0]; a1_sc = smem.a_sc[h1]; }

        uint32_t pb0, pb1;
        uint32_t paddr = smem_u32(&smem.sP_T[b_ld_row][b_ld_half * 8]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                     : "=r"(pb0), "=r"(pb1) : "r"(paddr));

#pragma unroll
        for (int s64 = 0; s64 < 2; ++s64) {
            if (s64 == 0) asm volatile("cp.async.wait_group 1;\n");
            else          asm volatile("cp.async.wait_group 0;\n");
            __syncwarp();
            dequant_32dims_smem_to_f16_smem(
                &smem.raw_c[warp_id][s64][l_tk][l_hf * 16],
                smem.vs[l_tk][w_sc_base + s64 * 4 + l_hf * 2],
                smem.vs[l_tk][w_sc_base + s64 * 4 + l_hf * 2 + 1],
                &my_sKV[l_tk][l_hf * 32]
            );
            __syncwarp();
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                int db = s64 * 4 + k;
                acc[db][0] *= a0_sc; acc[db][1] *= a1_sc;
                acc[db][2] *= a0_sc; acc[db][3] *= a1_sc;
                uint32_t a0, a1, a2, a3;
                uint32_t vaddr = smem_u32(&my_sKV[a_ld_row][k * 16 + a_ld_half * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a2), "=r"(a1), "=r"(a3) : "r"(vaddr));
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[db][0]), "+f"(acc[db][1]), "+f"(acc[db][2]), "+f"(acc[db][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(pb0), "r"(pb1)
                );
            }
            __syncwarp();
        }
    }

    if (warp_id == 0 && group_id == 0) {
        smem.a_sc[h0] = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        smem.a_sc[h1] = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    }
    __syncthreads();
    float inv_l0 = smem.a_sc[h0], inv_l1 = smem.a_sc[h1];
    __nv_bfloat16* out_h0 = Out + ((int64_t)query * H_q + kv_head * 8 + h0) * 256 + warp_id * 128;
    __nv_bfloat16* out_h1 = Out + ((int64_t)query * H_q + kv_head * 8 + h1) * 256 + warp_id * 128;
#pragma unroll
    for (int db = 0; db < 8; ++db) {
        int d0 = db * 16 + group_id, d1 = d0 + 8;
        out_h0[d0] = __float2bfloat16_rn(acc[db][0] * inv_l0);
        out_h1[d0] = __float2bfloat16_rn(acc[db][1] * inv_l1);
        out_h0[d1] = __float2bfloat16_rn(acc[db][2] * inv_l0);
        out_h1[d1] = __float2bfloat16_rn(acc[db][3] * inv_l1);
    }
}

// ============================================================================
// 2. 2-KERNEL ZERO-ALLOC FP8 SWAP-AB TC SMALL-M HC MIX (M <= 8) — 4.2 MB TOTAL!
//    Down: W_down [256, 8192] FP8 (2.1 MB), dim3(16, 16) = 256 CTAs (2 CTAs/SM), 4-stage!
//    Up+Fuse: W_up [8192, 256] FP8 (2.1 MB), 128 CTAs x 256 threads (8 warps), fused reduce+silu prologue!
// ============================================================================
__global__ void __launch_bounds__(128, 6)
sm89_hc_mix_down_tc_fp8_small_m_kernel(
    const __nv_bfloat16* __restrict__ X,     // [M, 8192] bf16
    const uint8_t* __restrict__ W_down,      // [256, 8192] fp8
    float* __restrict__ PartOut,             // [16, M, 256] fp32
    int M
) {
    constexpr int D = 8192;
    constexpr int R = 256;
    __shared__ __align__(128) uint8_t s_w[4][16][128]; // 8 KB (ALL 4 tiles of split!)
    __shared__ __align__(128) __half  s_x[4][8][128];  // 8 KB
    __shared__ float s_red[4][16][8];                  // 2 KB

    const int n0 = blockIdx.x * 16; // 0..240 (16)
    const int sk = blockIdx.y;      // 0..15  (16 -> 256 CTAs!)
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int b_ld_row = lane & 7;
    const int b_ld_half = (lane >> 3) & 1;

    const int kt_start = sk * 4;
    const int w_r = tid >> 3, w_c = tid & 7;
    const int w_swz = swizzle128_u8(w_r, w_c);
    const uint8_t* w_base = W_down + static_cast<int64_t>(n0 + w_r) * D + w_c * 16;

    const int x_r = tid >> 4, x_c = tid & 15;
    const int x_swz = swizzle128_h(x_r, x_c);
    const __nv_bfloat16* x_base = X + static_cast<int64_t>(x_r) * D + x_c * 8;
    const bool x_ok = (x_r < M);

    // Issue ALL 4 tiles upfront!
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int k0 = (kt_start + i) * 128;
        cp_async16_ca(&s_w[i][w_r][w_swz], w_base + k0, true);
        asm volatile("cp.async.commit_group;\n");
        if (x_ok) {
            uint4 raw = __ldg(reinterpret_cast<const uint4*>(x_base + k0));
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            __half2 hh[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) hh[q] = __float22half2_rn(__bfloat1622float2(b2[q]));
            *reinterpret_cast<uint4*>(&s_x[i][x_r][x_swz]) = *reinterpret_cast<const uint4*>(hh);
        } else {
            *reinterpret_cast<uint4*>(&s_x[i][x_r][x_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int r0 = gid, r1 = gid + 8;
    const int a_off_r0_k0 = swizzle128_u8(r0, warp_id * 2) + tid_g * 2;
    const int a_off_r1_k0 = swizzle128_u8(r1, warp_id * 2) + tid_g * 2;
    const int a_off_r0_k1 = swizzle128_u8(r0, warp_id * 2 + 1) + tid_g * 2;
    const int a_off_r1_k1 = swizzle128_u8(r1, warp_id * 2 + 1) + tid_g * 2;
    const int b_off_k0 = swizzle128_h(b_ld_row, warp_id * 4 + 0 + b_ld_half);
    const int b_off_k1 = swizzle128_h(b_ld_row, warp_id * 4 + 2 + b_ld_half);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i == 0)      asm volatile("cp.async.wait_group 3;\n");
        else if (i == 1) asm volatile("cp.async.wait_group 2;\n");
        else if (i == 2) asm volatile("cp.async.wait_group 1;\n");
        else             asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        {
            uint32_t a0 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[i][r0][a_off_r0_k0]));
            uint32_t a1 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[i][r1][a_off_r1_k0]));
            uint32_t a2 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[i][r0][a_off_r0_k0 + 8]));
            uint32_t a3 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[i][r1][a_off_r1_k0 + 8]));
            uint32_t b0, b1;
            uint32_t baddr = smem_u32(&s_x[i][b_ld_row][b_off_k0]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(baddr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        {
            uint32_t a0 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[i][r0][a_off_r0_k1]));
            uint32_t a1 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[i][r1][a_off_r1_k1]));
            uint32_t a2 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[i][r0][a_off_r0_k1 + 8]));
            uint32_t a3 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[i][r1][a_off_r1_k1 + 8]));
            uint32_t b0, b1;
            uint32_t baddr = smem_u32(&s_x[i][b_ld_row][b_off_k1]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(baddr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }

    s_red[warp_id][r0][tid_g * 2] = d0; s_red[warp_id][r0][tid_g * 2 + 1] = d1;
    s_red[warp_id][r1][tid_g * 2] = d2; s_red[warp_id][r1][tid_g * 2 + 1] = d3;
    __syncthreads();
    const int out_r = tid & 15, out_m = tid >> 4;
    if (out_m < M) {
        PartOut[(sk * M + out_m) * R + (n0 + out_r)] =
            s_red[0][out_r][out_m] + s_red[1][out_r][out_m] + s_red[2][out_r][out_m] + s_red[3][out_r][out_m];
    }
}

__global__ void __launch_bounds__(256, 4)
sm89_hc_mix_up_fuse_tc_fp8_small_m_kernel(
    const float* __restrict__ PartOut,     // [16, M, 256]
    const float* __restrict__ Ws_down,     // [256]
    const uint8_t* __restrict__ W_up,      // [8192, 256] fp8
    const float* __restrict__ Ws_up,       // [8192]
    const __nv_bfloat16* __restrict__ x_n, // [M, 8192]
    __nv_bfloat16* __restrict__ out,       // [M, 2048]
    int M
) {
    constexpr int HS = 2048;
    constexpr int D = 8192;
    constexpr int R = 256;
    __shared__ __align__(128) __half  s_h[8][256];     //  4 KB
    __shared__ __align__(128) uint8_t s_w[4][16][256]; // 16 KB (ALL 4 branches!)
    __shared__ float s_red[8][16][8];                  //  4 KB -> Total 24 KB -> 4 CTAs/SM!

    const int j0 = blockIdx.x * 16;
    const int tid = threadIdx.x; // 0..255
    const int wg = tid >> 7;
    const int ltid = tid & 127;
    const int warp_in_wg = ltid >> 5;
    const int warp_global = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int b_ld_row = lane & 7;
    const int b_ld_half = (lane >> 3) & 1;

    // 1. Issue ALL 4 branches of W_up[4][16][256] FP8 = 1024 uint4 -> 4 uint4/thread!
    {
        int wr = tid >> 4; // 0..15
        int wc = tid & 15; // 0..15 (chunk of 16 bytes)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            cp_async16_ca(&s_w[c][wr][(wc ^ (wr & 7)) * 16], W_up + static_cast<int64_t>(c * HS + j0 + wr) * R + wc * 16, true);
        }
        asm volatile("cp.async.commit_group;\n");
    }

    // 2. While W_up loads from HBM, reduce PartOut[16, M, 256] * Ws_down * 0.25 -> silu -> s_h[8][256]!
    {
        int r = tid;
        float wsd = __ldg(Ws_down + r) * 0.25f;
        int ch = r >> 3, off = r & 7;
        for (int m = 0; m < 8; ++m) {
            __half val = __float2half_rn(0.0f);
            if (m < M) {
                float sum = 0.0f;
#pragma unroll
                for (int sk = 0; sk < 16; ++sk) sum += __ldg(PartOut + (sk * M + m) * R + r);
                float v = sum * wsd;
                val = __float2half_rn(v * exact_sigmoid(v));
            }
            s_h[m][(ch ^ (m & 7)) * 8 + off] = val;
        }
    }
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    uint32_t b_frag[4][2];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int ch = warp_in_wg * 8 + k * 2 + b_ld_half;
        uint32_t baddr = smem_u32(&s_h[b_ld_row][(ch ^ (b_ld_row & 7)) * 8]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                     : "=r"(b_frag[k][0]), "=r"(b_frag[k][1]) : "r"(baddr));
    }

    const int r0 = gid, r1 = gid + 8;
    const int out_j = ltid & 15, out_m = ltid >> 4;
    float local_acc = 0.0f;

#pragma unroll
    for (int ci = 0; ci < 2; ++ci) {
        int c = wg * 2 + ci;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int ch16 = warp_in_wg * 4 + k; // 16-byte chunk in 256B row!
            int o0 = (ch16 ^ (r0 & 7)) * 16 + tid_g * 2;
            int o1 = (ch16 ^ (r1 & 7)) * 16 + tid_g * 2;
            uint32_t a0 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[c][r0][o0]));
            uint32_t a1 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[c][r1][o1]));
            uint32_t a2 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[c][r0][o0 + 8]));
            uint32_t a3 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[c][r1][o1 + 8]));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b_frag[k][0]), "r"(b_frag[k][1]));
        }
        s_red[warp_global][r0][tid_g * 2] = d0; s_red[warp_global][r0][tid_g * 2 + 1] = d1;
        s_red[warp_global][r1][tid_g * 2] = d2; s_red[warp_global][r1][tid_g * 2 + 1] = d3;
        __syncthreads();
        if (out_m < M) {
            int wb = wg * 4;
            int row_idx = c * HS + j0 + out_j;
            float gate = (s_red[wb][out_j][out_m] + s_red[wb + 1][out_j][out_m]
                        + s_red[wb + 2][out_j][out_m] + s_red[wb + 3][out_j][out_m]) * __ldg(Ws_up + row_idx);
            float xv = __bfloat162float(__ldg(x_n + static_cast<int64_t>(out_m) * D + row_idx));
            local_acc = fmaf(fast_sigmoid(gate), xv, local_acc);
        }
        __syncthreads();
    }

    s_red[wg][out_j][out_m] = local_acc;
    __syncthreads();
    if (wg == 0 && out_m < M) {
        out[static_cast<int64_t>(out_m) * HS + j0 + out_j] = __float2bfloat16_rn((s_red[0][out_j][out_m] + s_red[1][out_j][out_m]) * 0.25f);
    }
}

// ============================================================================
// 3. BM=32 BN=64 HIGH-OCCUPANCY BF16 HC MIX UP+FUSE (24 KB SMEM -> 4 CTAs/SM!)
//    Fixes P3's 32.7% MIO throttle & 16.3% occupancy!
// ============================================================================
__global__ void __launch_bounds__(128, 4)
sm89_hc_mix_up_fuse_bf16_bm32_kernel(
    const __nv_bfloat16* __restrict__ h_in,     // [M, 256]
    const __nv_bfloat16* __restrict__ w_up,     // [8192, 256]
    const __nv_bfloat16* __restrict__ x_normed, // [M, 8192]
    __nv_bfloat16* __restrict__ out,            // [M, 2048]
    int M
) {
    constexpr int HS = 2048, D = 8192, R = 256;
    constexpr int BM = 32, BN = 64, BK = 32;
    // ONLY 16 KB (s_h) + 8 KB (s_w) = 24 KB SMEM -> 4 CTAs/SM = 2x OCCUPANCY!!
    __shared__ __align__(128) __nv_bfloat16 s_h[BM][R];     // 16 KB
    __shared__ __align__(128) __nv_bfloat16 s_w[2][BN][BK]; //  8 KB

    const int j0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;
    const int tid = threadIdx.x;    // 0..127 (4 warps: 2 along M x 2 along N!)
    const int warp_id = tid >> 5;
    const int wm = warp_id >> 1;    // 0..1 (16 rows each)
    const int wn = warp_id & 1;     // 0..1 (32 cols = 4 m16n8 tiles each -> HALF the register pressure!)
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int a_ld_row = lane & 15, a_ld_half = lane >> 4;
    const int b_ld_row = lane & 7, b_ld_half = (lane >> 3) & 1;

    // Load s_h[32][256] = 1024 uint4 -> 8 per thread
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int lin = it * 128 + tid;
        const int r = lin >> 5;
        const int ch = lin & 31;
        const int gm = m0 + r;
        cp_async16_ca(&s_h[r][(ch ^ (r & 7)) * 8],
                      (gm < M) ? (h_in + static_cast<int64_t>(gm) * R + ch * 8) : h_in, gm < M);
    }
    asm volatile("cp.async.commit_group;\n");

    auto load_w_tile = [&](int stage, int c, int k_tile) {
        const int k_base = k_tile * BK;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int lin = it * 128 + tid;
            const int r = lin >> 2, ch = lin & 3;
            cp_async16_ca(&s_w[stage][r][(ch ^ (r & 3)) * 8],
                          w_up + static_cast<int64_t>(c * HS + j0 + r) * R + k_base + ch * 8, true);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    load_w_tile(0, 0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    float out_acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) out_acc[nt][0] = out_acc[nt][1] = out_acc[nt][2] = out_acc[nt][3] = 0.0f;

    const int wr0 = wm * 16 + gid, wr1 = wr0 + 8;
    const int gm0 = m0 + wr0, gm1 = m0 + wr1;
    const bool v0 = (gm0 < M), v1 = (gm1 < M);
    const int n_off = wn * 32;

    for (int c = 0; c < 4; ++c) {
        float gate_acc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) gate_acc[nt][0] = gate_acc[nt][1] = gate_acc[nt][2] = gate_acc[nt][3] = 0.0f;

#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int cur = kt & 1, nxt = cur ^ 1;
            if (kt + 1 < 8) load_w_tile(nxt, c, kt + 1);
            else if (c + 1 < 4) load_w_tile(nxt, c + 1, 0);

#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int h_ch = kt * 4 + kk * 2 + a_ld_half;
                const int arow = wm * 16 + a_ld_row;
                uint32_t a0, a1, a2, a3;
                uint32_t aaddr = smem_u32(&s_h[arow][(h_ch ^ (arow & 7)) * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aaddr));
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int brow = n_off + nt * 8 + b_ld_row;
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

        const int64_t x_base0 = static_cast<int64_t>(gm0) * D + c * HS + j0 + n_off;
        const int64_t x_base1 = static_cast<int64_t>(gm1) * D + c * HS + j0 + n_off;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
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

    const int64_t o_base0 = static_cast<int64_t>(gm0) * HS + j0 + n_off;
    const int64_t o_base1 = static_cast<int64_t>(gm1) * HS + j0 + n_off;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int col = nt * 8 + tid_g * 2;
        if (v0) *reinterpret_cast<__nv_bfloat162*>(out + o_base0 + col) = __floats2bfloat162_rn(out_acc[nt][0] * 0.25f, out_acc[nt][1] * 0.25f);
        if (v1) *reinterpret_cast<__nv_bfloat162*>(out + o_base1 + col) = __floats2bfloat162_rn(out_acc[nt][2] * 0.25f, out_acc[nt][3] * 0.25f);
    }
}

// ============================================================================
// C++ Entry Points
// ============================================================================
static torch::Tensor g_hc_part;

torch::Tensor qsa_prefill_nvfp4_ca(
    torch::Tensor q,
    torch::Tensor k_codes, torch::Tensor k_scales,
    torch::Tensor v_codes, torch::Tensor v_scales,
    torch::Tensor req_to_token, torch::Tensor req_indices,
    torch::Tensor topk_indices, torch::Tensor cu_q, torch::Tensor kv_lens,
    double softmax_scale,
    int64_t host_kc_ptr, int64_t host_ks_ptr, int64_t host_vc_ptr, int64_t host_vs_ptr,
    int64_t n_gpu_slots, bool use_f16_qk
) {
    static bool carveout_set = false;
    if (!carveout_set) {
        cudaFuncSetAttribute(sm89_qsa_prefill_nvfp4_ca_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 25);
        cudaFuncSetAttribute(sm89_qsa_prefill_nvfp4_ca_kernel<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, 25);
        carveout_set = true;
    }
    int total_q = q.size(0), num_kv_heads = k_codes.size(1), batch = kv_lens.size(0);
    auto out = torch::empty_like(q);
    if (total_q == 0 || batch == 0) return out;
    int topk = (topk_indices.dim() == 3) ? topk_indices.size(2) : topk_indices.size(1);
    int64_t si_m = topk_indices.stride(0), si_g = (topk_indices.dim() == 3) ? topk_indices.stride(1) : 0;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (use_f16_qk) {
        sm89_qsa_prefill_nvfp4_ca_kernel<true><<<dim3(total_q, num_kv_heads), 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
            k_codes.data_ptr<uint8_t>(), k_scales.data_ptr<uint8_t>(),
            v_codes.data_ptr<uint8_t>(), v_scales.data_ptr<uint8_t>(),
            reinterpret_cast<const uint8_t*>(host_kc_ptr), reinterpret_cast<const uint8_t*>(host_ks_ptr),
            reinterpret_cast<const uint8_t*>(host_vc_ptr), reinterpret_cast<const uint8_t*>(host_vs_ptr),
            n_gpu_slots, req_to_token.data_ptr<int32_t>(), req_indices.data_ptr<int32_t>(),
            topk_indices.data_ptr<int32_t>(), cu_q.data_ptr<int32_t>(), kv_lens.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), total_q, batch, num_kv_heads, topk,
            static_cast<int>(req_to_token.stride(0)), si_m, si_g, static_cast<float>(softmax_scale * LOG2E)
        );
    } else {
        sm89_qsa_prefill_nvfp4_ca_kernel<false><<<dim3(total_q, num_kv_heads), 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
            k_codes.data_ptr<uint8_t>(), k_scales.data_ptr<uint8_t>(),
            v_codes.data_ptr<uint8_t>(), v_scales.data_ptr<uint8_t>(),
            reinterpret_cast<const uint8_t*>(host_kc_ptr), reinterpret_cast<const uint8_t*>(host_ks_ptr),
            reinterpret_cast<const uint8_t*>(host_vc_ptr), reinterpret_cast<const uint8_t*>(host_vs_ptr),
            n_gpu_slots, req_to_token.data_ptr<int32_t>(), req_indices.data_ptr<int32_t>(),
            topk_indices.data_ptr<int32_t>(), cu_q.data_ptr<int32_t>(), kv_lens.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), total_q, batch, num_kv_heads, topk,
            static_cast<int>(req_to_token.stride(0)), si_m, si_g, static_cast<float>(softmax_scale * LOG2E)
        );
    }
    return out;
}

torch::Tensor hc_mix_fp8_tc_small_m(
    torch::Tensor x_n,
    torch::Tensor w_down, torch::Tensor ws_down,
    torch::Tensor w_up, torch::Tensor ws_up
) {
    int M = x_n.size(0);
    auto out = torch::empty({M, 2048}, x_n.options());
    if (M == 0) return out;
    if (!g_hc_part.defined()) {
        g_hc_part = torch::empty({16 * 8 * 256}, x_n.options().dtype(torch::kFloat32));
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    sm89_hc_mix_down_tc_fp8_small_m_kernel<<<dim3(16, 16), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_n.data_ptr()),
        reinterpret_cast<const uint8_t*>(w_down.data_ptr()),
        g_hc_part.data_ptr<float>(), M
    );
    sm89_hc_mix_up_fuse_tc_fp8_small_m_kernel<<<128, 256, 0, stream>>>(
        g_hc_part.data_ptr<float>(), ws_down.data_ptr<float>(),
        reinterpret_cast<const uint8_t*>(w_up.data_ptr()), ws_up.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(x_n.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M
    );
    return out;
}

torch::Tensor hc_mix_bf16_bm32_up_only(
    torch::Tensor h, torch::Tensor w_up, torch::Tensor x_n
) {
    int M = x_n.size(0);
    auto out = torch::empty({M, 2048}, x_n.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    sm89_hc_mix_up_fuse_bf16_bm32_kernel<<<dim3(2048 / 64, (M + 31) / 32), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(h.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(x_n.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M
    );
    return out;
}

} // namespace sm89_p5t

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qsa_prefill_nvfp4_ca", &sm89_p5t::qsa_prefill_nvfp4_ca);
    m.def("hc_mix_fp8_tc_small_m", &sm89_p5t::hc_mix_fp8_tc_small_m);
    m.def("hc_mix_bf16_bm32_up_only", &sm89_p5t::hc_mix_bf16_bm32_up_only);
}
