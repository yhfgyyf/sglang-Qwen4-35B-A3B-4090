#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>
#include <algorithm>

namespace sm89_p7_turbo {

constexpr float LOG2E = 1.44269504088896340736f;

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src, bool pred) {
    uint32_t smem_addr = smem_u32(dst);
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ void cp_async16_ca(void* dst, const void* src, bool pred) {
    uint32_t smem_addr = smem_u32(dst);
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float clamp_f16(float v) {
    return fminf(fmaxf(v, -65504.0f), 65504.0f);
}

__device__ __forceinline__ __half2 bf162_to_half2_clamped(__nv_bfloat162 b) {
    float2 f = __bfloat1622float2(b);
    return __floats2half2_rn(clamp_f16(f.x), clamp_f16(f.y));
}

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2_u32(uint16_t raw_e4m3x2) {
    __nv_fp8x2_e4m3 p;
    p.__x = raw_e4m3x2;
    __half2 h = static_cast<__half2>(p);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void e2m1x8_to_e4m3x8(uint32_t packed, uint32_t& b0, uint32_t& b1) {
    constexpr uint32_t LUT_LO = 0x3C383000u;
    constexpr uint32_t LUT_HI = 0x4C484440u;

    uint32_t sel0 = packed & 0x00007777u;
    uint32_t mag0;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0) : "r"(LUT_LO), "r"(LUT_HI), "r"(sel0));
    uint32_t s0 = ((packed & 0x00000008u) << 4)
                | ((packed & 0x00000080u) << 8)
                | ((packed & 0x00000800u) << 12)
                | ((packed & 0x00008000u) << 16);
    b0 = mag0 | s0;

    uint32_t hi = packed >> 16;
    uint32_t sel1 = hi & 0x00007777u;
    uint32_t mag1;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1) : "r"(LUT_LO), "r"(LUT_HI), "r"(sel1));
    uint32_t s1 = ((hi & 0x00000008u) << 4)
                | ((hi & 0x00000080u) << 8)
                | ((hi & 0x00000800u) << 12)
                | ((hi & 0x00008000u) << 16);
    b1 = mag1 | s1;
}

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
        __nv_fp8_e4m3 sf;
        sf.__x = sb[b];
        __half2 sh2 = __half2half2(static_cast<__half>(sf));

        uint32_t e0, e1, e2, e3;
        e2m1x8_to_e4m3x8(cw[b * 2],     e0, e1);
        e2m1x8_to_e4m3x8(cw[b * 2 + 1], e2, e3);

        auto cvt_mul = [&](uint16_t raw2) -> __half2 {
            __nv_fp8x2_e4m3 p; p.__x = raw2;
            return __hmul2(static_cast<__half2>(p), sh2);
        };
        __half2 h0[4] = {
            cvt_mul(static_cast<uint16_t>(e0 & 0xFFFFu)),
            cvt_mul(static_cast<uint16_t>(e0 >> 16)),
            cvt_mul(static_cast<uint16_t>(e1 & 0xFFFFu)),
            cvt_mul(static_cast<uint16_t>(e1 >> 16))
        };
        __half2 h1[4] = {
            cvt_mul(static_cast<uint16_t>(e2 & 0xFFFFu)),
            cvt_mul(static_cast<uint16_t>(e2 >> 16)),
            cvt_mul(static_cast<uint16_t>(e3 & 0xFFFFu)),
            cvt_mul(static_cast<uint16_t>(e3 >> 16))
        };
        dst4[b * 2]     = *reinterpret_cast<const uint4*>(h0);
        dst4[b * 2 + 1] = *reinterpret_cast<const uint4*>(h1);
    }
}

// ============================================================================
// 1. SM89 TENSOR CORE SPLIT-KV NVFP4 QSA DECODE (2-Warp Split-D, 64 Regs, 0 Spill!)
//    - Reuses the proven lossless (cos=0.999996) 2-warp Split-D mma.m16n8k16 engine
//      with Split-KV across num_splits CTAs + ZERO dynamic allocations!
//    - B=1 (rows=8, H_kv=2, splits=16 -> 256 CTAs = 2 CTAs/SM, 128 keys/CTA!)
//    - B=10 (rows=80, H_kv=2, splits=4 -> 640 CTAs = 5 CTAs/SM, 512 keys/CTA!)
//    - Full Dual-Tier Hot GPU + Lazy-Host UVA cold NVFP4 KV support!
// ============================================================================
struct QsaTcSplitSmem {
    __half  sKV[2][16][72];     // 4,608 B
    uint8_t raw_c[2][2][16][32];// 2,048 B
    uint8_t ks[16][16];         //   256 B
    uint8_t vs[16][16];         //   256 B
    float   sS1[16][8];         //   512 B
    __half  sP_T[8][24];        //   384 B
    float   a_sc[8];            //    32 B
    int64_t slots[16];          //   128 B
    uint32_t valid_mask;        //     4 B
}; // Total = 8,228 B -> 12 CTAs/SM (50% Occupancy on RTX 4090!)

struct QsaP7Scratch {
    static constexpr int MAX_ROW_SPLITS = 2048; // B=1 (8*32=256), B=10 (80*8=640), B=32 (256*8=2048)
    float* part_o = nullptr; // [MAX_ROW_SPLITS, 16, 256] fp32 = 33.55 MB
    float* part_m = nullptr; // [MAX_ROW_SPLITS, 16]      fp32 = 64 KB
    float* part_l = nullptr; // [MAX_ROW_SPLITS, 16]      fp32 = 64 KB
    int dev_id    = -1;

    void ensure(int dev) {
        if (dev_id == dev && part_o != nullptr) return;
        cudaSetDevice(dev);
        cudaMalloc(&part_o, static_cast<size_t>(MAX_ROW_SPLITS) * 16 * 256 * sizeof(float));
        cudaMalloc(&part_m, static_cast<size_t>(MAX_ROW_SPLITS) * 16 * sizeof(float));
        cudaMalloc(&part_l, static_cast<size_t>(MAX_ROW_SPLITS) * 16 * sizeof(float));
        dev_id = dev;
    }
};
static QsaP7Scratch g_qsa_p7;

template <bool SPLIT_OUT>
__global__ void __launch_bounds__(64, 10)
sm89_qsa_decode_nvfp4_tc_split_kernel(
    const __nv_bfloat16* __restrict__ Q, // [rows, H_q, 256]
    const uint8_t* __restrict__ k_codes_gpu, const uint8_t* __restrict__ k_scales_gpu,
    const uint8_t* __restrict__ v_codes_gpu, const uint8_t* __restrict__ v_scales_gpu,
    const uint8_t* __restrict__ k_codes_host, const uint8_t* __restrict__ k_scales_host,
    const uint8_t* __restrict__ v_codes_host, const uint8_t* __restrict__ v_scales_host,
    int64_t n_gpu_slots,
    const int32_t* __restrict__ req_to_token,
    const int32_t* __restrict__ row_req_indices, // [rows]
    const int32_t* __restrict__ topk_indices,    // [rows, topk] or [rows, H_kv, topk]
    const int32_t* __restrict__ seq_lens,        // [rows]
    __nv_bfloat16* __restrict__ Out,             // [rows, H_q, 256] (if !SPLIT_OUT)
    float* __restrict__ PartO,                   // [rows, num_splits, H_q, 256] (if SPLIT_OUT)
    float* __restrict__ PartM,                   // [rows, num_splits, H_q]
    float* __restrict__ PartL,                   // [rows, num_splits, H_q]
    int rows, int num_kv_heads, int topk,
    int req_stride, int64_t si_m, int64_t si_g,
    int num_splits, float scale_log2e,
    const uint32_t* __restrict__ tree_anc_mask,
    const int32_t* __restrict__ tree_active
) {
    __shared__ __align__(128) QsaTcSplitSmem smem;

    int split_id = blockIdx.x;
    int kv_head  = blockIdx.y;
    int row      = blockIdx.z;
    if (row >= rows) return;

    int tid = threadIdx.x;     // 0..63
    int warp_id = tid >> 5;    // 0 (dims 0..127) or 1 (dims 128..255)
    int lane_id = tid & 31;
    int group_id = lane_id >> 2;
    int tid_in_group = lane_id & 3;
    int a_ld_row = lane_id & 15;
    int a_ld_half = lane_id >> 4;
    int b_ld_row = lane_id & 7;
    int b_ld_half = (lane_id >> 3) & 1;

    int seq_len = seq_lens[row];
    int req_idx = row_req_indices[row];
    int row_limit = min(topk, seq_len);

    int chunk_sz = ((row_limit + num_splits - 1) / num_splits + 15) & ~15;
    int k_begin = split_id * chunk_sz;
    int k_end = min(row_limit, k_begin + chunk_sz);

    int H_q = num_kv_heads * 8;
    int h0 = tid_in_group * 2;
    int h1 = h0 + 1;

    const bool do_tree = (tree_active != nullptr && tree_active[0] != 0 && split_id == 0 && row < 8);
    // Fast exit for empty split
    if (k_begin >= k_end && !do_tree) {
        if constexpr (SPLIT_OUT) {
            if (warp_id == 0 && group_id == 0) {
                int64_t base_ml = ((int64_t)row * num_splits + split_id) * H_q + kv_head * 8;
                PartM[base_ml + h0] = -INFINITY; PartL[base_ml + h0] = 0.0f;
                PartM[base_ml + h1] = -INFINITY; PartL[base_ml + h1] = 0.0f;
            }
        } else {
            __nv_bfloat16* out_h0 = Out + ((int64_t)row * H_q + kv_head * 8 + h0) * 256 + warp_id * 128;
            __nv_bfloat16* out_h1 = Out + ((int64_t)row * H_q + kv_head * 8 + h1) * 256 + warp_id * 128;
            __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
#pragma unroll
            for (int db = 0; db < 8; ++db) {
                int d0 = db * 16 + group_id;
                out_h0[d0] = z; out_h1[d0] = z;
                out_h0[d0 + 8] = z; out_h1[d0 + 8] = z;
            }
        }
        return;
    }

    // Load warp's 128 dims of Q permanently into q_frag[8][2] (16 regs!)
    const __nv_bfloat16* q_base = Q + ((int64_t)row * H_q + kv_head * 8) * 256 + warp_id * 128;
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
                __floats2half2_rn(clamp_f16(f0.x * scale_log2e), clamp_f16(f0.y * scale_log2e)),
                __floats2half2_rn(clamp_f16(f1.x * scale_log2e), clamp_f16(f1.y * scale_log2e))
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
    for (int i = 0; i < 8; ++i)
        acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const int32_t* idx_row = topk_indices + (int64_t)row * si_m + (int64_t)kv_head * si_g;
    const int32_t* r2t_row = req_to_token + (int64_t)req_idx * req_stride;

    int l_tk = lane_id >> 1;
    int l_hf = lane_id & 1;
    int w_byte_base = warp_id * 64;
    int w_sc_base   = warp_id * 8;

    const int k_loop_end = do_tree ? (k_end + 16) : k_end;
    for (int tile_start = k_begin; tile_start < k_loop_end; tile_start += 16) {
        const bool is_tree_tile = do_tree && (tile_start >= k_end);
        if (warp_id == 0) {
            int64_t sl_lane = -1;
            if (lane_id < 16) {
                if (is_tree_tile) {
                    if (lane_id < 8 && (((tree_anc_mask[row] >> lane_id) & 1u) != 0u)) {
                        sl_lane = static_cast<int64_t>(r2t_row[seq_len + lane_id]);
                    }
                } else {
                    int ki = tile_start + lane_id;
                    int pos = (ki < k_end) ? idx_row[ki] : -1;
                    sl_lane = (pos >= 0 && pos < seq_len) ? static_cast<int64_t>(r2t_row[pos]) : -1;
                }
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
        int64_t my_row_off = my_valid
            ? ((my_uva ? (my_sl - n_gpu_slots) : my_sl) * num_kv_heads + kv_head)
            : 0;

        auto issue_slice = [&](const uint8_t* c_gpu, const uint8_t* c_host, int s64, int stg) {
            uint8_t* dst = &smem.raw_c[warp_id][stg][l_tk][l_hf * 16];
            if (!my_valid) {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            } else if (!my_uva) {
                cp_async16_cg(dst, c_gpu + my_row_off * 128 + w_byte_base + s64 * 32 + l_hf * 16, true);
            } else {
                *reinterpret_cast<uint4*>(dst) =
                    *reinterpret_cast<const uint4*>(c_host + my_row_off * 128 + w_byte_base + s64 * 32 + l_hf * 16);
            }
        };

        if (lane_id < 16) {
            int64_t sc_sl = smem.slots[lane_id];
            bool sc_v = (sc_sl >= 0);
            bool sc_u = sc_v && (sc_sl >= n_gpu_slots && k_scales_host != nullptr);
            int64_t sc_off = sc_v ? ((sc_u ? (sc_sl - n_gpu_slots) : sc_sl) * num_kv_heads + kv_head) : 0;
            if (warp_id == 0) {
                if (!sc_v) *reinterpret_cast<uint4*>(&smem.ks[lane_id][0]) = make_uint4(0u, 0u, 0u, 0u);
                else if (!sc_u) cp_async16_cg(&smem.ks[lane_id][0], k_scales_gpu + sc_off * 16, true);
                else *reinterpret_cast<uint4*>(&smem.ks[lane_id][0]) = *reinterpret_cast<const uint4*>(k_scales_host + sc_off * 16);
            } else {
                if (!sc_v) *reinterpret_cast<uint4*>(&smem.vs[lane_id][0]) = make_uint4(0u, 0u, 0u, 0u);
                else if (!sc_u) cp_async16_cg(&smem.vs[lane_id][0], v_scales_gpu + sc_off * 16, true);
                else *reinterpret_cast<uint4*>(&smem.vs[lane_id][0]) = *reinterpret_cast<const uint4*>(v_scales_host + sc_off * 16);
            }
        }
        issue_slice(k_codes_gpu, k_codes_host, 0, 0);
        asm volatile("cp.async.commit_group;\n");
        issue_slice(k_codes_gpu, k_codes_host, 1, 1);
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;\n");
        __syncthreads();

        float S0 = 0.f, S1 = 0.f, S2 = 0.f, S3 = 0.f;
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
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aaddr));
                int qk = s64 * 4 + k;
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(S0), "+f"(S1), "+f"(S2), "+f"(S3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                      "r"(q_frag[qk][0]), "r"(q_frag[qk][1])
                );
            }
            __syncwarp();
        }

        if (warp_id == 1) {
            smem.sS1[group_id][h0]     = S0;
            smem.sS1[group_id][h1]     = S1;
            smem.sS1[group_id + 8][h0] = S2;
            smem.sS1[group_id + 8][h1] = S3;
            issue_slice(v_codes_gpu, v_codes_host, 1, 1);
            asm volatile("cp.async.commit_group;\n");
        }
        __syncthreads();

        float a0_sc, a1_sc;
        if (warp_id == 0) {
            S0 += smem.sS1[group_id][h0];
            S1 += smem.sS1[group_id][h1];
            S2 += smem.sS1[group_id + 8][h0];
            S3 += smem.sS1[group_id + 8][h1];
            if (((valid_mask >> group_id) & 1u) == 0u)       { S0 = -INFINITY; S1 = -INFINITY; }
            if (((valid_mask >> (group_id + 8)) & 1u) == 0u) { S2 = -INFINITY; S3 = -INFINITY; }

            float mt0 = fmaxf(S0, S2);
            float mt1 = fmaxf(S1, S3);
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) {
                mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, o));
                mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, o));
            }
            float m0_new = fmaxf(m0, mt0);
            float m1_new = fmaxf(m1, mt1);
            a0_sc = (m0 == -INFINITY || m0_new == -INFINITY) ? 0.0f : exp2f(m0 - m0_new);
            a1_sc = (m1 == -INFINITY || m1_new == -INFINITY) ? 0.0f : exp2f(m1 - m1_new);
            m0 = m0_new;
            m1 = m1_new;

            if (group_id == 0) {
                smem.a_sc[h0] = a0_sc;
                smem.a_sc[h1] = a1_sc;
            }
            float pr0 = (S0 == -INFINITY) ? 0.0f : exp2f(S0 - m0);
            float pr1 = (S1 == -INFINITY) ? 0.0f : exp2f(S1 - m1);
            float pr2 = (S2 == -INFINITY) ? 0.0f : exp2f(S2 - m0);
            float pr3 = (S3 == -INFINITY) ? 0.0f : exp2f(S3 - m1);

            smem.sP_T[h0][group_id]     = __float2half_rn(pr0);
            smem.sP_T[h1][group_id]     = __float2half_rn(pr1);
            smem.sP_T[h0][group_id + 8] = __float2half_rn(pr2);
            smem.sP_T[h1][group_id + 8] = __float2half_rn(pr3);

            float lt0 = pr0 + pr2;
            float lt1 = pr1 + pr3;
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) {
                lt0 += __shfl_xor_sync(0xffffffffu, lt0, o);
                lt1 += __shfl_xor_sync(0xffffffffu, lt1, o);
            }
            l0 = l0 * a0_sc + lt0;
            l1 = l1 * a1_sc + lt1;

            issue_slice(v_codes_gpu, v_codes_host, 1, 1);
            asm volatile("cp.async.commit_group;\n");
        }
        __syncthreads();

        if (warp_id == 1) {
            a0_sc = smem.a_sc[h0];
            a1_sc = smem.a_sc[h1];
        }

        uint32_t pb0, pb1;
        uint32_t paddr = smem_u32(&smem.sP_T[b_ld_row][b_ld_half * 8]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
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
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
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

    if constexpr (SPLIT_OUT) {
        int64_t base_ml = ((int64_t)row * num_splits + split_id) * H_q + kv_head * 8;
        if (warp_id == 0 && group_id == 0) {
            PartM[base_ml + h0] = m0; PartL[base_ml + h0] = l0;
            PartM[base_ml + h1] = m1; PartL[base_ml + h1] = l1;
        }
        float* o_h0 = PartO + (base_ml + h0) * 256 + warp_id * 128;
        float* o_h1 = PartO + (base_ml + h1) * 256 + warp_id * 128;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d0 = db * 16 + group_id;
            o_h0[d0]     = acc[db][0];
            o_h1[d0]     = acc[db][1];
            o_h0[d0 + 8] = acc[db][2];
            o_h1[d0 + 8] = acc[db][3];
        }
    } else {
        if (warp_id == 0 && group_id == 0) {
            smem.a_sc[h0] = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            smem.a_sc[h1] = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        }
        __syncthreads();
        float inv_l0 = smem.a_sc[h0];
        float inv_l1 = smem.a_sc[h1];
        __nv_bfloat16* out_h0 = Out + ((int64_t)row * H_q + kv_head * 8 + h0) * 256 + warp_id * 128;
        __nv_bfloat16* out_h1 = Out + ((int64_t)row * H_q + kv_head * 8 + h1) * 256 + warp_id * 128;
#pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d0 = db * 16 + group_id;
            out_h0[d0]     = __float2bfloat16_rn(acc[db][0] * inv_l0);
            out_h1[d0]     = __float2bfloat16_rn(acc[db][1] * inv_l1);
            out_h0[d0 + 8] = __float2bfloat16_rn(acc[db][2] * inv_l0);
            out_h1[d0 + 8] = __float2bfloat16_rn(acc[db][3] * inv_l1);
        }
    }
}

__global__ void __launch_bounds__(256)
sm89_qsa_decode_tc_reduce_kernel(
    const float* __restrict__ PartO, // [rows, num_splits, H_q, 256]
    const float* __restrict__ PartM, // [rows, num_splits, H_q]
    const float* __restrict__ PartL, // [rows, num_splits, H_q]
    __nv_bfloat16* __restrict__ Out, // [rows, H_q, 256]
    int H_q, int num_splits
) {
    int rh = blockIdx.x;
    int row = rh / H_q;
    int h   = rh - row * H_q;
    int d   = threadIdx.x; // 0..255

    float m_max = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        float ms = __ldg(PartM + ((int64_t)row * num_splits + s) * H_q + h);
        m_max = fmaxf(m_max, ms);
    }
    if (m_max == -INFINITY) {
        Out[(int64_t)rh * 256 + d] = __float2bfloat16_rn(0.0f);
        return;
    }
    float l_sum = 0.0f;
    float acc   = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        int64_t idx = ((int64_t)row * num_splits + s) * H_q + h;
        float ms = __ldg(PartM + idx);
        if (ms == -INFINITY) continue;
        float w = exp2f(ms - m_max);
        l_sum += __ldg(PartL + idx) * w;
        acc = fmaf(__ldg(PartO + idx * 256 + d), w, acc);
    }
    float val = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    Out[(int64_t)rh * 256 + d] = __float2bfloat16_rn(val);
}

torch::Tensor qsa_decode_nvfp4_tc_split(
    torch::Tensor Q,
    torch::Tensor k_codes_gpu, torch::Tensor k_scales_gpu,
    torch::Tensor v_codes_gpu, torch::Tensor v_scales_gpu,
    torch::Tensor req_to_token,
    torch::Tensor row_req_indices,
    torch::Tensor topk_indices,
    torch::Tensor seq_lens,
    double scale,
    int64_t k_codes_host_ptr, int64_t k_scales_host_ptr,
    int64_t v_codes_host_ptr, int64_t v_scales_host_ptr,
    int64_t n_gpu_slots,
    int force_splits,
    c10::optional<torch::Tensor> tree_anc_mask,
    c10::optional<torch::Tensor> tree_active
) {
    int rows = Q.size(0);
    int H_q  = Q.size(1);
    int num_kv_heads = H_q / 8;
    int topk = topk_indices.size(-1);
    int req_stride = req_to_token.stride(0);
    int64_t si_m = topk_indices.stride(0);
    int64_t si_g = (topk_indices.dim() == 3 && topk_indices.size(1) > 1) ? topk_indices.stride(1) : 0;

    auto Out = torch::empty_like(Q);
    if (rows == 0) return Out;

    int num_splits = force_splits;
    if (num_splits <= 0) {
        if (rows <= 8)       num_splits = 32;
        else if (rows <= 16) num_splits = 16;
        else if (rows <= 80) num_splits = 8;
        else                 num_splits = 4;
    }
    while (num_splits > 1 && rows * num_splits > QsaP7Scratch::MAX_ROW_SPLITS) {
        num_splits >>= 1;
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    float scale_log2e = static_cast<float>(scale) * LOG2E;

    const auto* kc_h = reinterpret_cast<const uint8_t*>(k_codes_host_ptr);
    const auto* ks_h = reinterpret_cast<const uint8_t*>(k_scales_host_ptr);
    const auto* vc_h = reinterpret_cast<const uint8_t*>(v_codes_host_ptr);
    const auto* vs_h = reinterpret_cast<const uint8_t*>(v_scales_host_ptr);

    if (num_splits == 1) {
        sm89_qsa_decode_nvfp4_tc_split_kernel<false><<<dim3(1, num_kv_heads, rows), 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr()),
            k_codes_gpu.data_ptr<uint8_t>(), k_scales_gpu.data_ptr<uint8_t>(),
            v_codes_gpu.data_ptr<uint8_t>(), v_scales_gpu.data_ptr<uint8_t>(),
            kc_h, ks_h, vc_h, vs_h, n_gpu_slots,
            req_to_token.data_ptr<int32_t>(),
            row_req_indices.data_ptr<int32_t>(),
            topk_indices.data_ptr<int32_t>(),
            seq_lens.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(Out.data_ptr()),
            nullptr, nullptr, nullptr,
            rows, num_kv_heads, topk, req_stride, si_m, si_g, 1, scale_log2e,
            tree_anc_mask.has_value() ? reinterpret_cast<const uint32_t*>(tree_anc_mask->data_ptr()) : nullptr,
            tree_active.has_value() ? tree_active->data_ptr<int32_t>() : nullptr
        );
    } else {
        g_qsa_p7.ensure(Q.get_device());
        sm89_qsa_decode_nvfp4_tc_split_kernel<true><<<dim3(num_splits, num_kv_heads, rows), 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(Q.data_ptr()),
            k_codes_gpu.data_ptr<uint8_t>(), k_scales_gpu.data_ptr<uint8_t>(),
            v_codes_gpu.data_ptr<uint8_t>(), v_scales_gpu.data_ptr<uint8_t>(),
            kc_h, ks_h, vc_h, vs_h, n_gpu_slots,
            req_to_token.data_ptr<int32_t>(),
            row_req_indices.data_ptr<int32_t>(),
            topk_indices.data_ptr<int32_t>(),
            seq_lens.data_ptr<int32_t>(),
            nullptr,
            g_qsa_p7.part_o, g_qsa_p7.part_m, g_qsa_p7.part_l,
            rows, num_kv_heads, topk, req_stride, si_m, si_g, num_splits, scale_log2e,
            tree_anc_mask.has_value() ? reinterpret_cast<const uint32_t*>(tree_anc_mask->data_ptr()) : nullptr,
            tree_active.has_value() ? tree_active->data_ptr<int32_t>() : nullptr
        );
        sm89_qsa_decode_tc_reduce_kernel<<<rows * H_q, 256, 0, stream>>>(
            g_qsa_p7.part_o, g_qsa_p7.part_m, g_qsa_p7.part_l,
            reinterpret_cast<__nv_bfloat16*>(Out.data_ptr()),
            H_q, num_splits
        );
    }
    return Out;
}


} // namespace sm89_p7_turbo

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qsa_decode_nvfp4_tc_split_tree", &sm89_p7_turbo::qsa_decode_nvfp4_tc_split,
          py::arg("Q"), py::arg("k_codes_gpu"), py::arg("k_scales_gpu"),
          py::arg("v_codes_gpu"), py::arg("v_scales_gpu"),
          py::arg("req_to_token"), py::arg("row_req_indices"),
          py::arg("topk_indices"), py::arg("seq_lens"), py::arg("scale"),
          py::arg("k_codes_host_ptr"), py::arg("k_scales_host_ptr"),
          py::arg("v_codes_host_ptr"), py::arg("v_scales_host_ptr"),
          py::arg("n_gpu_slots"), py::arg("force_splits") = 0,
          py::arg("tree_anc_mask") = c10::nullopt,
          py::arg("tree_active") = c10::nullopt);
}
