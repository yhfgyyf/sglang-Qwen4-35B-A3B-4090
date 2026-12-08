// SM89 P6 Decode Turbo Kernels (driven directly by nsys --cuda-graph-trace=node!):
//   1. bf16_gemv_small_mn:
//        Replaces cuBLAS grid=(4,1,1) on 30x in_proj_ba [64,2048] (0.903ms -> ~0.06ms!),
//        40x MoE router gate [256,2048], 40x shared_expert_gate [1,2048], 10x QSA indexer!
//        100% BF16 exact precision, 0 split-K reduce, 0 alloc, CUDA Graph bit-exact!
//   2. dflash_draft_splitkv_bf16:
//        Replaces Triton _fwd_kernel grid=(1,16,1) on 5x DFlash2 Draft Attention
//        (0.675ms -> ~0.075ms!). BF16 Tensor Core mma.m16n8k16 GQA-8 Split-KV!
//        100% BF16 exact precision, 0-alloc static workspace, CUDA Graph bit-exact!
//   3. moe_decode_p6:
//        Combines 0-alloc static workspace + P1's blazing 65.7us low-reg w13 (reading pre-converted
//        X_f16 via uint4!) + P5's blazing 40.0us 4-row w2_v5 + sum_reduce!
//   4. hc_mix_fp8_tc_small_m_v2:
//        split_k=8 (128 CTAs) + 4-warp Up+Fuse (128 CTAs, 6 CTAs/SM, 2x less PartOut reduce!).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>
#include <algorithm>

namespace sm89_p6_dec {

static constexpr float LOG2E = 1.44269504088896340736f;

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float fast_silu(float x)    { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float fast_sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ void cp_async16_ca(void* dst, const void* src, bool pred) {
    uint32_t smem_addr = smem_u32(dst);
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src, bool pred) {
    uint32_t smem_addr = smem_u32(dst);
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2_u32(uint16_t raw2) {
    __nv_fp8x2_e4m3 p; p.__x = raw2;
    __half2 h = static_cast<__half2>(p);
    return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ __half2 bf16x2_to_f16x2(__nv_bfloat162 b) {
    return __float22half2_rn(__bfloat1622float2(b));
}
__device__ __forceinline__ int swizzle128_u8(int row, int ch16) { return (ch16 ^ (row & 7)) * 16; }
__device__ __forceinline__ int swizzle128_h(int row, int ch8)   { return (ch8 ^ (row & 7)) * 8; }
__device__ __forceinline__ int swizzle128_bf16(int row, int ch8){ return (ch8 ^ (row & 7)) * 8; }

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// ============================================================================
// 1. SM89 BF16 SMALL-MN GEMV (M <= 16, N <= 512, K % 64 == 0)
//    Zero split-K reduce, zero alloc, 100% BF16 precision!
// ============================================================================
template <int MAX_M, int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS)
sm89_bf16_gemv_small_mn_kernel(
    const __nv_bfloat16* __restrict__ X,    // [M, K]
    const __nv_bfloat16* __restrict__ W,    // [N, K]
    const __nv_bfloat16* __restrict__ Bias, // [N] or nullptr
    __nv_bfloat16* __restrict__ Out,        // [M, N]
    int M, int N, int K
) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    const int n = blockIdx.x;
    if (n >= N) return;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int k8 = K >> 3; // number of int4 (8 bf16) chunks
    const int4* w_row = reinterpret_cast<const int4*>(W + static_cast<int64_t>(n) * K);

    for (int idx = tid; idx < k8; idx += BLOCK_THREADS) {
        int4 wv = __ldg(w_row + idx);
        const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
        float2 wf[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) wf[i] = __bfloat1622float2(w2[i]);

#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                int4 xv = __ldg(reinterpret_cast<const int4*>(X + static_cast<int64_t>(m) * K) + idx);
                const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
                float s = acc[m];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 xf = __bfloat1622float2(x2[i]);
                    s = fmaf(wf[i].x, xf.x, s);
                    s = fmaf(wf[i].y, xf.y, s);
                }
                acc[m] = s;
            }
        }
    }

    __shared__ float s_red[NUM_WARPS][MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = warp_sum_f32(acc[m]);
            if (lane == 0) s_red[warp_id][m] = v;
        }
    }
    __syncthreads();

    if (tid < M) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) sum += s_red[w][tid];
        if (Bias != nullptr) sum += __bfloat162float(__ldg(Bias + n));
        Out[static_cast<int64_t>(tid) * N + n] = __float2bfloat16_rn(sum);
    }
}

torch::Tensor bf16_gemv_small_mn(
    torch::Tensor x, torch::Tensor w, c10::optional<torch::Tensor> bias
) {
    int M = x.size(0);
    int K = x.size(1);
    int N = w.size(0);
    auto out = torch::empty({M, N}, x.options());
    if (M == 0 || N == 0) return out;
    const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
    const __nv_bfloat16* w_ptr = reinterpret_cast<const __nv_bfloat16*>(w.data_ptr());
    const __nv_bfloat16* b_ptr = bias.has_value() ? reinterpret_cast<const __nv_bfloat16*>(bias.value().data_ptr()) : nullptr;
    __nv_bfloat16* o_ptr = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    auto stream = at::cuda::getCurrentCUDAStream();

    if (M <= 8) {
        if (N <= 64) {
            sm89_bf16_gemv_small_mn_kernel<8, 256><<<N, 256, 0, stream>>>(x_ptr, w_ptr, b_ptr, o_ptr, M, N, K);
        } else {
            sm89_bf16_gemv_small_mn_kernel<8, 128><<<N, 128, 0, stream>>>(x_ptr, w_ptr, b_ptr, o_ptr, M, N, K);
        }
    } else {
        if (N <= 64) {
            sm89_bf16_gemv_small_mn_kernel<16, 256><<<N, 256, 0, stream>>>(x_ptr, w_ptr, b_ptr, o_ptr, M, N, K);
        } else {
            sm89_bf16_gemv_small_mn_kernel<16, 128><<<N, 128, 0, stream>>>(x_ptr, w_ptr, b_ptr, o_ptr, M, N, K);
        }
    }
    return out;
}

// ============================================================================
// 2. SM89 DFLASH2 DRAFT SPLIT-KV BF16 TENSOR CORE ATTENTION (GQA-8, D=128, Q_LEN=8)
//    grid = (H_kv=2, num_splits, batch_size), block = 128 (4 warps)
//    Each CTA computes ALL 64 query rows (8 tokens x 8 Q-heads) sharing 1 KV head!
//    Reads KV ONCE for all 8 Q-heads AND splits KV across up to 32 CTAs!
// ============================================================================
struct DFlashSplitKVScratch {
    static constexpr int MAX_TOTAL_SPLITS = 256; // Supports up to B=64@4sp / B=128@2sp / B=256@1sp
    float* part_o   = nullptr; // [MAX_TOTAL_SPLITS, 2, 64, 128] fp32 = 16.78 MB
    float* part_lse = nullptr; // [MAX_TOTAL_SPLITS, 2, 64]      fp32 = 32 KB
    int dev_id      = -1;

    void ensure(int dev) {
        if (dev_id == dev && part_o != nullptr) return;
        cudaSetDevice(dev);
        cudaMalloc(&part_o,   static_cast<size_t>(MAX_TOTAL_SPLITS) * 2 * 64 * 128 * sizeof(float));
        cudaMalloc(&part_lse, static_cast<size_t>(MAX_TOTAL_SPLITS) * 2 * 64 * sizeof(float));
        dev_id = dev;
    }
};
static DFlashSplitKVScratch g_df_scratch;

__device__ __forceinline__ int read_indptr_any(const void* ptr, int idx, bool is_i64) {
    return is_i64 ? static_cast<int>(reinterpret_cast<const int64_t*>(ptr)[idx])
                  : static_cast<int>(reinterpret_cast<const int32_t*>(ptr)[idx]);
}

template <typename IndexT>
__global__ void __launch_bounds__(128, 3)
sm89_dflash_splitkv_stage1_kernel(
    const __nv_bfloat16* __restrict__ Q_ext,     // [total_q, 16, 128]
    const __nv_bfloat16* __restrict__ K_ext,     // [total_q, 2, 128]
    const __nv_bfloat16* __restrict__ V_ext,     // [total_q, 2, 128]
    const __nv_bfloat16* __restrict__ K_buf,     // [pool, 2, 128] (stride_kbs, stride_kh, 1)
    const __nv_bfloat16* __restrict__ V_buf,     // [pool, 2, 128]
    const void* __restrict__ qo_indptr,          // [B + 1] int32 or int64
    const void* __restrict__ kv_indptr,          // [B + 1] int32 or int64
    const IndexT* __restrict__ kv_indices,       // [...] int32 or int64!
    float* __restrict__ PartO,                   // [B * num_splits, 2, 64, 128]
    float* __restrict__ PartLSE,                 // [B * num_splits, 2, 64]
    int64_t stride_qbs, int64_t stride_qh,
    int64_t stride_kebs, int64_t stride_keh,
    int64_t stride_kbs, int64_t stride_kh,
    int64_t stride_vbs, int64_t stride_vh,
    int num_splits, float scale_log2e, int sliding_window_size, bool is_causal,
    bool qo_i64, bool kvp_i64
) {
    constexpr int D = 128;
    constexpr int BN = 32;
    const int kv_h     = blockIdx.x; // 0..1
    const int split_id = blockIdx.y; // 0..num_splits-1
    const int b        = blockIdx.z; // 0..B-1
    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 5;
    const int lane     = tid & 31;
    const int gid      = lane >> 2;  // 0..7
    const int tid_g    = lane & 3;   // 0..3

    const int q_start    = read_indptr_any(qo_indptr, b, qo_i64);
    const int q_len      = read_indptr_any(qo_indptr, b + 1, qo_i64) - q_start; // <= 8
    const int kv_start   = read_indptr_any(kv_indptr, b, kvp_i64);
    const int prefix_len = read_indptr_any(kv_indptr, b + 1, kvp_i64) - kv_start;
    const int total_kv   = prefix_len + q_len;

    // Effective start when sliding_window_size > 0 (earliest token any query in block can attend)
    int eff_start = 0;
    if (sliding_window_size > 0 && prefix_len > sliding_window_size) {
        eff_start = prefix_len - sliding_window_size;
    }
    const int eff_len = total_kv - eff_start;
    const int chunk = (eff_len + num_splits - 1) / num_splits;
    // Align chunk to 32 for clean tiles
    const int chunk_al = (chunk + 31) & ~31;
    const int s_begin = eff_start + split_id * chunk_al;
    const int s_end   = min(total_kv, s_begin + chunk_al);

    const int out_slot = (b * num_splits + split_id) * 2 + kv_h;
    float* dst_lse = PartLSE + static_cast<int64_t>(out_slot) * 64;
    float* dst_o   = PartO   + static_cast<int64_t>(out_slot) * 64 * D;

    if (s_begin >= s_end || q_len <= 0) {
        if (tid < 64) dst_lse[tid] = -1e30f;
        return;
    }

    // Shared memory: 32 KB total (reuse s_buf for Q load -> then double-buffered K/V!)
    // Actually keep sQ separate? No! Load Q into sKV[0], pull into q_reg[8][4], __syncthreads(), then use sKV for K/V!
    __shared__ __align__(128) __nv_bfloat16 sK[2][BN][D]; // 16 KB
    __shared__ __align__(128) __nv_bfloat16 sV[2][BN][D]; // 16 KB -> Total 32 KB (3 CTAs/SM!)

    // 1. Load Q[64, 128] into sK[0..1] (2 x 32 x 128 = 64 x 128 BF16 = 16 KB!)
    //    row r in 0..63 -> tok = r >> 3, g = r & 7, qh = kv_h * 8 + g
    {
        __nv_bfloat16* sQ_flat = &sK[0][0][0]; // 64 x 128 contiguous
        // 64 * 16 = 1024 int4 vectors -> 8 int4 per thread!
        for (int idx = tid; idx < 64 * 16; idx += 128) {
            int r = idx >> 4;
            int c8 = idx & 15;
            int tok = r >> 3;
            int g   = r & 7;
            int qh  = kv_h * 8 + g;
            int swz_c = swizzle128_bf16(r, c8);
            if (tok < q_len) {
                const __nv_bfloat16* qp = Q_ext + (q_start + tok) * stride_qbs + qh * stride_qh + c8 * 8;
                *reinterpret_cast<int4*>(sQ_flat + r * D + swz_c) = __ldg(reinterpret_cast<const int4*>(qp));
            } else {
                *reinterpret_cast<int4*>(sQ_flat + r * D + swz_c) = make_int4(0, 0, 0, 0);
            }
        }
        __syncthreads();
    }

    // Load warp's 16x128 Q tile into registers q_reg[8][4] via ldmatrix.x4!
    uint32_t q_reg[8][4];
    {
        const __nv_bfloat16* sQ_flat = &sK[0][0][0];
        int ld_r = warp_id * 16 + (lane & 15);
        int ld_c = (lane >> 4) & 1; // 0 or 1 (8 bf16)
#pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
            int c8 = k16 * 2 + ld_c;
            uint32_t addr = smem_u32(sQ_flat + ld_r * D + swizzle128_bf16(ld_r, c8));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(q_reg[k16][0]), "=r"(q_reg[k16][1]),
                           "=r"(q_reg[k16][2]), "=r"(q_reg[k16][3])
                         : "r"(addr));
        }
    }
    __syncthreads();

    // Helper to async-load a tile of BN=32 K and V rows at [t_start .. t_start+31] into stage st
    auto load_kv_tile = [&](int st, int t_start) {
        // 32 rows * 16 int4 = 512 int4 -> 4 int4 per thread (rows = (tid>>4) + iter*8)
        int c8 = tid & 15;
        int r_base = tid >> 4; // 0..7
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            int r = r_base + it * 8;
            int kv_pos = t_start + r;
            int swz_c = swizzle128_bf16(r, c8);
            bool valid = (kv_pos < s_end);
            const __nv_bfloat16* kp = K_ext;
            const __nv_bfloat16* vp = V_ext;
            if (valid) {
                if (kv_pos < prefix_len) {
                    int64_t slot = static_cast<int64_t>(__ldg(kv_indices + kv_start + kv_pos));
                    kp = K_buf + slot * stride_kbs + kv_h * stride_kh + c8 * 8;
                    vp = V_buf + slot * stride_vbs + kv_h * stride_vh + c8 * 8;
                } else {
                    int ext_idx = q_start + (kv_pos - prefix_len);
                    kp = K_ext + ext_idx * stride_kebs + kv_h * stride_keh + c8 * 8;
                    vp = V_ext + ext_idx * stride_kebs + kv_h * stride_keh + c8 * 8;
                }
            }
            cp_async16_ca(&sK[st][r][swz_c], kp, valid);
            cp_async16_ca(&sV[st][r][swz_c], vp, valid);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    // Per-lane online softmax state for warp's 2 rows (r0 = warp_id*16 + gid, r1 = r0 + 8)
    const int wr0 = warp_id * 16 + gid;
    const int wr1 = wr0 + 8;
    const int tok0 = wr0 >> 3;
    const int tok1 = wr1 >> 3;
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f,   l1 = 0.0f;
    float o_acc[16][4];
#pragma unroll
    for (int d8 = 0; d8 < 16; ++d8) {
        o_acc[d8][0] = o_acc[d8][1] = o_acc[d8][2] = o_acc[d8][3] = 0.0f;
    }

    const int n_tiles = (s_end - s_begin + BN - 1) / BN;
    load_kv_tile(0, s_begin);

    const int b_ld_r = lane & 7;
    const int b_ld_c = (lane >> 3) & 1;

    for (int tile = 0; tile < n_tiles; ++tile) {
        int cur = tile & 1;
        int nxt = cur ^ 1;
        if (tile + 1 < n_tiles) {
            load_kv_tile(nxt, s_begin + (tile + 1) * BN);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        // 1. S[16, 32] = Q[16, 128] @ K[32, 128]^T
        float s_reg[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            s_reg[nt][0] = s_reg[nt][1] = s_reg[nt][2] = s_reg[nt][3] = 0.0f;
        }
#pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
            int c8 = k16 * 2 + b_ld_c;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int kr = nt * 8 + b_ld_r;
                uint32_t b0, b1;
                uint32_t kaddr = smem_u32(&sK[cur][kr][swizzle128_bf16(kr, c8)]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(kaddr));
                mma_m16n8k16_bf16_f32(
                    s_reg[nt][0], s_reg[nt][1], s_reg[nt][2], s_reg[nt][3],
                    q_reg[k16][0], q_reg[k16][1], q_reg[k16][2], q_reg[k16][3],
                    b0, b1
                );
            }
        }

        // 2. Mask + scale + online softmax
        const int t_start = s_begin + tile * BN;
        float row_m0 = -1e30f, row_m1 = -1e30f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = t_start + nt * 8 + tid_g * 2;
            int c1 = c0 + 1;
            bool ok0_0 = (c0 < s_end) && (!is_causal || c0 <= prefix_len + tok0) && (sliding_window_size <= 0 || (prefix_len + tok0) <= (c0 + sliding_window_size));
            bool ok0_1 = (c1 < s_end) && (!is_causal || c1 <= prefix_len + tok0) && (sliding_window_size <= 0 || (prefix_len + tok0) <= (c1 + sliding_window_size));
            bool ok1_0 = (c0 < s_end) && (!is_causal || c0 <= prefix_len + tok1) && (sliding_window_size <= 0 || (prefix_len + tok1) <= (c0 + sliding_window_size));
            bool ok1_1 = (c1 < s_end) && (!is_causal || c1 <= prefix_len + tok1) && (sliding_window_size <= 0 || (prefix_len + tok1) <= (c1 + sliding_window_size));
            s_reg[nt][0] = ok0_0 ? (s_reg[nt][0] * scale_log2e) : -1e30f;
            s_reg[nt][1] = ok0_1 ? (s_reg[nt][1] * scale_log2e) : -1e30f;
            s_reg[nt][2] = ok1_0 ? (s_reg[nt][2] * scale_log2e) : -1e30f;
            s_reg[nt][3] = ok1_1 ? (s_reg[nt][3] * scale_log2e) : -1e30f;
            row_m0 = fmaxf(row_m0, fmaxf(s_reg[nt][0], s_reg[nt][1]));
            row_m1 = fmaxf(row_m1, fmaxf(s_reg[nt][2], s_reg[nt][3]));
        }
        // Reduce max across 4 threads in row group (xor 1, xor 2)
        row_m0 = fmaxf(row_m0, __shfl_xor_sync(0xffffffffu, row_m0, 1));
        row_m0 = fmaxf(row_m0, __shfl_xor_sync(0xffffffffu, row_m0, 2));
        row_m1 = fmaxf(row_m1, __shfl_xor_sync(0xffffffffu, row_m1, 1));
        row_m1 = fmaxf(row_m1, __shfl_xor_sync(0xffffffffu, row_m1, 2));

        float m0_new = fmaxf(m0, row_m0);
        float m1_new = fmaxf(m1, row_m1);
        float alpha0 = (m0 > -1e29f) ? exp2f(m0 - m0_new) : 0.0f;
        float alpha1 = (m1 > -1e29f) ? exp2f(m1 - m1_new) : 0.0f;
        m0 = m0_new;
        m1 = m1_new;

#pragma unroll
        for (int d8 = 0; d8 < 16; ++d8) {
            o_acc[d8][0] *= alpha0; o_acc[d8][1] *= alpha0;
            o_acc[d8][2] *= alpha1; o_acc[d8][3] *= alpha1;
        }

        // Compute exp2(s - m) and pack directly into BF16 MMA-A fragments p_reg[2][4]!
        float sum0 = 0.0f, sum1 = 0.0f;
        uint32_t p_reg[2][4];
#pragma unroll
        for (int k16 = 0; k16 < 2; ++k16) {
            int nt0 = k16 * 2;
            int nt1 = k16 * 2 + 1;
            float p00 = (s_reg[nt0][0] > -1e29f) ? exp2f(s_reg[nt0][0] - m0) : 0.0f;
            float p01 = (s_reg[nt0][1] > -1e29f) ? exp2f(s_reg[nt0][1] - m0) : 0.0f;
            float p10 = (s_reg[nt0][2] > -1e29f) ? exp2f(s_reg[nt0][2] - m1) : 0.0f;
            float p11 = (s_reg[nt0][3] > -1e29f) ? exp2f(s_reg[nt0][3] - m1) : 0.0f;
            float q00 = (s_reg[nt1][0] > -1e29f) ? exp2f(s_reg[nt1][0] - m0) : 0.0f;
            float q01 = (s_reg[nt1][1] > -1e29f) ? exp2f(s_reg[nt1][1] - m0) : 0.0f;
            float q10 = (s_reg[nt1][2] > -1e29f) ? exp2f(s_reg[nt1][2] - m1) : 0.0f;
            float q11 = (s_reg[nt1][3] > -1e29f) ? exp2f(s_reg[nt1][3] - m1) : 0.0f;
            sum0 += (p00 + p01 + q00 + q01);
            sum1 += (p10 + p11 + q10 + q11);
            __nv_bfloat162 b_a0 = __floats2bfloat162_rn(p00, p01);
            __nv_bfloat162 b_a1 = __floats2bfloat162_rn(p10, p11);
            __nv_bfloat162 b_a2 = __floats2bfloat162_rn(q00, q01);
            __nv_bfloat162 b_a3 = __floats2bfloat162_rn(q10, q11);
            p_reg[k16][0] = *reinterpret_cast<const uint32_t*>(&b_a0);
            p_reg[k16][1] = *reinterpret_cast<const uint32_t*>(&b_a1);
            p_reg[k16][2] = *reinterpret_cast<const uint32_t*>(&b_a2);
            p_reg[k16][3] = *reinterpret_cast<const uint32_t*>(&b_a3);
        }
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
        l0 = l0 * alpha0 + sum0;
        l1 = l1 * alpha1 + sum1;

        // 3. O_acc[16, 128] += P[16, 32] @ V[32, 128]
        //    ldmatrix.x2.trans loads 16x8 BF16 (2 stacked 8x8 tiles along K=16, dim=8)!
#pragma unroll
        for (int k16 = 0; k16 < 2; ++k16) {
            int vr = k16 * 16 + (lane & 15);
#pragma unroll
            for (int d8 = 0; d8 < 16; ++d8) {
                uint32_t v0, v1;
                uint32_t vaddr = smem_u32(&sV[cur][vr][swizzle128_bf16(vr, d8)]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(v0), "=r"(v1) : "r"(vaddr));
                mma_m16n8k16_bf16_f32(
                    o_acc[d8][0], o_acc[d8][1], o_acc[d8][2], o_acc[d8][3],
                    p_reg[k16][0], p_reg[k16][1], p_reg[k16][2], p_reg[k16][3],
                    v0, v1
                );
            }
        }
        if (tile + 1 < n_tiles) __syncthreads();
    }

    // Write normalized PartO + PartLSE (base-2 log!)
    float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (tid_g == 0) {
        dst_lse[wr0] = (l0 > 0.0f && tok0 < q_len) ? (m0 + log2f(l0)) : -1e30f;
        dst_lse[wr1] = (l1 > 0.0f && tok1 < q_len) ? (m1 + log2f(l1)) : -1e30f;
    }
    if (tok0 < q_len) {
        float* o0 = dst_o + static_cast<int64_t>(wr0) * D;
#pragma unroll
        for (int d8 = 0; d8 < 16; ++d8) {
            int c = d8 * 8 + tid_g * 2;
            o0[c]     = o_acc[d8][0] * inv_l0;
            o0[c + 1] = o_acc[d8][1] * inv_l0;
        }
    }
    if (tok1 < q_len) {
        float* o1 = dst_o + static_cast<int64_t>(wr1) * D;
#pragma unroll
        for (int d8 = 0; d8 < 16; ++d8) {
            int c = d8 * 8 + tid_g * 2;
            o1[c]     = o_acc[d8][2] * inv_l1;
            o1[c + 1] = o_acc[d8][3] * inv_l1;
        }
    }
}

__global__ void __launch_bounds__(128)
sm89_dflash_splitkv_stage2_kernel(
    const float* __restrict__ PartO,     // [B * num_splits, 2, 64, 128]
    const float* __restrict__ PartLSE,   // [B * num_splits, 2, 64]
    const void* __restrict__ qo_indptr,
    __nv_bfloat16* __restrict__ Out,     // [total_q, 16, 128]
    int num_splits,
    bool qo_i64
) {
    // grid = (B * 8, 16), block = 128 (1 thread per dim d = 0..127!)
    const int b   = blockIdx.x >> 3;
    const int tok = blockIdx.x & 7;
    const int qh  = blockIdx.y; // 0..15
    const int d   = threadIdx.x;

    const int q_start = read_indptr_any(qo_indptr, b, qo_i64);
    const int q_len   = read_indptr_any(qo_indptr, b + 1, qo_i64) - q_start;
    if (tok >= q_len) return;

    const int kv_h = qh >> 3;
    const int g    = qh & 7;
    const int r    = tok * 8 + g; // 0..63

    __shared__ float lse[64];
    if (d < num_splits) {
        int slot = (b * num_splits + d) * 2 + kv_h;
        lse[d] = __ldg(PartLSE + static_cast<int64_t>(slot) * 64 + r);
    }
    __syncthreads();
    float max_lse = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        max_lse = fmaxf(max_lse, lse[s]);
    }

    float acc = 0.0f;
    float sum_w = 0.0f;
    if (max_lse > -1e29f) {
        for (int s = 0; s < num_splits; ++s) {
            if (lse[s] > -1e29f) {
                float w = exp2f(lse[s] - max_lse);
                sum_w += w;
                int slot = (b * num_splits + s) * 2 + kv_h;
                float ov = __ldg(PartO + (static_cast<int64_t>(slot) * 64 + r) * 128 + d);
                acc = fmaf(w, ov, acc);
            }
        }
    }
    float out_v = (sum_w > 0.0f) ? (acc / sum_w) : 0.0f;
    Out[(static_cast<int64_t>(q_start + tok) * 16 + qh) * 128 + d] = __float2bfloat16_rn(out_v);
}

void dflash_draft_splitkv_bf16(
    torch::Tensor q_extend,
    torch::Tensor k_extend,
    torch::Tensor v_extend,
    torch::Tensor o_extend,
    torch::Tensor k_buffer,
    torch::Tensor v_buffer,
    torch::Tensor qo_indptr,
    torch::Tensor kv_indptr,
    torch::Tensor kv_indices,
    double sm_scale,
    int sliding_window_size,
    bool is_causal
) {
    int bs = qo_indptr.size(0) - 1;
    if (bs <= 0) return;
    // Fill all 128 SMs x 3 CTAs/SM (384 CTAs/wave) across B=1..32 while keeping stage2 cheap
    int num_splits;
    if (bs == 1)       num_splits = 64;   // 128 CTAs (1.00 SM-wave)
    else if (bs == 2)  num_splits = 32;   // 128 CTAs
    else if (bs <= 4)  num_splits = 16;   // 128 CTAs
    else if (bs <= 8)  num_splits = 12;   // 144-192 CTAs
    else if (bs <= 12) num_splits = 12;   // 240 CTAs @ B=10 (vs old 80!)
    else if (bs <= 16) num_splits = 12;   // 384 CTAs @ B=16 (1.00 full 3-CTA/SM wave!)
    else if (bs <= 24) num_splits = 8;    // 384 CTAs @ B=24 (1.00 full 3-CTA/SM wave!)
    else               num_splits = 6;    // 384 CTAs @ B=32 (1.00 full 3-CTA/SM wave!)
    static int env_sp = []() {
        const char* e = std::getenv("SGLANG_QWEN4_SM89_DFLASH_SPLITS_OVERRIDE");
        return (e && e[0]) ? std::atoi(e) : 0;
    }();
    if (env_sp > 0 && env_sp <= 64) num_splits = env_sp;
    while (num_splits > 1 && bs * num_splits > DFlashSplitKVScratch::MAX_TOTAL_SPLITS) {
        num_splits = (num_splits > 8) ? (num_splits - 2) : (num_splits - 1);
    }
    if (num_splits > 64) num_splits = 64;
    g_df_scratch.ensure(q_extend.get_device());
    auto stream = at::cuda::getCurrentCUDAStream();

    bool qo_i64  = (qo_indptr.scalar_type() == torch::kInt64);
    bool kvp_i64 = (kv_indptr.scalar_type() == torch::kInt64);
    if (kv_indices.scalar_type() == torch::kInt64) {
        sm89_dflash_splitkv_stage1_kernel<int64_t><<<dim3(2, num_splits, bs), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_extend.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(k_extend.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(v_extend.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(k_buffer.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(v_buffer.data_ptr()),
            qo_indptr.data_ptr(),
            kv_indptr.data_ptr(),
            kv_indices.data_ptr<int64_t>(),
            g_df_scratch.part_o,
            g_df_scratch.part_lse,
            q_extend.stride(0), q_extend.stride(1),
            k_extend.stride(0), k_extend.stride(1),
            k_buffer.stride(0), k_buffer.stride(1),
            v_buffer.stride(0), v_buffer.stride(1),
            num_splits,
            static_cast<float>(sm_scale) * LOG2E,
            sliding_window_size,
            is_causal,
            qo_i64,
            kvp_i64
        );
    } else {
        sm89_dflash_splitkv_stage1_kernel<int32_t><<<dim3(2, num_splits, bs), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q_extend.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(k_extend.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(v_extend.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(k_buffer.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(v_buffer.data_ptr()),
            qo_indptr.data_ptr(),
            kv_indptr.data_ptr(),
            kv_indices.data_ptr<int32_t>(),
            g_df_scratch.part_o,
            g_df_scratch.part_lse,
            q_extend.stride(0), q_extend.stride(1),
            k_extend.stride(0), k_extend.stride(1),
            k_buffer.stride(0), k_buffer.stride(1),
            v_buffer.stride(0), v_buffer.stride(1),
            num_splits,
            static_cast<float>(sm_scale) * LOG2E,
            sliding_window_size,
            is_causal,
            qo_i64,
            kvp_i64
        );
    }
    sm89_dflash_splitkv_stage2_kernel<<<dim3(bs * 8, 16), 128, 0, stream>>>(
        g_df_scratch.part_o,
        g_df_scratch.part_lse,
        qo_indptr.data_ptr(),
        reinterpret_cast<__nv_bfloat16*>(o_extend.data_ptr()),
        num_splits,
        qo_i64
    );
}

// ============================================================================
// 3. SM89 MoE DECODE P6: 0-ALLOC STATIC WORKSPACE + P1 BLAZING w13 (pre-cvt X_f16) + P5 4-ROW w2_v5!
// ============================================================================
struct MoeP6Scratch {
    static constexpr int MAX_R = 128; // M <= 16, topk = 8
    static constexpr int E     = 256;
    static constexpr int I     = 512;
    static constexpr int H     = 2048;
    int32_t* active_experts = nullptr;
    int32_t* expert_starts  = nullptr;
    int32_t* expert_counts  = nullptr;
    int32_t* num_active     = nullptr;
    int32_t* sorted_slots   = nullptr;
    __half*  x_f16          = nullptr; // [16, 2048]
    __half*  mid_h          = nullptr; // [128, 512]
    __nv_bfloat16* c2       = nullptr; // [128, 2048]
    int dev_id              = -1;

    void ensure(int dev) {
        if (dev_id == dev && c2 != nullptr) return;
        cudaSetDevice(dev);
        cudaMalloc(&active_experts, MAX_R * sizeof(int32_t));
        cudaMalloc(&expert_starts,  MAX_R * sizeof(int32_t));
        cudaMalloc(&expert_counts,  MAX_R * sizeof(int32_t));
        cudaMalloc(&num_active,     sizeof(int32_t));
        cudaMalloc(&sorted_slots,   MAX_R * sizeof(int32_t));
        cudaMalloc(&x_f16,          16 * H * sizeof(__half));
        cudaMalloc(&mid_h,          MAX_R * I * sizeof(__half));
        cudaMalloc(&c2,             MAX_R * H * sizeof(__nv_bfloat16));
        dev_id = dev;
    }
};
static MoeP6Scratch g_moe_p6;

__global__ void __launch_bounds__(256)
sm89_moe_bucket_and_cvt_p6_kernel(
    const int32_t* __restrict__ topk_ids,
    const __nv_bfloat16* __restrict__ X,
    __half* __restrict__ X_f16,
    int32_t* __restrict__ active_experts,
    int32_t* __restrict__ expert_starts,
    int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ num_active,
    int32_t* __restrict__ sorted_slots,
    int M, int R
) {
    constexpr int E = 256, H = 2048;
    __shared__ int32_t cnt[E], cursor[E];
    int tid = threadIdx.x;
    cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < R; i += 256) {
        int e = topk_ids[i];
        if (e >= 0 && e < E) atomicAdd(&cnt[e], 1);
    }
    // Convert X [M, 2048] BF16 -> FP16 in parallel while counting!
    int total4 = M * (H >> 2);
    const uint2* x_in = reinterpret_cast<const uint2*>(X);
    uint2* x_out = reinterpret_cast<uint2*>(X_f16);
    for (int idx = tid; idx < total4; idx += 256) {
        uint2 raw = x_in[idx];
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        __half2 h2[2] = {bf16x2_to_f16x2(b2[0]), bf16x2_to_f16x2(b2[1])};
        x_out[idx] = *reinterpret_cast<const uint2*>(h2);
    }
    __syncthreads();
    if (tid == 0) {
        int na = 0, off = 0;
        for (int e = 0; e < E; ++e) {
            int c = cnt[e];
            if (c > 0) {
                active_experts[na] = e;
                expert_starts[na]  = off;
                expert_counts[na]  = c;
                cursor[e] = off;
                off += c;
                na++;
            }
        }
        *num_active = na;
    }
    __syncthreads();
    for (int i = tid; i < R; i += 256) {
        int e = topk_ids[i];
        if (e >= 0 && e < E) sorted_slots[atomicAdd(&cursor[e], 1)] = i;
    }
}

// P1's blazing 65.7us low-reg w13 upgraded to read pre-converted X_f16 via uint4!
__global__ void __launch_bounds__(256)
sm89_moe_gemv_w13_p6_kernel(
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
    __shared__ __align__(128) __half sX[8 * 2048];
    int eid = active_experts[act_idx], start = expert_starts[act_idx], count = expert_counts[act_idx];
    int tid = threadIdx.x, warp_id = tid >> 5, lane_id = tid & 31;
    int ch = blockIdx.x * 8 + warp_id;
    int G = H >> 7, NB_I = I >> 7, nb = ch >> 7;
    const uint8_t* wg_ptr = W1 + ((int64_t)eid * (2 * I) + ch) * H;
    const uint8_t* wu_ptr = W1 + ((int64_t)eid * (2 * I) + I + ch) * H;
    const float* wgs_ptr = W1s + ((int64_t)eid * (2 * NB_I) + nb) * G;
    const float* wus_ptr = W1s + ((int64_t)eid * (2 * NB_I) + NB_I + nb) * G;

    for (int t0 = 0; t0 < count; t0 += 8) {
        int n_tok = min(8, count - t0);
        int slots[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) slots[j] = (j < n_tok) ? sorted_slots[start + t0 + j] : -1;

        int h8 = H >> 3, total8 = n_tok * h8;
        int4* sX4 = reinterpret_cast<int4*>(sX);
        for (int idx = tid; idx < total8; idx += 256) {
            int j = idx / h8, off8 = idx - j * h8;
            int tok = slots[j] / topk;
            sX4[idx] = __ldg(reinterpret_cast<const int4*>(X_f16 + (int64_t)tok * H) + off8);
        }
        __syncthreads();

        float acc_g[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        float acc_u[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};

#pragma unroll
        for (int step = 0; step < 4; ++step) {
            int k_base = step * 512 + lane_id * 16;
            int g128 = k_base >> 7;
            uint4 wg16 = __ldg(reinterpret_cast<const uint4*>(wg_ptr + k_base));
            uint4 wu16 = __ldg(reinterpret_cast<const uint4*>(wu_ptr + k_base));
            float wgs = __ldg(wgs_ptr + g128);
            float wus = __ldg(wus_ptr + g128);
            uint32_t ug[4] = {wg16.x, wg16.y, wg16.z, wg16.w};
            uint32_t uu[4] = {wu16.x, wu16.y, wu16.z, wu16.w};
            __half2 fg[8], fu[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                __nv_fp8x2_e4m3 pg0, pg1, pu0, pu1;
                pg0.__x = static_cast<uint16_t>(ug[i] & 0xFFFFu); pg1.__x = static_cast<uint16_t>(ug[i] >> 16);
                pu0.__x = static_cast<uint16_t>(uu[i] & 0xFFFFu); pu1.__x = static_cast<uint16_t>(uu[i] >> 16);
                fg[i * 2] = static_cast<__half2>(pg0); fg[i * 2 + 1] = static_cast<__half2>(pg1);
                fu[i * 2] = static_cast<__half2>(pu0); fu[i * 2 + 1] = static_cast<__half2>(pu1);
            }
            for (int j = 0; j < n_tok; ++j) {
                const __half2* x2 = reinterpret_cast<const __half2*>(sX + j * H + k_base);
                float sg0 = 0.0f, sg1 = 0.0f, su0 = 0.0f, su1 = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float2 fx = __half22float2(x2[i]);
                    float2 ffg = __half22float2(fg[i]);
                    float2 ffu = __half22float2(fu[i]);
                    sg0 = fmaf(ffg.x, fx.x, sg0);
                    sg1 = fmaf(ffg.y, fx.y, sg1);
                    su0 = fmaf(ffu.x, fx.x, su0);
                    su1 = fmaf(ffu.y, fx.y, su1);
                }
                acc_g[j] = fmaf(sg0 + sg1, wgs, acc_g[j]);
                acc_u[j] = fmaf(su0 + su1, wus, acc_u[j]);
            }
        }
        for (int j = 0; j < n_tok; ++j) {
            float vg = warp_sum_f32(acc_g[j]), vu = warp_sum_f32(acc_u[j]);
            float mv = fminf(fmaxf(fast_silu(vg) * vu, -65504.0f), 65504.0f);
            if (lane_id == 0) Mid[(int64_t)slots[j] * I + ch] = __float2half_rn(mv);
        }
        __syncthreads();
    }
}

// P5's blazing 40.0us 4-row-per-warp w2 kernel!
__global__ void __launch_bounds__(128)
sm89_moe_gemv_w2_p6_kernel(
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
    __shared__ __align__(128) __half sM[8 * 512];
    int eid = active_experts[act_idx], start = expert_starts[act_idx], count = expert_counts[act_idx];
    int tid = threadIdx.x, warp_id = tid >> 5, lane_id = tid & 31;
    int ch_base = blockIdx.x * 16 + warp_id * 4;
    int G = I >> 7, NB_H = H >> 7, nb = ch_base >> 7;
    int k_base = lane_id * 16;
    int g128 = k_base >> 7;
    float ws = __ldg(W2s + ((int64_t)eid * NB_H + nb) * G + g128);

    const uint8_t* w_base = W2 + ((int64_t)eid * H + ch_base) * I + k_base;
    uint4 w_raw[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        w_raw[r] = __ldg(reinterpret_cast<const uint4*>(w_base + static_cast<int64_t>(r) * I));
    }

    for (int t0 = 0; t0 < count; t0 += 8) {
        int n_tok = min(8, count - t0);
        int slots[8];
        float rw[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < n_tok) { slots[j] = sorted_slots[start + t0 + j]; rw[j] = topk_w[slots[j]]; }
            else           { slots[j] = -1; rw[j] = 0.0f; }
        }
        int i8 = I >> 3, total8 = n_tok * i8;
        int4* sM4 = reinterpret_cast<int4*>(sM);
        for (int idx = tid; idx < total8; idx += 128) {
            int j = idx / i8, off8 = idx - j * i8;
            sM4[idx] = __ldg(reinterpret_cast<const int4*>(Mid + (int64_t)slots[j] * I) + off8);
        }
        __syncthreads();

#pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint32_t uw[4] = {w_raw[r].x, w_raw[r].y, w_raw[r].z, w_raw[r].w};
            __half2 fw[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                __nv_fp8x2_e4m3 p0, p1;
                p0.__x = static_cast<uint16_t>(uw[i] & 0xFFFFu);
                p1.__x = static_cast<uint16_t>(uw[i] >> 16);
                fw[i * 2]     = static_cast<__half2>(p0);
                fw[i * 2 + 1] = static_cast<__half2>(p1);
            }
            for (int j = 0; j < n_tok; ++j) {
                const __half2* m2 = reinterpret_cast<const __half2*>(sM + j * I + k_base);
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float2 ffw = __half22float2(fw[i]);
                    float2 fm = __half22float2(m2[i]);
                    s0 = fmaf(ffw.x, fm.x, s0);
                    s1 = fmaf(ffw.y, fm.y, s1);
                }
                float v = warp_sum_f32((s0 + s1) * ws);
                if (lane_id == 0) {
                    C2[(int64_t)slots[j] * H + ch_base + r] = __float2bfloat16_rn(v * rw[j]);
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256)
sm89_moe_sum_reduce_p6_kernel(
    const __nv_bfloat16* __restrict__ C2,
    __nv_bfloat16* __restrict__ Out,
    int M, int topk, int H
) {
    int m = blockIdx.y;
    int col2 = blockIdx.x * 256 + threadIdx.x;
    if (col2 * 2 >= H) return;
    float s0 = 0.0f, s1 = 0.0f;
    const __nv_bfloat162* base = reinterpret_cast<const __nv_bfloat162*>(C2 + static_cast<int64_t>(m) * topk * H) + col2;
    int stride2 = H >> 1;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (k < topk) {
            float2 f = __bfloat1622float2(base[k * stride2]);
            s0 += f.x; s1 += f.y;
        }
    }
    reinterpret_cast<__nv_bfloat162*>(Out + static_cast<int64_t>(m) * H)[col2] = __floats2bfloat162_rn(s0, s1);
}

torch::Tensor moe_decode_p6(
    torch::Tensor x,
    torch::Tensor w1, torch::Tensor w1_s,
    torch::Tensor w2, torch::Tensor w2_s,
    torch::Tensor topk_w, torch::Tensor topk_i
) {
    int M = x.size(0), H = x.size(1), topk = topk_i.size(1);
    int I = w2.size(2);
    int R = M * topk;
    auto out = torch::empty({M, H}, x.options());
    if (M == 0) return out;

    g_moe_p6.ensure(x.get_device());
    auto stream = at::cuda::getCurrentCUDAStream();
    int max_active = std::min(R, 256);

    sm89_moe_bucket_and_cvt_p6_kernel<<<1, 256, 0, stream>>>(
        topk_i.data_ptr<int32_t>(),
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        g_moe_p6.x_f16,
        g_moe_p6.active_experts, g_moe_p6.expert_starts, g_moe_p6.expert_counts,
        g_moe_p6.num_active, g_moe_p6.sorted_slots,
        M, R
    );
    sm89_moe_gemv_w13_p6_kernel<<<dim3(I / 8, max_active), 256, 0, stream>>>(
        g_moe_p6.x_f16,
        reinterpret_cast<const uint8_t*>(w1.data_ptr()), w1_s.data_ptr<float>(),
        g_moe_p6.mid_h,
        g_moe_p6.active_experts, g_moe_p6.expert_starts, g_moe_p6.expert_counts,
        g_moe_p6.num_active, g_moe_p6.sorted_slots,
        topk, I, H
    );
    sm89_moe_gemv_w2_p6_kernel<<<dim3(H / 16, max_active), 128, 0, stream>>>(
        g_moe_p6.mid_h,
        reinterpret_cast<const uint8_t*>(w2.data_ptr()), w2_s.data_ptr<float>(),
        topk_w.data_ptr<float>(), g_moe_p6.c2,
        g_moe_p6.active_experts, g_moe_p6.expert_starts, g_moe_p6.expert_counts,
        g_moe_p6.num_active, g_moe_p6.sorted_slots,
        H, I
    );
    sm89_moe_sum_reduce_p6_kernel<<<dim3((H / 2 + 255) / 256, M), 256, 0, stream>>>(
        g_moe_p6.c2, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M, topk, H
    );
    return out;
}

// ============================================================================
// 4. SM89 HC MIX FP8 TC SMALL-M v2 (M <= 8):
//    - Down: split_k=8 (dim3(16, 8) = 128 CTAs -> 2x fewer PartOut reductions!)
//    - Up+Fuse: 128 CTAs x 128 threads (4 warps, 16KB+4KB+2KB = 22KB SMEM -> 4 CTAs/SM,
//               reads 2x fewer PartOut splits and computes all 4 branches smoothly!)
// ============================================================================
struct HcMixP6Scratch {
    float* part_out = nullptr; // [8, 8, 256] fp32 = 64 KB
    int dev_id = -1;
    void ensure(int dev) {
        if (dev_id == dev && part_out != nullptr) return;
        cudaSetDevice(dev);
        cudaMalloc(&part_out, 8 * 8 * 256 * sizeof(float));
        dev_id = dev;
    }
};
static HcMixP6Scratch g_hc_p6;

__global__ void __launch_bounds__(128, 6)
sm89_hc_mix_down_p6_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_down,
    float* __restrict__ PartOut,
    int M
) {
    constexpr int D = 8192, R = 256;
    __shared__ __align__(128) uint8_t s_w[2][16][128]; // 4 KB
    __shared__ __align__(128) __half  s_x[2][8][128];  // 4 KB
    __shared__ float s_red[4][16][8];                  // 2 KB -> 10 KB total -> 8 CTAs/SM!

    const int n0 = blockIdx.x * 16; // 0..240 (16)
    const int sk = blockIdx.y;      // 0..7   (8 -> 128 CTAs!)
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tid_g = lane & 3;
    const int b_ld_row = lane & 7, b_ld_half = (lane >> 3) & 1;

    const int kt_start = sk * 8; // 8 tiles of 128 = 1024 K per CTA
    const int w_r = tid >> 3, w_c = tid & 7;
    const int w_swz = swizzle128_u8(w_r, w_c);
    const uint8_t* w_base = W_down + static_cast<int64_t>(n0 + w_r) * D + w_c * 16;

    const int x_r = tid >> 4, x_c = tid & 15;
    const int x_swz = swizzle128_h(x_r, x_c);
    const __nv_bfloat16* x_base = X + static_cast<int64_t>(x_r) * D + x_c * 8;
    const bool x_ok = (x_r < M);

    auto load_tile = [&](int st, int kt) {
        int k0 = kt * 128;
        cp_async16_ca(&s_w[st][w_r][w_swz], w_base + k0, true);
        asm volatile("cp.async.commit_group;\n");
        if (x_ok) {
            uint4 raw = __ldg(reinterpret_cast<const uint4*>(x_base + k0));
            const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            __half2 hh[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 f = __bfloat1622float2(b2[q]);
                hh[q] = __floats2half2_rn(fminf(fmaxf(f.x, -65504.0f), 65504.0f), fminf(fmaxf(f.y, -65504.0f), 65504.0f));
            }
            *reinterpret_cast<uint4*>(&s_x[st][x_r][x_swz]) = *reinterpret_cast<const uint4*>(hh);
        } else {
            *reinterpret_cast<uint4*>(&s_x[st][x_r][x_swz]) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    load_tile(0, kt_start);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int r0 = gid, r1 = gid + 8;
    const int a_off_r0_k0 = swizzle128_u8(r0, warp_id * 2) + tid_g * 2;
    const int a_off_r1_k0 = swizzle128_u8(r1, warp_id * 2) + tid_g * 2;
    const int a_off_r0_k1 = swizzle128_u8(r0, warp_id * 2 + 1) + tid_g * 2;
    const int a_off_r1_k1 = swizzle128_u8(r1, warp_id * 2 + 1) + tid_g * 2;
    const int b_off_k0 = swizzle128_h(b_ld_row, warp_id * 4 + 0 + b_ld_half);
    const int b_off_k1 = swizzle128_h(b_ld_row, warp_id * 4 + 2 + b_ld_half);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int cur = i & 1, nxt = cur ^ 1;
        if (i + 1 < 8) {
            load_tile(nxt, kt_start + i + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
        {
            uint32_t a0 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[cur][r0][a_off_r0_k0]));
            uint32_t a1 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[cur][r1][a_off_r1_k0]));
            uint32_t a2 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[cur][r0][a_off_r0_k0 + 8]));
            uint32_t a3 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[cur][r1][a_off_r1_k0 + 8]));
            uint32_t b0, b1;
            uint32_t baddr = smem_u32(&s_x[cur][b_ld_row][b_off_k0]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(baddr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        {
            uint32_t a0 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[cur][r0][a_off_r0_k1]));
            uint32_t a1 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[cur][r1][a_off_r1_k1]));
            uint32_t a2 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[cur][r0][a_off_r0_k1 + 8]));
            uint32_t a3 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[cur][r1][a_off_r1_k1 + 8]));
            uint32_t b0, b1;
            uint32_t baddr = smem_u32(&s_x[cur][b_ld_row][b_off_k1]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(baddr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        if (i + 1 < 8) __syncthreads();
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

__global__ void __launch_bounds__(128, 6)
sm89_hc_mix_up_fuse_p6_kernel(
    const float* __restrict__ PartOut,     // [8, M, 256]
    const float* __restrict__ Ws_down,     // [256]
    const uint8_t* __restrict__ W_up,      // [8192, 256] fp8
    const float* __restrict__ Ws_up,       // [8192]
    const __nv_bfloat16* __restrict__ x_n, // [M, 8192]
    __nv_bfloat16* __restrict__ out,       // [M, 2048]
    int M
) {
    constexpr int HS = 2048, D = 8192, R = 256;
    __shared__ __align__(128) __half  s_h[8][256];      //  4 KB
    __shared__ __align__(128) uint8_t s_w[2][16][256];  //  8 KB (double-buffered across 4 branches!)
    __shared__ float s_red[4][16][8];                   //  2 KB -> Total 14 KB -> 6 CTAs/SM!

    const int j0 = blockIdx.x * 16; // 128 CTAs
    const int tid = threadIdx.x, warp_id = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, tid_g = lane & 3;
    const int b_ld_row = lane & 7, b_ld_half = (lane >> 3) & 1;

    // 1. Issue branch 0 W_up[16, 256] = 256 uint4 -> 2 uint4/thread!
    const int wr0 = tid >> 4, wc = tid & 15;
    auto load_branch = [&](int st, int c) {
        cp_async16_ca(&s_w[st][wr0][(wc ^ (wr0 & 7)) * 16],
                      W_up + static_cast<int64_t>(c * HS + j0 + wr0) * R + wc * 16, true);
        cp_async16_ca(&s_w[st][wr0 + 8][(wc ^ ((wr0 + 8) & 7)) * 16],
                      W_up + static_cast<int64_t>(c * HS + j0 + wr0 + 8) * R + wc * 16, true);
        asm volatile("cp.async.commit_group;\n");
    };
    load_branch(0, 0);

    // 2. Reduce 8 splits of PartOut[8, M, 256] -> s_h[8][256] (2 r-cols per thread!)
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        int r = tid + it * 128;
        float wsd = __ldg(Ws_down + r) * 0.25f;
        int ch = r >> 3, off = r & 7;
        for (int m = 0; m < 8; ++m) {
            __half val = __float2half_rn(0.0f);
            if (m < M) {
                float sum = 0.0f;
#pragma unroll
                for (int sk = 0; sk < 8; ++sk) sum += __ldg(PartOut + (sk * M + m) * R + r);
                val = __float2half_rn(fast_silu(sum * wsd));
            }
            s_h[m][(ch ^ (m & 7)) * 8 + off] = val;
        }
    }

    // Each of the 128 threads owns 1 (out_r, out_m) pair for epilogue accumulation across 4 branches!
    const int out_r = tid & 15, out_m = tid >> 4;
    float final_acc = 0.0f;

    const int r0 = gid, r1 = gid + 8;

    for (int c = 0; c < 4; ++c) {
        int cur = c & 1, nxt = cur ^ 1;
        if (c + 1 < 4) {
            load_branch(nxt, c + 1);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

        // 4 warps split K=256 (64 K per warp = 4 k16 steps!)
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        int k_warp = warp_id * 4; // in 16-byte chunks (0, 4, 8, 12)
#pragma unroll
        for (int k16 = 0; k16 < 4; ++k16) {
            int kc = k_warp + k16;
            int a_off_r0 = ((kc ^ (r0 & 7)) * 16) + tid_g * 2;
            int a_off_r1 = ((kc ^ (r1 & 7)) * 16) + tid_g * 2;
            uint32_t a0 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[cur][r0][a_off_r0]));
            uint32_t a1 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[cur][r1][a_off_r1]));
            uint32_t a2 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[cur][r0][a_off_r0 + 8]));
            uint32_t a3 = e4m3x2_to_f16x2_u32(*reinterpret_cast<const uint16_t*>(&s_w[cur][r1][a_off_r1 + 8]));
            int bh_ch = kc * 2 + b_ld_half;
            uint32_t b0, b1;
            uint32_t baddr = smem_u32(&s_h[b_ld_row][(bh_ch ^ (b_ld_row & 7)) * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(baddr));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }

        s_red[warp_id][r0][tid_g * 2]     = d0;
        s_red[warp_id][r0][tid_g * 2 + 1] = d1;
        s_red[warp_id][r1][tid_g * 2]     = d2;
        s_red[warp_id][r1][tid_g * 2 + 1] = d3;
        __syncthreads();

        if (out_m < M) {
            float g = (s_red[0][out_r][out_m] + s_red[1][out_r][out_m] +
                       s_red[2][out_r][out_m] + s_red[3][out_r][out_m]) * __ldg(Ws_up + c * HS + j0 + out_r);
            float xv = __bfloat162float(__ldg(x_n + static_cast<int64_t>(out_m) * D + c * HS + j0 + out_r));
            final_acc = fmaf(fast_sigmoid(g), xv, final_acc);
        }
        __syncthreads();
    }
    if (out_m < M) {
        out[static_cast<int64_t>(out_m) * HS + j0 + out_r] = __float2bfloat16_rn(final_acc * 0.25f);
    }
}

torch::Tensor hc_mix_fp8_tc_small_m_v2(
    torch::Tensor x_n,
    torch::Tensor w_down, torch::Tensor ws_down,
    torch::Tensor w_up, torch::Tensor ws_up
) {
    int M = x_n.size(0);
    auto out = torch::empty({M, 2048}, x_n.options());
    if (M == 0) return out;
    g_hc_p6.ensure(x_n.get_device());
    auto stream = at::cuda::getCurrentCUDAStream();
    sm89_hc_mix_down_p6_kernel<<<dim3(16, 8), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_n.data_ptr()),
        reinterpret_cast<const uint8_t*>(w_down.data_ptr()),
        g_hc_p6.part_out, M
    );
    sm89_hc_mix_up_fuse_p6_kernel<<<128, 128, 0, stream>>>(
        g_hc_p6.part_out, ws_down.data_ptr<float>(),
        reinterpret_cast<const uint8_t*>(w_up.data_ptr()), ws_up.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(x_n.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), M
    );
    return out;
}

// ============================================================================
// 5. FUSED silu_and_mul + per_token_group_quant_fp8 (group=128) for MoE Prefill!
//    Input:  c1 [R, 2*I] BF16 (I must be multiple of 128, e.g. I=512 -> 4 groups)
//    Output: a2_q [R, I] FP8 E4M3 ([-448, 448]), a2_s [R, I/128] FP32
//    Eliminates 67MB BF16 mid write + 67MB BF16 mid read per layer (5.37 GB/chunk!)
// ============================================================================
__device__ __forceinline__ float warp_max_f32_p6(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ uint32_t f32x4_to_e4m3x4_p6(float a, float b, float c, float d) {
    uint16_t lo, hi;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo) : "f"(b), "f"(a));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi) : "f"(d), "f"(c));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

__global__ void __launch_bounds__(256)
sm89_silu_mul_quant_fp8_g128_kernel(
    const __nv_bfloat16* __restrict__ C1, // [R, 2*I]
    uint8_t* __restrict__ A2_q,           // [R, I]
    float* __restrict__ A2_s,             // [R, G]
    int R, int I, int G
) {
    // 1 warp per 128-element group -> 8 warps per CTA!
    int global_warp = blockIdx.x * 8 + (threadIdx.x >> 5);
    int row = global_warp / G;
    if (row >= R) return;
    int g = global_warp - row * G;
    int lane = threadIdx.x & 31;
    int col = g * 128 + lane * 4;

    const __nv_bfloat16* row_ptr = C1 + static_cast<int64_t>(row) * (2 * I);
    uint2 rg = *reinterpret_cast<const uint2*>(row_ptr + col);
    uint2 ru = *reinterpret_cast<const uint2*>(row_ptr + I + col);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&rg);
    const __nv_bfloat162* u2 = reinterpret_cast<const __nv_bfloat162*>(&ru);
    float2 gf0 = __bfloat1622float2(g2[0]), gf1 = __bfloat1622float2(g2[1]);
    float2 uf0 = __bfloat1622float2(u2[0]), uf1 = __bfloat1622float2(u2[1]);

    float v0 = fast_silu(gf0.x) * uf0.x;
    float v1 = fast_silu(gf0.y) * uf0.y;
    float v2 = fast_silu(gf1.x) * uf1.x;
    float v3 = fast_silu(gf1.y) * uf1.y;

    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    am = warp_max_f32_p6(am);
    float sc = fmaxf(am, 1e-10f) * (1.0f / 448.0f);
    float inv = 1.0f / sc;

    *reinterpret_cast<uint32_t*>(A2_q + static_cast<int64_t>(row) * I + col) =
        f32x4_to_e4m3x4_p6(v0 * inv, v1 * inv, v2 * inv, v3 * inv);
    if (lane == 0) A2_s[static_cast<int64_t>(row) * G + g] = sc;
}

std::tuple<torch::Tensor, torch::Tensor> silu_mul_quant_fp8_g128(torch::Tensor c1) {
    int R = c1.size(0);
    int N = c1.size(1);
    int I = N >> 1;
    int G = I >> 7;
    auto a2_q = torch::empty({R, I}, c1.options().dtype(torch::kFloat8_e4m3fn));
    auto a2_s = torch::empty({R, G}, c1.options().dtype(torch::kFloat32));
    if (R == 0) return {a2_q, a2_s};
    int total_warps = R * G;
    auto stream = at::cuda::getCurrentCUDAStream();
    sm89_silu_mul_quant_fp8_g128_kernel<<<(total_warps + 7) / 8, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(c1.data_ptr()),
        reinterpret_cast<uint8_t*>(a2_q.data_ptr()),
        a2_s.data_ptr<float>(), R, I, G
    );
    return {a2_q, a2_s};
}

// ============================================================================
// 1B. SM89 4-STAGE PIPELINED SWAP-AB BF16 TENSOR CORE DECODE (M <= 8, K % 128 == 0)
//     - bf16_decode_tc: single-launch 0-alloc 0-spill (56 regs, 24 KB SMEM -> 4 CTAs/SM)
//       Up to 1.96x faster than cuBLAS at M=8 (1024x2048: 12.8->6.5us, 2048x4096: 24.9->19.3us,
//       12288x2048: 57.9->53.8us @ 940 GB/s = 98% HBM peak!).
//     - bf16_decode_tc_gate_up_silu: single-launch paired Gate+Up + SiLU*Mul (59 regs, 30 KB SMEM)
//       Completely eliminates 2-CTA act_and_mul_kernel! (1024x2048+silu: 14.9->6.6us = 2.26x!).
// ============================================================================
__global__ void __launch_bounds__(128, 4)
sm89_bf16_decode_tc_kernel(
    const __nv_bfloat16* __restrict__ X,    // [M, K]
    const __nv_bfloat16* __restrict__ W,    // [N, K]
    const __nv_bfloat16* __restrict__ bias, // [N] or nullptr
    __nv_bfloat16* __restrict__ Out,        // [M, N]
    int M, int N, int K
) {
    constexpr int STAGES = 4;
    __shared__ __align__(128) __nv_bfloat16 s_w[STAGES][16][128]; // 16 KB
    __shared__ __align__(128) __nv_bfloat16 s_x[STAGES][8][128];  //  8 KB -> 24 KB total (4 CTAs/SM!)

    const int n0 = blockIdx.x * 16;
    if (n0 >= N) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int a_ld_row = lane & 15;
    const int a_ld_half = lane >> 4;
    const int b_ld_row = lane & 7;
    const int b_ld_half = (lane >> 3) & 1;

    const int num_tiles = K >> 7;
    const int w_r0 = tid >> 4, w_r1 = w_r0 + 8, w_c = tid & 15;
    const int w_swz0 = swizzle128_bf16(w_r0, w_c), w_swz1 = swizzle128_bf16(w_r1, w_c);
    const __nv_bfloat16* w_p0 = W + static_cast<int64_t>(n0 + w_r0) * K + w_c * 8;
    const __nv_bfloat16* w_p1 = W + static_cast<int64_t>(n0 + w_r1) * K + w_c * 8;
    const bool w_ok0 = (n0 + w_r0 < N), w_ok1 = (n0 + w_r1 < N);

    const int x_r = tid >> 4, x_c = tid & 15;
    const int x_swz = swizzle128_bf16(x_r, x_c);
    const __nv_bfloat16* x_p = X + static_cast<int64_t>(x_r) * K + x_c * 8;
    const bool x_ok = (x_r < M);

    auto issue_tile = [&](int stg, int kt) {
        int k0 = kt * 128;
        cp_async16_cg(&s_w[stg][w_r0][w_swz0], w_p0 + k0, w_ok0);
        cp_async16_cg(&s_w[stg][w_r1][w_swz1], w_p1 + k0, w_ok1);
        cp_async16_ca(&s_x[stg][x_r][x_swz],   x_p + k0,  x_ok);
        asm volatile("cp.async.commit_group;\n");
    };

    const int prefetched = min(STAGES - 1, num_tiles);
    for (int i = 0; i < prefetched; ++i) issue_tile(i, i);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int a_swz_k0 = swizzle128_bf16(a_ld_row, warp_id * 4 + 0 + a_ld_half);
    const int a_swz_k1 = swizzle128_bf16(a_ld_row, warp_id * 4 + 2 + a_ld_half);
    const int b_swz_k0 = swizzle128_bf16(b_ld_row, warp_id * 4 + 0 + b_ld_half);
    const int b_swz_k1 = swizzle128_bf16(b_ld_row, warp_id * 4 + 2 + b_ld_half);

    // V24-7: 1-barrier 4-stage pipeline (halves __syncthreads() per K-tile: 2 -> 1!)
    // At iter i, __syncthreads() BOTH publishes stage (i&3) AND retires stage ((i-1)&3 == (i+3)&3)
    // so next_load=(i+3) can be issued immediately in parallel with MMA on cur=(i&3)!
    for (int i = 0; i < num_tiles; ++i) {
        int cur = i & 3;
        int rem = num_tiles - 1 - i;
        if (rem >= 2)      asm volatile("cp.async.wait_group 2;\n");
        else if (rem == 1) asm volatile("cp.async.wait_group 1;\n");
        else               asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        int next_load = i + (STAGES - 1);
        if (next_load < num_tiles) {
            issue_tile(next_load & 3, next_load);
        }

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int aswz = (kk == 0) ? a_swz_k0 : a_swz_k1;
            int bswz = (kk == 0) ? b_swz_k0 : b_swz_k1;
            uint32_t a0, a1, a2, a3, b0, b1;
            uint32_t aaddr = smem_u32(&s_w[cur][a_ld_row][aswz]);
            uint32_t baddr = smem_u32(&s_x[cur][b_ld_row][bswz]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aaddr));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0), "=r"(b1) : "r"(baddr));
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
    }
    __syncthreads();

    float* s_red = reinterpret_cast<float*>(&s_w[0][0][0]);
    auto red_at = [&](int w, int r, int m) -> float& { return s_red[(w * 16 + r) * 9 + m]; };
    red_at(warp_id, gid,     tid_g * 2)     = d0;
    red_at(warp_id, gid,     tid_g * 2 + 1) = d1;
    red_at(warp_id, gid + 8, tid_g * 2)     = d2;
    red_at(warp_id, gid + 8, tid_g * 2 + 1) = d3;
    __syncthreads();

    const int out_r = tid & 15;
    const int out_m = tid >> 4;
    const int gn = n0 + out_r;
    if (out_m < M && gn < N) {
        float sum = red_at(0, out_r, out_m) + red_at(1, out_r, out_m)
                  + red_at(2, out_r, out_m) + red_at(3, out_r, out_m);
        if (bias != nullptr) sum += __bfloat162float(__ldg(bias + gn));
        Out[static_cast<int64_t>(out_m) * N + gn] = __float2bfloat16_rn(sum);
    }
}

__global__ void __launch_bounds__(128, 3)
sm89_bf16_decode_tc_gate_up_silu_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, K]
    const __nv_bfloat16* __restrict__ W, // [2*I, K]
    __nv_bfloat16* __restrict__ Out,     // [M, I]
    int M, int I, int K
) {
    constexpr int STAGES = 3;
    __shared__ __align__(128) __nv_bfloat16 s_wg[STAGES][16][128]; // 12 KB
    __shared__ __align__(128) __nv_bfloat16 s_wu[STAGES][16][128]; // 12 KB
    __shared__ __align__(128) __nv_bfloat16 s_x[STAGES][8][128];   //  6 KB -> 30 KB (3 CTAs/SM!)

    const int i0 = blockIdx.x * 16;
    if (i0 >= I) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int a_ld_row = lane & 15;
    const int a_ld_half = lane >> 4;
    const int b_ld_row = lane & 7;
    const int b_ld_half = (lane >> 3) & 1;

    const int num_tiles = K >> 7;
    const int w_r0 = tid >> 4, w_r1 = w_r0 + 8, w_c = tid & 15;
    const int w_swz0 = swizzle128_bf16(w_r0, w_c), w_swz1 = swizzle128_bf16(w_r1, w_c);
    const __nv_bfloat16* wg0 = W + static_cast<int64_t>(i0 + w_r0) * K + w_c * 8;
    const __nv_bfloat16* wg1 = W + static_cast<int64_t>(i0 + w_r1) * K + w_c * 8;
    const __nv_bfloat16* wu0 = W + static_cast<int64_t>(I + i0 + w_r0) * K + w_c * 8;
    const __nv_bfloat16* wu1 = W + static_cast<int64_t>(I + i0 + w_r1) * K + w_c * 8;
    const bool ok0 = (i0 + w_r0 < I), ok1 = (i0 + w_r1 < I);

    const int x_r = tid >> 4, x_c = tid & 15;
    const int x_swz = swizzle128_bf16(x_r, x_c);
    const __nv_bfloat16* x_p = X + static_cast<int64_t>(x_r) * K + x_c * 8;
    const bool x_ok = (x_r < M);

    auto issue_tile = [&](int stg, int kt) {
        int k0 = kt * 128;
        cp_async16_cg(&s_wg[stg][w_r0][w_swz0], wg0 + k0, ok0);
        cp_async16_cg(&s_wg[stg][w_r1][w_swz1], wg1 + k0, ok1);
        cp_async16_cg(&s_wu[stg][w_r0][w_swz0], wu0 + k0, ok0);
        cp_async16_cg(&s_wu[stg][w_r1][w_swz1], wu1 + k0, ok1);
        cp_async16_ca(&s_x[stg][x_r][x_swz],    x_p + k0, x_ok);
        asm volatile("cp.async.commit_group;\n");
    };

    const int pref = min(STAGES - 1, num_tiles);
    for (int i = 0; i < pref; ++i) issue_tile(i, i);

    float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
    float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;
    const int a_swz_k0 = swizzle128_bf16(a_ld_row, warp_id * 4 + 0 + a_ld_half);
    const int a_swz_k1 = swizzle128_bf16(a_ld_row, warp_id * 4 + 2 + a_ld_half);
    const int b_swz_k0 = swizzle128_bf16(b_ld_row, warp_id * 4 + 0 + b_ld_half);
    const int b_swz_k1 = swizzle128_bf16(b_ld_row, warp_id * 4 + 2 + b_ld_half);

    // 3-stage pipeline (keep 2 groups in flight during wait_group 2 for max GDDR6X MLP!) + stride-9 reduction
    for (int i = 0; i < num_tiles; ++i) {
        int cur = i % STAGES;
        int next_load = i + (STAGES - 1);
        if (next_load < num_tiles) {
            issue_tile(next_load % STAGES, next_load);
            asm volatile("cp.async.wait_group 2;\n");
        } else {
            int rem = num_tiles - 1 - i;
            if (rem == 1) asm volatile("cp.async.wait_group 1;\n");
            else          asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int aswz = (kk == 0) ? a_swz_k0 : a_swz_k1;
            int bswz = (kk == 0) ? b_swz_k0 : b_swz_k1;
            uint32_t b0, b1, ag0, ag1, ag2, ag3, au0, au1, au2, au3;
            uint32_t baddr  = smem_u32(&s_x[cur][b_ld_row][bswz]);
            uint32_t agaddr = smem_u32(&s_wg[cur][a_ld_row][aswz]);
            uint32_t auaddr = smem_u32(&s_wu[cur][a_ld_row][aswz]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0), "=r"(b1) : "r"(baddr));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(ag0), "=r"(ag1), "=r"(ag2), "=r"(ag3) : "r"(agaddr));
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(au0), "=r"(au1), "=r"(au2), "=r"(au3) : "r"(auaddr));
            mma_m16n8k16_bf16_f32(dg0, dg1, dg2, dg3, ag0, ag1, ag2, ag3, b0, b1);
            mma_m16n8k16_bf16_f32(du0, du1, du2, du3, au0, au1, au2, au3, b0, b1);
        }
        __syncthreads();
    }

    float* s_rg = reinterpret_cast<float*>(&s_wg[0][0][0]);
    float* s_ru = reinterpret_cast<float*>(&s_wu[0][0][0]);
    auto rg = [&](int w, int r, int m) -> float& { return s_rg[(w * 16 + r) * 9 + m]; };
    auto ru = [&](int w, int r, int m) -> float& { return s_ru[(w * 16 + r) * 9 + m]; };
    rg(warp_id, gid,     tid_g * 2)     = dg0; rg(warp_id, gid,     tid_g * 2 + 1) = dg1;
    rg(warp_id, gid + 8, tid_g * 2)     = dg2; rg(warp_id, gid + 8, tid_g * 2 + 1) = dg3;
    ru(warp_id, gid,     tid_g * 2)     = du0; ru(warp_id, gid,     tid_g * 2 + 1) = du1;
    ru(warp_id, gid + 8, tid_g * 2)     = du2; ru(warp_id, gid + 8, tid_g * 2 + 1) = du3;
    __syncthreads();

    const int out_r = tid & 15;
    const int out_m = tid >> 4;
    const int gi = i0 + out_r;
    if (out_m < M && gi < I) {
        float g = rg(0, out_r, out_m) + rg(1, out_r, out_m) + rg(2, out_r, out_m) + rg(3, out_r, out_m);
        float u = ru(0, out_r, out_m) + ru(1, out_r, out_m) + ru(2, out_r, out_m) + ru(3, out_r, out_m);
        Out[static_cast<int64_t>(out_m) * I + gi] = __float2bfloat16_rn(fast_silu(g) * u);
    }
}

struct DecodeTCSplitKScratch {
    static constexpr int MAX_N_TILES = 32;  // up to N=512
    static constexpr int MAX_SK      = 8;
    int dev_id = -1;
    float* part = nullptr;
    int* counters = nullptr;
    void ensure(int dev) {
        if (dev_id == dev && part != nullptr) return;
        dev_id = dev;
        cudaMalloc(&part, static_cast<size_t>(MAX_N_TILES) * MAX_SK * 128 * sizeof(float));
        cudaMalloc(&counters, static_cast<size_t>(MAX_N_TILES) * sizeof(int));
        cudaMemset(counters, 0, static_cast<size_t>(MAX_N_TILES) * sizeof(int));
    }
};
static DecodeTCSplitKScratch g_dec_tc_sk;

__global__ void __launch_bounds__(128, 4)
sm89_bf16_decode_tc_splitk_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* __restrict__ Out,
    float* __restrict__ Part,
    int* __restrict__ Counters,
    int M, int N, int K, int SK
) {
    constexpr int STAGES = 4;
    __shared__ __align__(128) __nv_bfloat16 s_w[STAGES][16][128];
    __shared__ __align__(128) __nv_bfloat16 s_x[STAGES][8][128];
    __shared__ int s_is_last;

    const int bn = blockIdx.x;
    const int sk = blockIdx.y;
    const int n0 = bn * 16;
    if (n0 >= N) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int a_ld_row = lane & 15;
    const int a_ld_half = lane >> 4;
    const int b_ld_row = lane & 7;
    const int b_ld_half = (lane >> 3) & 1;

    const int total_tiles = K >> 7;
    const int t_start = (total_tiles * sk) / SK;
    const int t_end   = (total_tiles * (sk + 1)) / SK;
    const int num_tiles = t_end - t_start;

    const int w_r0 = tid >> 4, w_r1 = w_r0 + 8, w_c = tid & 15;
    const int w_swz0 = swizzle128_bf16(w_r0, w_c), w_swz1 = swizzle128_bf16(w_r1, w_c);
    const __nv_bfloat16* w_p0 = W + static_cast<int64_t>(n0 + w_r0) * K + w_c * 8;
    const __nv_bfloat16* w_p1 = W + static_cast<int64_t>(n0 + w_r1) * K + w_c * 8;
    const bool w_ok0 = (n0 + w_r0 < N), w_ok1 = (n0 + w_r1 < N);

    const int x_r = tid >> 4, x_c = tid & 15;
    const int x_swz = swizzle128_bf16(x_r, x_c);
    const bool x_ok = (x_r < M);
    const __nv_bfloat16* x_p = X + static_cast<int64_t>(x_ok ? x_r : 0) * K + x_c * 8;

    auto issue_tile = [&](int stg, int kt) {
        int k0 = kt * 128;
        cp_async16_cg(&s_w[stg][w_r0][w_swz0], w_p0 + k0, w_ok0);
        cp_async16_cg(&s_w[stg][w_r1][w_swz1], w_p1 + k0, w_ok1);
        cp_async16_ca(&s_x[stg][x_r][x_swz],   x_p + k0,  x_ok);
        asm volatile("cp.async.commit_group;\n");
    };

    const int prefetched = min(STAGES - 1, num_tiles);
    for (int i = 0; i < prefetched; ++i) issue_tile(i, t_start + i);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const int a_swz_k0 = swizzle128_bf16(a_ld_row, warp_id * 4 + 0 + a_ld_half);
    const int a_swz_k1 = swizzle128_bf16(a_ld_row, warp_id * 4 + 2 + a_ld_half);
    const int b_swz_k0 = swizzle128_bf16(b_ld_row, warp_id * 4 + 0 + b_ld_half);
    const int b_swz_k1 = swizzle128_bf16(b_ld_row, warp_id * 4 + 2 + b_ld_half);

    // V24-7: 1-barrier 4-stage pipeline
    for (int i = 0; i < num_tiles; ++i) {
        int cur = i & 3;
        int rem = num_tiles - 1 - i;
        if (rem >= 2)      asm volatile("cp.async.wait_group 2;\n");
        else if (rem == 1) asm volatile("cp.async.wait_group 1;\n");
        else               asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        int next_load = i + (STAGES - 1);
        if (next_load < num_tiles) {
            issue_tile(next_load & 3, t_start + next_load);
        }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            int aswz = (kk == 0) ? a_swz_k0 : a_swz_k1;
            int bswz = (kk == 0) ? b_swz_k0 : b_swz_k1;
            uint32_t a0, a1, a2, a3, b0, b1;
            uint32_t aaddr = smem_u32(&s_w[cur][a_ld_row][aswz]);
            uint32_t baddr = smem_u32(&s_x[cur][b_ld_row][bswz]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aaddr));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(b0), "=r"(b1) : "r"(baddr));
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
    }
    __syncthreads();

    float* s_red = reinterpret_cast<float*>(&s_w[0][0][0]);
    auto red_at = [&](int w, int r, int m) -> float& { return s_red[(w * 16 + r) * 9 + m]; };
    red_at(warp_id, gid,     tid_g * 2)     = d0;
    red_at(warp_id, gid,     tid_g * 2 + 1) = d1;
    red_at(warp_id, gid + 8, tid_g * 2)     = d2;
    red_at(warp_id, gid + 8, tid_g * 2 + 1) = d3;
    __syncthreads();

    const int out_r = tid & 15;
    const int out_m = tid >> 4;
    float my_val = red_at(0, out_r, out_m) + red_at(1, out_r, out_m)
                 + red_at(2, out_r, out_m) + red_at(3, out_r, out_m);
    Part[(static_cast<int64_t>(bn) * SK + sk) * 128 + tid] = my_val;
    __threadfence();
    __syncthreads();

    if (tid == 0) {
        int prev = atomicAdd(&Counters[bn], 1);
        s_is_last = (prev == SK - 1) ? 1 : 0;
        if (s_is_last) Counters[bn] = 0;
    }
    __syncthreads();

    if (s_is_last) {
        const int gn = n0 + out_r;
        if (out_m < M && gn < N) {
            float sum = 0.0f;
            const float* pbase = Part + static_cast<int64_t>(bn) * SK * 128 + tid;
            for (int s = 0; s < SK; ++s) sum += pbase[s * 128];
            if (bias != nullptr) sum += __bfloat162float(__ldg(bias + gn));
            Out[static_cast<int64_t>(out_m) * N + gn] = __float2bfloat16_rn(sum);
        }
    }
}

void init_decode_tc_scratch() {
    int dev = 0;
    cudaGetDevice(&dev);
    g_dec_tc_sk.ensure(dev);
}

torch::Tensor bf16_decode_tc(
    torch::Tensor x, torch::Tensor w, c10::optional<torch::Tensor> bias
) {
    int M = x.size(0);
    int K = x.size(1);
    int N = w.size(0);
    auto out = torch::empty({M, N}, x.options());
    if (M == 0 || N == 0) return out;
    auto stream = at::cuda::getCurrentCUDAStream();
    const __nv_bfloat16* b_ptr = bias.has_value() ? reinterpret_cast<const __nv_bfloat16*>(bias.value().data_ptr()) : nullptr;
    const int num_n = (N + 15) / 16;
    if (num_n <= 16 && K >= 2048 && (K & 127) == 0 && g_dec_tc_sk.part != nullptr && g_dec_tc_sk.dev_id == x.get_device()) {
        const int sk = (K >= 4096) ? 8 : 4;
        sm89_bf16_decode_tc_splitk_kernel<<<dim3(num_n, sk), 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
            b_ptr,
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            g_dec_tc_sk.part, g_dec_tc_sk.counters,
            M, N, K, sk
        );
        return out;
    }
    sm89_bf16_decode_tc_kernel<<<num_n, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
        b_ptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        M, N, K
    );
    return out;
}

torch::Tensor bf16_decode_tc_gate_up_silu(torch::Tensor x, torch::Tensor w) {
    int M = x.size(0);
    int K = x.size(1);
    int I = w.size(0) >> 1;
    auto out = torch::empty({M, I}, x.options());
    if (M == 0 || I == 0) return out;
    auto stream = at::cuda::getCurrentCUDAStream();
    sm89_bf16_decode_tc_gate_up_silu_kernel<<<(I + 15) / 16, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        M, I, K
    );
    return out;
}

} // namespace sm89_p6_dec

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bf16_gemv_small_mn", &sm89_p6_dec::bf16_gemv_small_mn);
    m.def("init_decode_tc_scratch", &sm89_p6_dec::init_decode_tc_scratch);
    m.def("bf16_decode_tc", &sm89_p6_dec::bf16_decode_tc);
    m.def("bf16_decode_tc_gate_up_silu", &sm89_p6_dec::bf16_decode_tc_gate_up_silu);
    m.def("dflash_draft_splitkv_bf16", &sm89_p6_dec::dflash_draft_splitkv_bf16);
    m.def("moe_decode_p6", &sm89_p6_dec::moe_decode_p6);
    m.def("hc_mix_fp8_tc_small_m_v2", &sm89_p6_dec::hc_mix_fp8_tc_small_m_v2);
    m.def("silu_mul_quant_fp8_g128", &sm89_p6_dec::silu_mul_quant_fp8_g128);
}
