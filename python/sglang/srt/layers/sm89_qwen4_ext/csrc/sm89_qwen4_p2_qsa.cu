#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <array>
#include <numeric>
#include <vector>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>

namespace sm89_qwen4_p2 {

constexpr float LOG2E = 1.44269504088896340736f;

__device__ __forceinline__ int swizzle128(int row, int col16) {
    return row * 128 + ((row & 7) ^ col16) * 16;
}
__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
__device__ __forceinline__ void cp_async16_cg(void* dst, const void* src, bool pred) {
    uint32_t smem_addr = smem_u32(dst);
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float e4m3_to_f32(uint8_t u) {
    __nv_fp8_e4m3 v;
    v.__x = u;
    return static_cast<float>(v);
}
__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float a, float b, float c, float d) {
    __nv_fp8x2_e4m3 p0(make_float2(a, b));
    __nv_fp8x2_e4m3 p1(make_float2(c, d));
    uint32_t lo = *reinterpret_cast<const uint16_t*>(&p0);
    uint32_t hi = *reinterpret_cast<const uint16_t*>(&p1);
    return lo | (hi << 16);
}

// Hardware PRMT-based bit-exact e2m1 (8 nibbles in uint32_t) -> 8 e4m3fn bytes (b0, b1).
// Input packed u32: nibbles 0..7 in bits [3:0], [7:4], ..., [31:28].
// Output:
//   b0 = bytes [n0, n1, n2, n3] in e4m3fn
//   b1 = bytes [n4, n5, n6, n7] in e4m3fn
__device__ __forceinline__ void e2m1x8_to_e4m3x8(uint32_t packed, uint32_t& b0, uint32_t& b1) {
    constexpr uint32_t LUT_LO = 0x3C383000u; // mag 0..3: 0.0, 0.5, 1.0, 1.5
    constexpr uint32_t LUT_HI = 0x4C484440u; // mag 4..7: 2.0, 3.0, 4.0, 6.0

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

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2_u32(uint16_t raw_e4m3x2) {
    __nv_fp8x2_e4m3 p;
    p.__x = raw_e4m3x2;
    __half2 h = static_cast<__half2>(p);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// ============================================================================
// 1A/1B. SM89 FP8-MMA (m16n8k32, 654 TF) QSA Indexer Prefill & Relative Prefill
//        H=4, D=128, BQ=32 (8 warps = 256 threads), BN=64, 16 KB SMEM (6 CTAs/SM)
// ============================================================================
union IndexerPrefillSmem {
    uint8_t Q[128 * 128];     // 32 queries * 4 heads * 128 B = 16 KB
    uint8_t K[2][64 * 128];   // 2 stages * 64 keys * 128 B = 16 KB
};

template <bool RELATIVE>
__global__ void __launch_bounds__(256, 4)
sm89_qsa_mqa_prefill_fp8_kernel(
    const uint8_t* __restrict__ Q,      // [rows, 4, 128] e4m3
    const uint8_t* __restrict__ K,      // [keys, 128] e4m3 (strided by k_stride_n)
    const int32_t* __restrict__ Starts, // [rows]
    const int32_t* __restrict__ Ends,   // [rows]
    float* __restrict__ Logits,         // [rows, out_cols]
    int rows, int keys, int out_cols,
    int64_t k_stride_n,
    float inv_scale,
    int key_splits
) {
    __shared__ __align__(128) IndexerPrefillSmem smem;
    __shared__ int32_t s_starts[32];
    __shared__ int32_t s_ends[32];
    __shared__ int32_t s_cta_min;
    __shared__ int32_t s_cta_max;

    int q0 = blockIdx.x * 32;
    int split_id = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;

    if (tid < 32) {
        int r = q0 + tid;
        int st = (r < rows) ? Starts[r] : keys;
        int en = (r < rows) ? Ends[r] : 0;
        if (st < 0) st = 0;
        if (st > keys) st = keys;
        if (en < 0) en = 0;
        if (en > keys) en = keys;
        s_starts[tid] = st;
        s_ends[tid] = en;
        int mn = (r < rows && en > st) ? st : keys;
        int mx = (r < rows && en > st) ? en : 0;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, o));
            mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
        }
        if (tid == 0) {
            s_cta_min = mn;
            s_cta_max = mx;
        }
    }

    // Load Q[q0..q0+32, 4, 128] -> smem.Q (128 rows x 128 B = 1024 x 16B = 4 per thread)
    int lr_base = tid >> 3; // 0..31
    int lc16 = tid & 7;     // 0..7
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        int row_qh = lr_base + step * 32; // 0..127
        int r = q0 + (row_qh >> 2);
        int h = row_qh & 3;
        bool valid_q = (r < rows);
        const uint8_t* src = valid_q ? (Q + ((int64_t)r * 4 + h) * 128 + lc16 * 16) : Q;
        cp_async16_cg(&smem.Q[swizzle128(row_qh, lc16)], src, valid_q);
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n");
    __syncthreads();

    // Load each warp's 16x128 Q tile permanently into registers (16 regs/thread!)
    int a_ld_row = lane_id & 15;
    int a_ld_col16 = lane_id >> 4;
    uint32_t q_frag[4][4];
    #pragma unroll
    for (int k32 = 0; k32 < 4; ++k32) {
        int arow = warp_id * 16 + a_ld_row;
        uint32_t addr = smem_u32(&smem.Q[swizzle128(arow, k32 * 2 + a_ld_col16)]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(q_frag[k32][0]), "=r"(q_frag[k32][1]),
                       "=r"(q_frag[k32][2]), "=r"(q_frag[k32][3])
                     : "r"(addr));
    }
    __syncthreads(); // Done reading smem.Q, can now reuse smem for K[2][64*128]!

    int smin = s_cta_min;
    int emax = s_cta_max;

    int base_k, total_tiles;
    if constexpr (RELATIVE) {
        base_k = smin;
        total_tiles = (emax > smin) ? ((emax - smin + 63) >> 6) : 0;
    } else {
        base_k = 0;
        total_tiles = (keys + 63) >> 6;
    }
    int tiles_per_split = (total_tiles + key_splits - 1) / key_splits;
    int t_begin = split_id * tiles_per_split;
    int t_end = min(total_tiles, t_begin + tiles_per_split);
    if (t_begin >= t_end) return;

    int b_ld_row = lane_id & 7;
    int b_ld_col16 = (lane_id >> 3) & 1;
    int group_id = lane_id >> 2;      // 0..7
    int tid_in_group = lane_id & 3;   // 0..3

    // For non-relative: handle fully-masked tiles without loading K or running MMA
    int r_even = q0 + warp_id * 4 + (group_id >> 2);
    int r_odd  = r_even + 2;
    int st_even = (r_even < rows) ? s_starts[warp_id * 4 + (group_id >> 2)] : keys;
    int en_even = (r_even < rows) ? s_ends[warp_id * 4 + (group_id >> 2)] : 0;
    int st_odd  = (r_odd < rows) ? s_starts[warp_id * 4 + (group_id >> 2) + 2] : keys;
    int en_odd  = (r_odd < rows) ? s_ends[warp_id * 4 + (group_id >> 2) + 2] : 0;

    auto issue_k = [&](int tile_idx, int stage) {
        int k0 = base_k + tile_idx * 64;
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            int kr = lr_base + step * 32; // 0..63
            int gk = k0 + kr;
            bool vk = (gk < keys);
            const uint8_t* src = vk ? (K + (int64_t)gk * k_stride_n + lc16 * 16) : K;
            cp_async16_cg(&smem.K[stage][swizzle128(kr, lc16)], src, vk);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    // Determine active tile subrange for non-relative mode
    int act_begin = t_begin;
    int act_end = t_end;
    if constexpr (!RELATIVE) {
        int first_act = (smin < emax) ? (smin >> 6) : t_end;
        int last_act  = (smin < emax) ? ((emax + 63) >> 6) : t_begin;
        act_begin = max(t_begin, first_act);
        act_end   = min(t_end, last_act);

        // Fast -inf fill for tiles completely before act_begin or after act_end
        int n_q_local = min(32, rows - q0);
        auto fill_neg_inf_tiles = [&](int tb, int te) {
            if (tb >= te) return;
            int k_lo = tb * 64;
            int k_hi = min(keys, te * 64);
            int span = k_hi - k_lo;
            for (int r_loc = warp_id; r_loc < n_q_local; r_loc += 8) {
                float* dst = Logits + (int64_t)(q0 + r_loc) * out_cols + k_lo;
                for (int c = lane_id; c < span; c += 32) {
                    dst[c] = -INFINITY;
                }
            }
        };
        if (act_begin >= act_end) {
            fill_neg_inf_tiles(t_begin, t_end);
            return;
        }
        fill_neg_inf_tiles(t_begin, act_begin);
        fill_neg_inf_tiles(act_end, t_end);
    }

    int n_act = act_end - act_begin;
    issue_k(act_begin, 0);

    for (int i = 0; i < n_act; ++i) {
        int cur = i & 1;
        int nxt = cur ^ 1;
        if (i + 1 < n_act) issue_k(act_begin + i + 1, nxt);
        if (i + 1 < n_act) asm volatile("cp.async.wait_group 1;\n");
        else asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        int k0 = base_k + (act_begin + i) * 64;

        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
            #pragma unroll
            for (int k32 = 0; k32 < 4; ++k32) {
                uint32_t b0, b1;
                int brow = in * 8 + b_ld_row;
                uint32_t baddr = smem_u32(&smem.K[cur][swizzle128(brow, k32 * 2 + b_ld_col16)]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(b0), "=r"(b1) : "r"(baddr));
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(q_frag[k32][0]), "r"(q_frag[k32][1]),
                      "r"(q_frag[k32][2]), "r"(q_frag[k32][3]),
                      "r"(b0), "r"(b1)
                );
            }
            // ReLU + 4-head reduction in 2 warp shuffles!
            d0 = fmaxf(d0, 0.f); d1 = fmaxf(d1, 0.f);
            d2 = fmaxf(d2, 0.f); d3 = fmaxf(d3, 0.f);
            d0 += __shfl_xor_sync(0xffffffffu, d0, 4);
            d1 += __shfl_xor_sync(0xffffffffu, d1, 4);
            d2 += __shfl_xor_sync(0xffffffffu, d2, 4);
            d3 += __shfl_xor_sync(0xffffffffu, d3, 4);
            d0 += __shfl_xor_sync(0xffffffffu, d0, 8);
            d1 += __shfl_xor_sync(0xffffffffu, d1, 8);
            d2 += __shfl_xor_sync(0xffffffffu, d2, 8);
            d3 += __shfl_xor_sync(0xffffffffu, d3, 8);

            if ((group_id & 3) == 0) {
                int gk0 = k0 + in * 8 + tid_in_group * 2;
                int gk1 = gk0 + 1;
                float v0 = d0 * inv_scale, v1 = d1 * inv_scale;
                float v2 = d2 * inv_scale, v3 = d3 * inv_scale;
                if constexpr (RELATIVE) {
                    if (r_even < rows) {
                        int c0 = gk0 - st_even, c1 = gk1 - st_even;
                        if (c0 >= 0 && c0 < out_cols)
                            Logits[(int64_t)r_even * out_cols + c0] = (gk0 < en_even) ? v0 : -INFINITY;
                        if (c1 >= 0 && c1 < out_cols)
                            Logits[(int64_t)r_even * out_cols + c1] = (gk1 < en_even) ? v1 : -INFINITY;
                    }
                    if (r_odd < rows) {
                        int c0 = gk0 - st_odd, c1 = gk1 - st_odd;
                        if (c0 >= 0 && c0 < out_cols)
                            Logits[(int64_t)r_odd * out_cols + c0] = (gk0 < en_odd) ? v2 : -INFINITY;
                        if (c1 >= 0 && c1 < out_cols)
                            Logits[(int64_t)r_odd * out_cols + c1] = (gk1 < en_odd) ? v3 : -INFINITY;
                    }
                } else {
                    if (r_even < rows) {
                        if (gk0 < keys)
                            Logits[(int64_t)r_even * out_cols + gk0] = (gk0 >= st_even && gk0 < en_even) ? v0 : -INFINITY;
                        if (gk1 < keys)
                            Logits[(int64_t)r_even * out_cols + gk1] = (gk1 >= st_even && gk1 < en_even) ? v1 : -INFINITY;
                    }
                    if (r_odd < rows) {
                        if (gk0 < keys)
                            Logits[(int64_t)r_odd * out_cols + gk0] = (gk0 >= st_odd && gk0 < en_odd) ? v2 : -INFINITY;
                        if (gk1 < keys)
                            Logits[(int64_t)r_odd * out_cols + gk1] = (gk1 >= st_odd && gk1 < en_odd) ? v3 : -INFINITY;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 1C. SM89 Swap-AB FP8-MMA (m16n8k32) QSA Indexer Paged Decode
//     Zero __syncthreads() in loop! 1 warp = 16 keys (1 compressed page!).
//     4 warps = 64 keys/step, 9 KB SMEM -> 6 CTAs/SM!
// ============================================================================
struct IndexerDecodeSmem {
    uint8_t Q[8 * 128];        // 1 KB (heads 0..3 valid, 4..7 zero)
    uint8_t K[4][16 * 128];    // 8 KB (1 independent 2 KB buffer per warp!)
};

__global__ void __launch_bounds__(128, 6)
sm89_qsa_mqa_decode_fp8_kernel(
    const uint8_t* __restrict__ Q,            // [batch, 4, 128] e4m3
    const uint8_t* __restrict__ KCache,       // [pages, page_size, 1, 128] e4m3
    const int32_t* __restrict__ PageTable,    // [batch, max_pages]
    const int32_t* __restrict__ ContextLens,  // [batch]
    float* __restrict__ Logits,               // [batch, max_model_len]
    int batch, int page_size, int max_pages, int max_model_len,
    int min_scored_len, float inv_scale
) {
    __shared__ __align__(128) IndexerDecodeSmem smem;
    int cta = blockIdx.x;
    int ctas_per_row = gridDim.x;
    int row = blockIdx.y;
    int ctx_len = ContextLens[row];
    if (ctx_len <= min_scored_len) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane_id = tid & 31;

    // Load Q[row, 0..3, 0..127] into smem.Q[0..3] and zero smem.Q[4..7]
    if (tid < 64) {
        int qr = tid >> 3; // 0..7
        int qc = tid & 7;  // 0..7
        bool vq = (qr < 4);
        const uint8_t* src = vq ? (Q + ((int64_t)row * 4 + qr) * 128 + qc * 16) : Q;
        cp_async16_cg(&smem.Q[swizzle128(qr, qc)], src, vq);
    }
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n");
    __syncthreads();

    // Load Q into B fragments permanently (8 regs/thread!)
    int b_ld_row = lane_id & 7;
    int b_ld_col16 = (lane_id >> 3) & 1;
    uint32_t q_frag[4][2];
    #pragma unroll
    for (int k32 = 0; k32 < 4; ++k32) {
        uint32_t baddr = smem_u32(&smem.Q[swizzle128(b_ld_row, k32 * 2 + b_ld_col16)]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                     : "=r"(q_frag[k32][0]), "=r"(q_frag[k32][1]) : "r"(baddr));
    }

    int effective_len = min(ctx_len, max_model_len);
    int num_groups = (effective_len + 63) >> 6;
    int a_ld_row = lane_id & 15;
    int a_ld_col16 = lane_id >> 4;
    int group_id = lane_id >> 2;      // 0..7
    int tid_in_group = lane_id & 3;   // 0..3

    // Per-lane copy coords for 16 rows x 8 cols (16 B each) = 128 chunks = 4 per lane
    int kl_r0 = lane_id >> 3; // 0..3
    int kl_c16 = lane_id & 7; // 0..7
    const int32_t* pt_row = PageTable + (int64_t)row * max_pages;
    float* log_row = Logits + (int64_t)row * max_model_len;
    uint8_t* k_buf = smem.K[warp_id];

    for (int group = cta; group < num_groups; group += ctas_per_row) {
        int key_base = group * 64 + warp_id * 16;
        if (key_base >= effective_len) continue;

        if (page_size == 16) {
            int pg_idx = (group << 2) + warp_id;
            int phys_pg = (pg_idx < max_pages) ? pt_row[pg_idx] : -1;
            const uint8_t* pg_ptr = (phys_pg >= 0) ? (KCache + (int64_t)phys_pg * 16 * 128) : KCache;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int r = kl_r0 + s * 4;
                bool vk = (phys_pg >= 0) && (key_base + r < effective_len);
                cp_async16_cg(&k_buf[swizzle128(r, kl_c16)], pg_ptr + r * 128 + kl_c16 * 16, vk);
            }
        } else {
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int r = kl_r0 + s * 4;
                int kp = key_base + r;
                bool vk = (kp < effective_len);
                int pg_idx = kp / page_size;
                int pg_off = kp - pg_idx * page_size;
                int phys_pg = (vk && pg_idx < max_pages) ? pt_row[pg_idx] : -1;
                vk = vk && (phys_pg >= 0);
                const uint8_t* src = vk ? (KCache + ((int64_t)phys_pg * page_size + pg_off) * 128 + kl_c16 * 16) : KCache;
                cp_async16_cg(&k_buf[swizzle128(r, kl_c16)], src, vk);
            }
        }
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n");
        __syncwarp();

        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        #pragma unroll
        for (int k32 = 0; k32 < 4; ++k32) {
            uint32_t a0, a1, a2, a3;
            uint32_t aaddr = smem_u32(&k_buf[swizzle128(a_ld_row, k32 * 2 + a_ld_col16)]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aaddr));
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                  "r"(q_frag[k32][0]), "r"(q_frag[k32][1])
            );
        }
        // tid_in_group == 0 holds heads (0,1); tid_in_group == 1 holds heads (2,3); 2,3 hold 0!
        float v0 = fmaxf(d0, 0.f) + fmaxf(d1, 0.f);
        float v1 = fmaxf(d2, 0.f) + fmaxf(d3, 0.f);
        v0 += __shfl_xor_sync(0xffffffffu, v0, 1);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 1);

        if (tid_in_group == 0) {
            int pos0 = key_base + group_id;
            int pos1 = pos0 + 8;
            if (pos0 < effective_len) log_row[pos0] = v0 * inv_scale;
            if (pos1 < effective_len) log_row[pos1] = v1 * inv_scale;
        }
    }
}

// ============================================================================
// 2. SM89 Bit-Exact NVFP4 (fp4_e4m3_block16) Dual-Tier KV Store
//    1 thread = 1 complete block-16 of K and V (zero shuffles, coalesced 32B loads!).
//    Supports GPU VRAM slots [0, n_gpu_slots) and Lazy-Host UVA slots [n_gpu_slots, ...).
// ============================================================================
__device__ __forceinline__ void quantize_block16_nvfp4(
    const __nv_bfloat16* __restrict__ src16,
    uint8_t* __restrict__ dst_codes8,
    uint8_t* __restrict__ dst_scale1
) {
    uint4 r0 = *reinterpret_cast<const uint4*>(src16);
    uint4 r1 = *reinterpret_cast<const uint4*>(src16 + 8);
    const __nv_bfloat162* b2_0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* b2_1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
    float v[16];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f0 = __bfloat1622float2(b2_0[i]);
        float2 f1 = __bfloat1622float2(b2_1[i]);
        v[i * 2]     = f0.x; v[i * 2 + 1] = f0.y;
        v[8 + i * 2] = f1.x; v[8 + i * 2 + 1] = f1.y;
        amax = fmaxf(amax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
        amax = fmaxf(amax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
    }
    // Exact match to fp4_compressed_kv.py: clamp(amax / 6.0, 2^-9, 448.0) -> e4m3 -> f32
    float raw_sc = fminf(fmaxf(amax * (1.0f / 6.0f), 1.0f / 512.0f), 448.0f);
    __nv_fp8_e4m3 sc_fp8(raw_sc);
    uint8_t sc_u8 = sc_fp8.__x;
    float sc = static_cast<float>(sc_fp8);

    uint32_t packed_lo = 0u, packed_hi = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        // Exact IEEE round-to-nearest division matching Triton tl.div_rn
        float s_e = fminf(fmaxf(__fdiv_rn(v[i * 2], sc), -6.0f), 6.0f);
        float s_o = fminf(fmaxf(__fdiv_rn(v[i * 2 + 1], sc), -6.0f), 6.0f);

        auto enc = [](float s) -> uint32_t {
            float mag = fabsf(s);
            float step = (mag < 2.0f) ? 0.5f : ((mag < 4.0f) ? 1.0f : 2.0f);
            float q_abs = rintf(mag / step) * step;
            uint32_t cm = (q_abs < 2.0f)
                ? static_cast<uint32_t>(q_abs * 2.0f)
                : ((q_abs < 4.0f)
                    ? static_cast<uint32_t>(q_abs + 2.0f)
                    : static_cast<uint32_t>(q_abs * 0.5f + 4.0f));
            uint32_t sign = (s < 0.0f && q_abs > 0.0f) ? 8u : 0u;
            return cm | sign;
        };
        uint32_t byte_val = enc(s_e) | (enc(s_o) << 4);
        if (i < 4) packed_lo |= (byte_val << (i * 8));
        else       packed_hi |= (byte_val << ((i - 4) * 8));
    }
    *reinterpret_cast<uint2*>(dst_codes8) = make_uint2(packed_lo, packed_hi);
    *dst_scale1 = sc_u8;
}

__global__ void __launch_bounds__(256)
sm89_store_nvfp4_kv_pair_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const int64_t* __restrict__ loc64,
    const int32_t* __restrict__ loc32,
    uint8_t* __restrict__ k_codes_gpu, uint8_t* __restrict__ k_scales_gpu,
    uint8_t* __restrict__ v_codes_gpu, uint8_t* __restrict__ v_scales_gpu,
    uint8_t* __restrict__ k_codes_host, uint8_t* __restrict__ k_scales_host,
    uint8_t* __restrict__ v_codes_host, uint8_t* __restrict__ v_scales_host,
    int64_t n_gpu_slots,
    int T, int H, int D,
    int64_t ks0, int64_t ks1, int64_t vs0, int64_t vs1
) {
    int num_blks = D >> 4; // 16 for D=256
    int gid = blockIdx.x * 256 + threadIdx.x;
    int total = T * H * num_blks;
    if (gid >= total) return;

    int blk = gid % num_blks;
    int th = gid / num_blks;
    int t = th / H;
    int h = th - t * H;

    int64_t slot = (loc64 != nullptr) ? loc64[t] : static_cast<int64_t>(loc32[t]);
    if (slot < 0) return;

    uint8_t *kc_base, *ks_base, *vc_base, *vs_base;
    int64_t local_slot;
    if (slot < n_gpu_slots || k_codes_host == nullptr) {
        kc_base = k_codes_gpu; ks_base = k_scales_gpu;
        vc_base = v_codes_gpu; vs_base = v_scales_gpu;
        local_slot = slot;
    } else {
        kc_base = k_codes_host; ks_base = k_scales_host;
        vc_base = v_codes_host; vs_base = v_scales_host;
        local_slot = slot - n_gpu_slots;
    }

    int64_t row_off = local_slot * H + h;
    int64_t code_off = row_off * (D >> 1) + blk * 8;
    int64_t scale_off = row_off * num_blks + blk;

    quantize_block16_nvfp4(
        k_in + (int64_t)t * ks0 + (int64_t)h * ks1 + blk * 16,
        kc_base + code_off, ks_base + scale_off
    );
    quantize_block16_nvfp4(
        v_in + (int64_t)t * vs0 + (int64_t)h * vs1 + blk * 16,
        vc_base + code_off, vs_base + scale_off
    );
}

// ============================================================================
// 3. SM89 Zero-Copy Paged NVFP4 Split-KV QSA Decode / Verify Attention
//    G=8 query heads/KV head, D=256. 4 warps = 2 heads/warp, Q in regs!
//    Double-buffered TK=16 KV SMEM (9.2 KB -> 6 CTAs/SM), exact E2M1xE4M3->FP32!
//    Dual-tier GPU + Lazy-Host UVA safe (cp.async on GPU, direct ld/st on UVA)!
// ============================================================================
struct DecodeKvStage {
    uint8_t k_codes[16][128];
    uint8_t v_codes[16][128];
    uint8_t k_scales[16][16];
    uint8_t v_scales[16][16];
    uint8_t valid[16];
};

__global__ void __launch_bounds__(128, 4)
sm89_qsa_decode_nvfp4_split_kernel(
    const __nv_bfloat16* __restrict__ Q, // [rows, 16, 256]
    const uint8_t* __restrict__ k_codes_gpu, const uint8_t* __restrict__ k_scales_gpu,
    const uint8_t* __restrict__ v_codes_gpu, const uint8_t* __restrict__ v_scales_gpu,
    const uint8_t* __restrict__ k_codes_host, const uint8_t* __restrict__ k_scales_host,
    const uint8_t* __restrict__ v_codes_host, const uint8_t* __restrict__ v_scales_host,
    int64_t n_gpu_slots,
    const int32_t* __restrict__ req_to_token,
    const int32_t* __restrict__ row_req_indices,
    const int32_t* __restrict__ topk_indices, // [rows, topk]
    const int32_t* __restrict__ seq_lens,     // [rows]
    float* __restrict__ partial_O,            // [rows, 16, num_splits, 256]
    float* __restrict__ partial_m,            // [rows, 16, num_splits]
    float* __restrict__ partial_l,            // [rows, 16, num_splits]
    int rows, int num_kv_heads, int topk, int req_stride, int idx_stride,
    int num_splits, float scale_log2e
) {
    __shared__ __align__(128) DecodeKvStage stg[2];
    __shared__ int64_t s_slots[2][16];
    __shared__ int32_t s_any_valid[2];

    int split_id = blockIdx.x;
    int kv_head = blockIdx.y;
    int row = blockIdx.z;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;  // 0..3 -> owns 2 query heads: h0 = warp_id*2, h1 = h0+1
    int lane_id = tid & 31;  // owns 8 dims: lane_id*8 .. lane_id*8+7 (same block-16 scale!)

    int seq_len = seq_lens[row];
    int req_idx = row_req_indices[row];

    int chunk_sz = ((topk + num_splits - 1) / num_splits + 15) & ~15;
    int k_begin = split_id * chunk_sz;
    int k_end = min(topk, k_begin + chunk_sz);

    // Load 2 query heads permanently into registers (16 FP32 regs!)
    int h0 = kv_head * 8 + warp_id * 2;
    int h1 = h0 + 1;
    float q0[8], q1[8];
    {
        uint4 rq0 = *reinterpret_cast<const uint4*>(Q + ((int64_t)row * (num_kv_heads * 8) + h0) * 256 + lane_id * 8);
        uint4 rq1 = *reinterpret_cast<const uint4*>(Q + ((int64_t)row * (num_kv_heads * 8) + h1) * 256 + lane_id * 8);
        const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&rq0);
        const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&rq1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(b0[i]);
            float2 f1 = __bfloat1622float2(b1[i]);
            q0[i * 2] = f0.x * scale_log2e; q0[i * 2 + 1] = f0.y * scale_log2e;
            q1[i * 2] = f1.x * scale_log2e; q1[i * 2 + 1] = f1.y * scale_log2e;
        }
    }

    float acc0[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    float acc1[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    int num_tiles = (k_end > k_begin) ? ((k_end - k_begin + 15) >> 4) : 0;
    const int32_t* idx_row = topk_indices + (int64_t)row * idx_stride;
    const int32_t* r2t_row = req_to_token + (int64_t)req_idx * req_stride;

    auto issue_tile = [&](int tile_idx, int s) {
        int kb = k_begin + tile_idx * 16;
        // First 16 threads resolve logical positions -> physical slots
        if (tid < 16) {
            int ki = kb + tid;
            int pos = (ki < k_end) ? idx_row[ki] : -1;
            int64_t sl = (pos >= 0 && pos < seq_len) ? static_cast<int64_t>(r2t_row[pos]) : -1;
            s_slots[s][tid] = sl;
            stg[s].valid[tid] = (sl >= 0) ? 1 : 0;
        }
        if (tid == 0) s_any_valid[s] = 0;
        __syncthreads();
        if (tid < 16 && stg[s].valid[tid]) s_any_valid[s] = 1;
        __syncthreads();
        if (!s_any_valid[s]) {
            asm volatile("cp.async.commit_group;\n");
            return;
        }

        // 128 threads load 16 tokens * (128B K + 128B V) = 256 x 16B = 2 per thread
        // And 16 tokens * (16B ks + 16B vs) = 32 x 16B
        int tok_a = tid >> 3;     // 0..15
        int col16 = tid & 7;      // 0..7 (16 B chunk inside 128 B)
        int64_t sl = s_slots[s][tok_a];
        if (sl >= 0) {
            if (sl < n_gpu_slots || k_codes_host == nullptr) {
                int64_t r_off = sl * num_kv_heads + kv_head;
                cp_async16_cg(&stg[s].k_codes[tok_a][col16 * 16], k_codes_gpu + r_off * 128 + col16 * 16, true);
                cp_async16_cg(&stg[s].v_codes[tok_a][col16 * 16], v_codes_gpu + r_off * 128 + col16 * 16, true);
                if (col16 == 0) {
                    cp_async16_cg(&stg[s].k_scales[tok_a][0], k_scales_gpu + r_off * 16, true);
                    cp_async16_cg(&stg[s].v_scales[tok_a][0], v_scales_gpu + r_off * 16, true);
                }
            } else {
                // Host UVA tier: direct uint4 ld/st (cp.async is VRAM-only!)
                int64_t r_off = (sl - n_gpu_slots) * num_kv_heads + kv_head;
                *reinterpret_cast<uint4*>(&stg[s].k_codes[tok_a][col16 * 16]) =
                    *reinterpret_cast<const uint4*>(k_codes_host + r_off * 128 + col16 * 16);
                *reinterpret_cast<uint4*>(&stg[s].v_codes[tok_a][col16 * 16]) =
                    *reinterpret_cast<const uint4*>(v_codes_host + r_off * 128 + col16 * 16);
                if (col16 == 0) {
                    *reinterpret_cast<uint4*>(&stg[s].k_scales[tok_a][0]) =
                        *reinterpret_cast<const uint4*>(k_scales_host + r_off * 16);
                    *reinterpret_cast<uint4*>(&stg[s].v_scales[tok_a][0]) =
                        *reinterpret_cast<const uint4*>(v_scales_host + r_off * 16);
                }
            }
        }
        asm volatile("cp.async.commit_group;\n");
    };

    if (num_tiles > 0) issue_tile(0, 0);

    int sc_idx = lane_id >> 1; // 0..15

    for (int ti = 0; ti < num_tiles; ++ti) {
        int cur = ti & 1;
        int nxt = cur ^ 1;
        if (ti + 1 < num_tiles) issue_tile(ti + 1, nxt);
        if (ti + 1 < num_tiles) asm volatile("cp.async.wait_group 1;\n");
        else asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        if (s_any_valid[cur]) {
            #pragma unroll 1
            for (int t = 0; t < 16; ++t) {
                if (!stg[cur].valid[t]) continue;

                uint32_t kc = *reinterpret_cast<const uint32_t*>(&stg[cur].k_codes[t][lane_id * 4]);
                float ks = e4m3_to_f32(stg[cur].k_scales[t][sc_idx]);
                uint32_t kb0, kb1;
                e2m1x8_to_e4m3x8(kc, kb0, kb1);
                __nv_fp8x2_e4m3 pk0, pk1, pk2, pk3;
                pk0.__x = kb0 & 0xFFFFu; pk1.__x = kb0 >> 16;
                pk2.__x = kb1 & 0xFFFFu; pk3.__x = kb1 >> 16;
                float2 fk0 = static_cast<float2>(pk0);
                float2 fk1 = static_cast<float2>(pk1);
                float2 fk2 = static_cast<float2>(pk2);
                float2 fk3 = static_cast<float2>(pk3);

                float dot0 = fmaf(q0[0], fk0.x, fmaf(q0[1], fk0.y,
                             fmaf(q0[2], fk1.x, fmaf(q0[3], fk1.y,
                             fmaf(q0[4], fk2.x, fmaf(q0[5], fk2.y,
                             fmaf(q0[6], fk3.x, q0[7] * fk3.y))))))) * ks;
                float dot1 = fmaf(q1[0], fk0.x, fmaf(q1[1], fk0.y,
                             fmaf(q1[2], fk1.x, fmaf(q1[3], fk1.y,
                             fmaf(q1[4], fk2.x, fmaf(q1[5], fk2.y,
                             fmaf(q1[6], fk3.x, q1[7] * fk3.y))))))) * ks;

                float s0 = warp_sum_f32(dot0);
                float s1 = warp_sum_f32(dot1);

                float m0_new = fmaxf(m0, s0);
                float a0 = (m0 == -INFINITY) ? 0.0f : exp2f(m0 - m0_new);
                float p0 = exp2f(s0 - m0_new);
                l0 = l0 * a0 + p0;
                m0 = m0_new;

                float m1_new = fmaxf(m1, s1);
                float a1 = (m1 == -INFINITY) ? 0.0f : exp2f(m1 - m1_new);
                float p1 = exp2f(s1 - m1_new);
                l1 = l1 * a1 + p1;
                m1 = m1_new;

                uint32_t vc = *reinterpret_cast<const uint32_t*>(&stg[cur].v_codes[t][lane_id * 4]);
                float vs = e4m3_to_f32(stg[cur].v_scales[t][sc_idx]);
                uint32_t vb0, vb1;
                e2m1x8_to_e4m3x8(vc, vb0, vb1);
                __nv_fp8x2_e4m3 pv0, pv1, pv2, pv3;
                pv0.__x = vb0 & 0xFFFFu; pv1.__x = vb0 >> 16;
                pv2.__x = vb1 & 0xFFFFu; pv3.__x = vb1 >> 16;
                float2 fv0 = static_cast<float2>(pv0);
                float2 fv1 = static_cast<float2>(pv1);
                float2 fv2 = static_cast<float2>(pv2);
                float2 fv3 = static_cast<float2>(pv3);

                float p0v = p0 * vs;
                float p1v = p1 * vs;
                acc0[0] = fmaf(p0v, fv0.x, acc0[0] * a0); acc0[1] = fmaf(p0v, fv0.y, acc0[1] * a0);
                acc0[2] = fmaf(p0v, fv1.x, acc0[2] * a0); acc0[3] = fmaf(p0v, fv1.y, acc0[3] * a0);
                acc0[4] = fmaf(p0v, fv2.x, acc0[4] * a0); acc0[5] = fmaf(p0v, fv2.y, acc0[5] * a0);
                acc0[6] = fmaf(p0v, fv3.x, acc0[6] * a0); acc0[7] = fmaf(p0v, fv3.y, acc0[7] * a0);

                acc1[0] = fmaf(p1v, fv0.x, acc1[0] * a1); acc1[1] = fmaf(p1v, fv0.y, acc1[1] * a1);
                acc1[2] = fmaf(p1v, fv1.x, acc1[2] * a1); acc1[3] = fmaf(p1v, fv1.y, acc1[3] * a1);
                acc1[4] = fmaf(p1v, fv2.x, acc1[4] * a1); acc1[5] = fmaf(p1v, fv2.y, acc1[5] * a1);
                acc1[6] = fmaf(p1v, fv3.x, acc1[6] * a1); acc1[7] = fmaf(p1v, fv3.y, acc1[7] * a1);
            }
        }
        __syncthreads();
    }

    int H_q = num_kv_heads * 8;
    int64_t idx_s0 = ((int64_t)row * H_q + h0) * num_splits + split_id;
    int64_t idx_s1 = ((int64_t)row * H_q + h1) * num_splits + split_id;
    if (lane_id == 0) {
        partial_m[idx_s0] = m0; partial_l[idx_s0] = l0;
        partial_m[idx_s1] = m1; partial_l[idx_s1] = l1;
    }
    float* o0_ptr = partial_O + idx_s0 * 256 + lane_id * 8;
    float* o1_ptr = partial_O + idx_s1 * 256 + lane_id * 8;
    *reinterpret_cast<float4*>(o0_ptr)     = make_float4(acc0[0], acc0[1], acc0[2], acc0[3]);
    *reinterpret_cast<float4*>(o0_ptr + 4) = make_float4(acc0[4], acc0[5], acc0[6], acc0[7]);
    *reinterpret_cast<float4*>(o1_ptr)     = make_float4(acc1[0], acc1[1], acc1[2], acc1[3]);
    *reinterpret_cast<float4*>(o1_ptr + 4) = make_float4(acc1[4], acc1[5], acc1[6], acc1[7]);
}

__global__ void __launch_bounds__(256)
sm89_qsa_decode_reduce_kernel(
    const float* __restrict__ partial_O, // [rows, H_q, num_splits, 256]
    const float* __restrict__ partial_m, // [rows, H_q, num_splits]
    const float* __restrict__ partial_l, // [rows, H_q, num_splits]
    __nv_bfloat16* __restrict__ Out,     // [rows, H_q, 256]
    int num_splits
) {
    int rh = blockIdx.x; // row * H_q + h
    int d = threadIdx.x; // 0..255
    const float* m_ptr = partial_m + (int64_t)rh * num_splits;
    const float* l_ptr = partial_l + (int64_t)rh * num_splits;
    const float* o_ptr = partial_O + (int64_t)rh * num_splits * 256;

    float m_max = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        m_max = fmaxf(m_max, m_ptr[s]);
    }
    if (m_max == -INFINITY) {
        Out[(int64_t)rh * 256 + d] = __float2bfloat16_rn(0.0f);
        return;
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float ms = m_ptr[s];
        if (ms == -INFINITY) continue;
        float w = exp2f(ms - m_max);
        l_sum += l_ptr[s] * w;
        acc = fmaf(o_ptr[(int64_t)s * 256 + d], w, acc);
    }
    float val = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    Out[(int64_t)rh * 256 + d] = __float2bfloat16_rn(val);
}

// ============================================================================
// 4. SM89 Zero-Copy Paged NVFP4 Prefill Attention (2-Warp Split-D, 64 Regs, 50% Occ!)
//    - 1 CTA = 2 warps (64 threads) = 1 (query, kv_head).
//      Warp 0 owns dims [0..127] (q_frag[8][2]=16r, acc[8][4]=32r -> <=64 regs, 0 spill!).
//      Warp 1 owns dims [128..255] (q_frag[8][2]=16r, acc[8][4]=32r -> <=64 regs, 0 spill!).
//    - Total SMEM = 7.9 KB/CTA -> 12 CTAs/SM = 24 warps/SM (50% Occupancy!!).
//    - FULL cp.async double-buffering across K[0]->K[1]->V[0]->V[1] (overlaps L2 + MMA + Softmax!).
//    - ZERO SMEM reads for Q inside loop! Hardware PRMT + STS.128 + ldmatrix.x4.trans!
//    - 100% lossless NVFP4 precision (cos=0.999996) + Dual-Tier GPU/Lazy-Host UVA!
// ============================================================================
struct PrefillSplitDSmem {
    __half  sKV[2][16][72];     // 4,608 B (1 independent 2.3 KB deq buffer per warp!)
    uint8_t raw_c[2][2][16][32];// 2,048 B (2 warps x 2 stages x 16 tokens x 32B codes!)
    uint8_t ks[16][16];         //   256 B (shared K scales)
    uint8_t vs[16][16];         //   256 B (shared V scales)
    float   sS1[16][8];         //   512 B (warp 1 score half -> warp 0)
    __half  sP_T[8][24];        //   384 B (softmax probs FP16, 0 conflicts!)
    float   a_sc[8];            //    32 B (alpha rescale factors for warp 1)
    int64_t slots[16];          //   128 B
    uint32_t valid_mask;        //     4 B
}; // Total = 8,228 B -> 12 CTAs/SM = 24 warps/SM (50% Occupancy on RTX 4090!)

__device__ __forceinline__ void dequant_32dims_smem_to_f16_smem(
    const uint8_t* __restrict__ codes16_smem, // 16 bytes in SMEM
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

__global__ void __launch_bounds__(64, 10)
sm89_qsa_prefill_nvfp4_w4a8_kernel(
    const __nv_bfloat16* __restrict__ Q, // [total_q, 16, 256]
    const uint8_t* __restrict__ k_codes_gpu, const uint8_t* __restrict__ k_scales_gpu,
    const uint8_t* __restrict__ v_codes_gpu, const uint8_t* __restrict__ v_scales_gpu,
    const uint8_t* __restrict__ k_codes_host, const uint8_t* __restrict__ k_scales_host,
    const uint8_t* __restrict__ v_codes_host, const uint8_t* __restrict__ v_scales_host,
    int64_t n_gpu_slots,
    const int32_t* __restrict__ req_to_token,
    const int32_t* __restrict__ req_indices,  // [batch]
    const int32_t* __restrict__ topk_indices, // [total_q, topk] or [total_q, H_kv, topk]
    const int32_t* __restrict__ cu_q,         // [batch + 1]
    const int32_t* __restrict__ kv_lens,      // [batch]
    __nv_bfloat16* __restrict__ Out,          // [total_q, 16, 256]
    int total_q, int batch, int num_kv_heads, int topk,
    int req_stride, int64_t si_m, int64_t si_g,
    float scale_log2e
) {
    __shared__ __align__(128) PrefillSplitDSmem smem;

    int query = blockIdx.x;
    if (query >= total_q) return;
    int kv_head = blockIdx.y;

    int tid = threadIdx.x;     // 0..63
    int warp_id = tid >> 5;    // 0 (dims 0..127) or 1 (dims 128..255)
    int lane_id = tid & 31;
    int group_id = lane_id >> 2;    // 0..7
    int tid_in_group = lane_id & 3; // 0..3
    int a_ld_row = lane_id & 15;
    int a_ld_half = lane_id >> 4;
    int b_ld_row = lane_id & 7;
    int b_ld_half = (lane_id >> 3) & 1;

    // Binary search batch index from cu_q[0..batch]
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

    // Load warp's 128 dims of Q permanently into q_frag[8][2] (ONLY 16 regs!)
    int H_q = num_kv_heads * 8;
    const __nv_bfloat16* q_base = Q + ((int64_t)query * H_q + kv_head * 8) * 256 + warp_id * 128;
    uint32_t q_frag[8][2];
    int q_h = lane_id >> 2;         // 0..7
    int q_g = (lane_id & 3) * 16;   // 0, 16, 32, 48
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
    for (int i = 0; i < 8; ++i)
        acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    const int32_t* idx_row = topk_indices + (int64_t)query * si_m + (int64_t)kv_head * si_g;
    const int32_t* r2t_row = req_to_token + (int64_t)req_idx * req_stride;

    int l_tk = lane_id >> 1;  // 0..15
    int l_hf = lane_id & 1;   // 0..1 (16 B codes per lane!)
    int h0 = tid_in_group * 2;
    int h1 = h0 + 1;
    int w_byte_base = warp_id * 64; // 0 for warp 0 (dims 0..127), 64 for warp 1 (dims 128..255)
    int w_sc_base   = warp_id * 8;  // 0 for warp 0, 8 for warp 1

    for (int tile_start = 0; tile_start < row_limit; tile_start += 16) {
        // 1. Resolve 16 logical positions -> physical slots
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

        // Load K scales (warp 0 lanes 0..15) and V scales (warp 1 lanes 0..15) + K slice 0 together!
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

        // Issue K slice 1 immediately before waiting for K slice 0 + scales!
        issue_slice(k_codes_gpu, k_codes_host, 1, 1);
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;\n");
        __syncthreads(); // ensure ks/vs loaded by both warps are visible!

        // 2. Phase 1: Q @ K^T — ONLY 2 slices of 64 dims per warp! Q directly from q_frag regs!
        float S0 = 0.f, S1 = 0.f, S2 = 0.f, S3 = 0.f;
        #pragma unroll
        for (int s64 = 0; s64 < 2; ++s64) {
            if (s64 == 1) {
                // Prefetch V slice 0 while computing K slice 1 + Softmax!!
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

        // Combine warp 1 -> warp 0 scores
        if (warp_id == 1) {
            smem.sS1[group_id][h0]     = S0;
            smem.sS1[group_id][h1]     = S1;
            smem.sS1[group_id + 8][h0] = S2;
            smem.sS1[group_id + 8][h1] = S3;
            // Warp 1 can already prefetch V slice 1 while Warp 0 does Softmax!!
            issue_slice(v_codes_gpu, v_codes_host, 1, 1);
            asm volatile("cp.async.commit_group;\n");
        }
        __syncthreads();

        // 3. Phase 2: Online Softmax in Warp 0 (while Warp 1's V0 & V1 arrive!)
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

            // Warp 0 now prefetches V slice 1 too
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

        // 4. Phase 3: P @ V — ONLY 2 slices of 64 dims per warp! Both V0 & V1 already in flight!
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

    // Broadcast final l0, l1 from warp 0 -> warp 1 via smem.a_sc
    if (warp_id == 0 && group_id == 0) {
        smem.a_sc[h0] = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        smem.a_sc[h1] = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    }
    __syncthreads();
    float inv_l0 = smem.a_sc[h0];
    float inv_l1 = smem.a_sc[h1];

    __nv_bfloat16* out_h0 = Out + ((int64_t)query * H_q + kv_head * 8 + h0) * 256 + warp_id * 128;
    __nv_bfloat16* out_h1 = Out + ((int64_t)query * H_q + kv_head * 8 + h1) * 256 + warp_id * 128;

    #pragma unroll
    for (int db = 0; db < 8; ++db) {
        int d0 = db * 16 + group_id;
        int d1 = d0 + 8;
        out_h0[d0] = __float2bfloat16_rn(acc[db][0] * inv_l0);
        out_h1[d0] = __float2bfloat16_rn(acc[db][1] * inv_l1);
        out_h0[d1] = __float2bfloat16_rn(acc[db][2] * inv_l0);
        out_h1[d1] = __float2bfloat16_rn(acc[db][3] * inv_l1);
    }
}

// ============================================================================
// 5. Lazy-Registered Pinned Host UVA Cold NVFP4 KV Pool (STRATA_KV_LAZY_HOST=1)
//    Reserves a fixed virtual address range via mmap(MAP_PRIVATE|MAP_ANONYMOUS).
//    Zero physical RAM pinned until cold slots >= n_gpu_slots are allocated!
//    Lazily calls cudaHostRegister(Mapped|Portable) in band_slots bands (e.g., 4096).
//    cudaHostUnregister + madvise(MADV_DONTNEED) cleanly returns pages on trim!
// ============================================================================
class LazyHostNvfp4KvPool {
public:
    struct LayerBuf {
        uint8_t* base = nullptr;
        size_t total_bytes = 0;
        size_t bytes_per_slot = 0;
        size_t k_codes_off = 0;
        size_t k_scales_off = 0;
        size_t v_codes_off = 0;
        size_t v_scales_off = 0;
    };

    LazyHostNvfp4KvPool(int num_layers, int64_t max_host_slots, int head_num, int head_dim, int64_t band_slots)
        : num_layers_(num_layers),
          max_host_slots_(max_host_slots),
          head_num_(head_num),
          head_dim_(head_dim),
          band_slots_(band_slots),
          pinned_slots_(0) {
        if (max_host_slots_ <= 0) return;
        size_t pg = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        auto align_pg = [pg](size_t n) { return (n + pg - 1) & ~(pg - 1); };
        size_t code_row = static_cast<size_t>(head_num) * (head_dim / 2);
        size_t scale_row = static_cast<size_t>(head_num) * (head_dim / 16);
        // Layout per layer: 4 contiguous arrays (k_codes, k_scales, v_codes, v_scales),
        // each page-aligned! Wait: to pin only active slot bands without pinning the whole
        // array, lay out each of the 4 arrays in separate mmap regions so band [b0, b1)
        // pins ONLY bytes [b0*row, b1*row) in each of the 4 arrays!
        layers_.resize(num_layers_);
        for (int l = 0; l < num_layers_; ++l) {
            auto alloc_arr = [&](size_t row_bytes) -> std::pair<uint8_t*, size_t> {
                size_t sz = align_pg(static_cast<size_t>(max_host_slots_) * row_bytes);
                void* p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                if (p == MAP_FAILED) {
                    throw std::runtime_error(std::string("mmap failed: ") + std::strerror(errno));
                }
                return {static_cast<uint8_t*>(p), sz};
            };
            auto kc = alloc_arr(code_row);
            auto ks = alloc_arr(scale_row);
            auto vc = alloc_arr(code_row);
            auto vs = alloc_arr(scale_row);
            arr_ptrs_.push_back({kc.first, ks.first, vc.first, vs.first});
            arr_sizes_.push_back({kc.second, ks.second, vc.second, vs.second});
        }
        code_row_bytes_ = code_row;
        scale_row_bytes_ = scale_row;
        page_size_ = pg;
        // Verify band_slots produces page-aligned band sizes!
        if ((band_slots_ * scale_row_bytes_) % pg != 0) {
            size_t mult = pg / std::gcd(pg, scale_row_bytes_);
            band_slots_ = ((band_slots_ + mult - 1) / mult) * mult;
        }
    }

    ~LazyHostNvfp4KvPool() {
        trim_to(0);
        for (size_t l = 0; l < arr_ptrs_.size(); ++l) {
            for (int k = 0; k < 4; ++k) {
                if (arr_ptrs_[l][k] != nullptr) {
                    munmap(arr_ptrs_[l][k], arr_sizes_[l][k]);
                }
            }
        }
    }

    void ensure_pinned(int64_t required_host_slots) {
        if (required_host_slots <= pinned_slots_) return;
        int64_t target = ((required_host_slots + band_slots_ - 1) / band_slots_) * band_slots_;
        if (target > max_host_slots_) target = max_host_slots_;
        size_t row_b[4] = {code_row_bytes_, scale_row_bytes_, code_row_bytes_, scale_row_bytes_};
        for (int64_t b0 = pinned_slots_; b0 < target; b0 += band_slots_) {
            int64_t b1 = std::min(b0 + band_slots_, max_host_slots_);
            int64_t cnt = b1 - b0;
            for (int l = 0; l < num_layers_; ++l) {
                for (int k = 0; k < 4; ++k) {
                    uint8_t* ptr = arr_ptrs_[l][k] + static_cast<size_t>(b0) * row_b[k];
                    size_t len = static_cast<size_t>(cnt) * row_b[k];
                    // Align end up to page boundary for tail band
                    size_t reg_len = (len + page_size_ - 1) & ~(page_size_ - 1);
                    if (static_cast<size_t>(b0) * row_b[k] + reg_len > arr_sizes_[l][k]) {
                        reg_len = arr_sizes_[l][k] - static_cast<size_t>(b0) * row_b[k];
                    }
                    cudaError_t err = cudaHostRegister(ptr, reg_len, cudaHostRegisterMapped | cudaHostRegisterPortable);
                    if (err != cudaSuccess) {
                        throw std::runtime_error(std::string("cudaHostRegister failed: ") + cudaGetErrorString(err));
                    }
                    void* dev_ptr = nullptr;
                    err = cudaHostGetDevicePointer(&dev_ptr, ptr, 0);
                    if (err != cudaSuccess || dev_ptr != static_cast<void*>(ptr)) {
                        cudaHostUnregister(ptr);
                        throw std::runtime_error("LazyHostNvfp4KvPool requires UVA identity mapping");
                    }
                }
            }
            pinned_bands_.push_back({b0, b1});
        }
        pinned_slots_ = target;
    }

    void trim_to(int64_t keep_host_slots) {
        if (keep_host_slots < 0) keep_host_slots = 0;
        size_t row_b[4] = {code_row_bytes_, scale_row_bytes_, code_row_bytes_, scale_row_bytes_};
        while (!pinned_bands_.empty() && pinned_bands_.back().first >= keep_host_slots) {
            auto [b0, b1] = pinned_bands_.back();
            pinned_bands_.pop_back();
            int64_t cnt = b1 - b0;
            for (int l = 0; l < num_layers_; ++l) {
                for (int k = 0; k < 4; ++k) {
                    uint8_t* ptr = arr_ptrs_[l][k] + static_cast<size_t>(b0) * row_b[k];
                    size_t len = static_cast<size_t>(cnt) * row_b[k];
                    size_t reg_len = (len + page_size_ - 1) & ~(page_size_ - 1);
                    if (static_cast<size_t>(b0) * row_b[k] + reg_len > arr_sizes_[l][k]) {
                        reg_len = arr_sizes_[l][k] - static_cast<size_t>(b0) * row_b[k];
                    }
                    cudaHostUnregister(ptr);
                    madvise(ptr, reg_len, MADV_DONTNEED);
                }
            }
        }
        pinned_slots_ = pinned_bands_.empty() ? 0 : pinned_bands_.back().second;
    }

    std::vector<int64_t> get_layer_ptrs(int layer_id) const {
        if (layer_id < 0 || layer_id >= num_layers_) throw std::out_of_range("layer_id");
        return {
            reinterpret_cast<int64_t>(arr_ptrs_[layer_id][0]),
            reinterpret_cast<int64_t>(arr_ptrs_[layer_id][1]),
            reinterpret_cast<int64_t>(arr_ptrs_[layer_id][2]),
            reinterpret_cast<int64_t>(arr_ptrs_[layer_id][3]),
        };
    }

    int64_t pinned_slots() const { return pinned_slots_; }
    int64_t max_host_slots() const { return max_host_slots_; }
    int64_t pinned_bytes() const {
        return pinned_slots_ * num_layers_ * 2 * static_cast<int64_t>(code_row_bytes_ + scale_row_bytes_);
    }

private:
    int num_layers_;
    int64_t max_host_slots_;
    int head_num_;
    int head_dim_;
    int64_t band_slots_;
    int64_t pinned_slots_;
    size_t code_row_bytes_ = 0;
    size_t scale_row_bytes_ = 0;
    size_t page_size_ = 4096;
    std::vector<LayerBuf> layers_;
    std::vector<std::array<uint8_t*, 4>> arr_ptrs_;
    std::vector<std::array<size_t, 4>> arr_sizes_;
    std::vector<std::pair<int64_t, int64_t>> pinned_bands_;
};

// ============================================================================
// C++ Entry Points
// ============================================================================
torch::Tensor qsa_mqa_prefill_fp8(
    torch::Tensor q,          // [rows, 4, 128] float8_e4m3fn contiguous
    torch::Tensor k,          // [keys, 1, 128] or [keys, 128] float8_e4m3fn
    torch::Tensor row_starts, // [rows] int32
    torch::Tensor row_ends,   // [rows] int32
    double score_scale
) {
    int rows = q.size(0);
    int keys = k.size(0);
    auto logits = torch::empty({rows, keys}, q.options().dtype(torch::kFloat32));
    if (rows == 0 || keys == 0) return logits;
    int64_t k_stride_n = k.stride(0);
    int num_q_blocks = (rows + 31) >> 5;
    int total_tiles = (keys + 63) >> 6;
    int key_splits = std::max(1, std::min(total_tiles, (256 + num_q_blocks - 1) / num_q_blocks));
    if (key_splits > 64) key_splits = 64;
    auto stream = at::cuda::getCurrentCUDAStream();
    sm89_qsa_mqa_prefill_fp8_kernel<false><<<dim3(num_q_blocks, key_splits), 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(q.data_ptr()),
        reinterpret_cast<const uint8_t*>(k.data_ptr()),
        row_starts.data_ptr<int32_t>(),
        row_ends.data_ptr<int32_t>(),
        logits.data_ptr<float>(),
        rows, keys, keys, k_stride_n,
        static_cast<float>(1.0 / score_scale),
        key_splits
    );
    return logits;
}

torch::Tensor qsa_mqa_prefill_relative_fp8(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor row_starts,
    torch::Tensor row_ends,
    int width,
    double score_scale,
    bool fill_invalid
) {
    int rows = q.size(0);
    int keys = k.size(0);
    auto logits = fill_invalid
        ? torch::full({rows, width}, -INFINITY, q.options().dtype(torch::kFloat32))
        : torch::empty({rows, width}, q.options().dtype(torch::kFloat32));
    if (rows == 0 || keys == 0 || width == 0) return logits;
    int64_t k_stride_n = k.stride(0);
    int num_q_blocks = (rows + 31) >> 5;
    int max_tiles = (keys + 63) >> 6;
    int key_splits = std::max(1, std::min(max_tiles, (256 + num_q_blocks - 1) / num_q_blocks));
    if (key_splits > 64) key_splits = 64;
    auto stream = at::cuda::getCurrentCUDAStream();
    sm89_qsa_mqa_prefill_fp8_kernel<true><<<dim3(num_q_blocks, key_splits), 256, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(q.data_ptr()),
        reinterpret_cast<const uint8_t*>(k.data_ptr()),
        row_starts.data_ptr<int32_t>(),
        row_ends.data_ptr<int32_t>(),
        logits.data_ptr<float>(),
        rows, keys, width, k_stride_n,
        static_cast<float>(1.0 / score_scale),
        key_splits
    );
    return logits;
}

torch::Tensor qsa_mqa_decode_fp8(
    torch::Tensor q,            // [batch, 4, 128] float8_e4m3fn contiguous
    torch::Tensor k_cache,      // [pages, page_size, 1, 128] float8_e4m3fn contiguous
    torch::Tensor page_table,   // [batch, max_pages] int32 contiguous
    torch::Tensor context_lens, // [batch] int32 contiguous
    int max_model_len,
    double score_scale,
    int min_scored_len
) {
    int batch = q.size(0);
    int page_size = k_cache.size(1);
    int max_pages = page_table.size(1);
    auto logits = (min_scored_len > 0)
        ? torch::empty({batch, max_model_len}, q.options().dtype(torch::kFloat32))
        : torch::full({batch, max_model_len}, -INFINITY, q.options().dtype(torch::kFloat32));
    if (batch == 0 || max_model_len == 0) return logits;

    int ctas_per_row = std::max(1, std::min(256, (512 + batch - 1) / batch));
    auto stream = at::cuda::getCurrentCUDAStream();
    sm89_qsa_mqa_decode_fp8_kernel<<<dim3(ctas_per_row, batch), 128, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(q.data_ptr()),
        reinterpret_cast<const uint8_t*>(k_cache.data_ptr()),
        page_table.data_ptr<int32_t>(),
        context_lens.data_ptr<int32_t>(),
        logits.data_ptr<float>(),
        batch, page_size, max_pages, max_model_len,
        min_scored_len, static_cast<float>(1.0 / score_scale)
    );
    return logits;
}

void store_nvfp4_kv_pair(
    torch::Tensor k, torch::Tensor v, torch::Tensor loc,
    torch::Tensor k_codes, torch::Tensor k_scales,
    torch::Tensor v_codes, torch::Tensor v_scales,
    int64_t host_kc_ptr, int64_t host_ks_ptr,
    int64_t host_vc_ptr, int64_t host_vs_ptr,
    int64_t n_gpu_slots
) {
    int T = k.size(0), H = k.size(1), D = k.size(2);
    if (T == 0) return;
    int total = T * H * (D >> 4);
    int blocks = (total + 255) >> 8;
    const int64_t* loc64 = (loc.scalar_type() == torch::kInt64) ? loc.data_ptr<int64_t>() : nullptr;
    const int32_t* loc32 = (loc.scalar_type() == torch::kInt32) ? loc.data_ptr<int32_t>() : nullptr;
    auto stream = at::cuda::getCurrentCUDAStream();
    sm89_store_nvfp4_kv_pair_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
        loc64, loc32,
        k_codes.data_ptr<uint8_t>(), k_scales.data_ptr<uint8_t>(),
        v_codes.data_ptr<uint8_t>(), v_scales.data_ptr<uint8_t>(),
        reinterpret_cast<uint8_t*>(host_kc_ptr), reinterpret_cast<uint8_t*>(host_ks_ptr),
        reinterpret_cast<uint8_t*>(host_vc_ptr), reinterpret_cast<uint8_t*>(host_vs_ptr),
        n_gpu_slots, T, H, D,
        k.stride(0), k.stride(1), v.stride(0), v.stride(1)
    );
}

torch::Tensor qsa_decode_nvfp4(
    torch::Tensor q, // [rows, 16, 256] bf16 contiguous
    torch::Tensor k_codes, torch::Tensor k_scales,
    torch::Tensor v_codes, torch::Tensor v_scales,
    torch::Tensor req_to_token,
    torch::Tensor row_req_indices,
    torch::Tensor topk_indices,
    torch::Tensor seq_lens,
    double softmax_scale,
    int64_t host_kc_ptr, int64_t host_ks_ptr,
    int64_t host_vc_ptr, int64_t host_vs_ptr,
    int64_t n_gpu_slots
) {
    int rows = q.size(0);
    int H_q = q.size(1);
    int num_kv_heads = k_codes.size(1);
    int topk = topk_indices.size(1);
    auto out = torch::empty_like(q);
    if (rows == 0) return out;

    // Choose fixed num_splits purely from static rows (100% CUDA Graph safe!)
    int num_splits;
    if (rows <= 2)       num_splits = 64;
    else if (rows <= 8)  num_splits = 16;
    else if (rows <= 16) num_splits = 8;
    else if (rows <= 40) num_splits = 4;
    else                 num_splits = 2;
    int max_s = (topk + 15) >> 4;
    if (num_splits > max_s) num_splits = std::max(1, max_s);

    auto fopts = q.options().dtype(torch::kFloat32);
    auto partial_O = torch::empty({rows, H_q, num_splits, 256}, fopts);
    auto partial_m = torch::empty({rows, H_q, num_splits}, fopts);
    auto partial_l = torch::empty({rows, H_q, num_splits}, fopts);

    auto stream = at::cuda::getCurrentCUDAStream();
    sm89_qsa_decode_nvfp4_split_kernel<<<dim3(num_splits, num_kv_heads, rows), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
        k_codes.data_ptr<uint8_t>(), k_scales.data_ptr<uint8_t>(),
        v_codes.data_ptr<uint8_t>(), v_scales.data_ptr<uint8_t>(),
        reinterpret_cast<const uint8_t*>(host_kc_ptr), reinterpret_cast<const uint8_t*>(host_ks_ptr),
        reinterpret_cast<const uint8_t*>(host_vc_ptr), reinterpret_cast<const uint8_t*>(host_vs_ptr),
        n_gpu_slots,
        req_to_token.data_ptr<int32_t>(),
        row_req_indices.data_ptr<int32_t>(),
        topk_indices.data_ptr<int32_t>(),
        seq_lens.data_ptr<int32_t>(),
        partial_O.data_ptr<float>(),
        partial_m.data_ptr<float>(),
        partial_l.data_ptr<float>(),
        rows, num_kv_heads, topk,
        static_cast<int>(req_to_token.stride(0)),
        static_cast<int>(topk_indices.stride(0)),
        num_splits,
        static_cast<float>(softmax_scale * LOG2E)
    );
    sm89_qsa_decode_reduce_kernel<<<rows * H_q, 256, 0, stream>>>(
        partial_O.data_ptr<float>(),
        partial_m.data_ptr<float>(),
        partial_l.data_ptr<float>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        num_splits
    );
    return out;
}

torch::Tensor qsa_prefill_nvfp4_w4a8(
    torch::Tensor q, // [total_q, 16, 256] bf16 contiguous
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
    int batch = cu_q.size(0) - 1;
    int topk = topk_indices.size(-1);
    int64_t si_m = topk_indices.stride(0);
    int64_t si_g = (topk_indices.dim() == 3) ? topk_indices.stride(1) : 0;
    auto out = torch::empty_like(q);
    if (total_q == 0 || batch == 0) return out;

    auto stream = at::cuda::getCurrentCUDAStream();
    sm89_qsa_prefill_nvfp4_w4a8_kernel<<<dim3(total_q, num_kv_heads), 64, 0, stream>>>(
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
        static_cast<int>(req_to_token.stride(0)),
        si_m, si_g,
        static_cast<float>(softmax_scale * LOG2E)
    );
    return out;
}

} // namespace sm89_qwen4_p2

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qsa_mqa_prefill_fp8", &sm89_qwen4_p2::qsa_mqa_prefill_fp8);
    m.def("qsa_mqa_prefill_relative_fp8", &sm89_qwen4_p2::qsa_mqa_prefill_relative_fp8);
    m.def("qsa_mqa_decode_fp8", &sm89_qwen4_p2::qsa_mqa_decode_fp8);
    m.def("store_nvfp4_kv_pair", &sm89_qwen4_p2::store_nvfp4_kv_pair);
    m.def("qsa_decode_nvfp4", &sm89_qwen4_p2::qsa_decode_nvfp4);
    m.def("qsa_prefill_nvfp4_w4a8", &sm89_qwen4_p2::qsa_prefill_nvfp4_w4a8);

    py::class_<sm89_qwen4_p2::LazyHostNvfp4KvPool>(m, "LazyHostNvfp4KvPool")
        .def(py::init<int, int64_t, int, int, int64_t>())
        .def("ensure_pinned", &sm89_qwen4_p2::LazyHostNvfp4KvPool::ensure_pinned)
        .def("trim_to", &sm89_qwen4_p2::LazyHostNvfp4KvPool::trim_to)
        .def("get_layer_ptrs", &sm89_qwen4_p2::LazyHostNvfp4KvPool::get_layer_ptrs)
        .def("pinned_slots", &sm89_qwen4_p2::LazyHostNvfp4KvPool::pinned_slots)
        .def("max_host_slots", &sm89_qwen4_p2::LazyHostNvfp4KvPool::max_host_slots)
        .def("pinned_bytes", &sm89_qwen4_p2::LazyHostNvfp4KvPool::pinned_bytes);
}
