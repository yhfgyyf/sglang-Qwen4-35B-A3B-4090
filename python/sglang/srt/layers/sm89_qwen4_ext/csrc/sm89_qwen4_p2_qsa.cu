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
// Uses PRMT sign-byte replication (5 ALU insns per 4 nibbles -> 2.5x fewer ALU ops!).
__device__ __forceinline__ void e2m1x8_to_e4m3x8(uint32_t packed, uint32_t& b0, uint32_t& b1) {
    constexpr uint32_t LUT_LO = 0x3C383000u; // mag 0..3: 0.0, 0.5, 1.0, 1.5
    constexpr uint32_t LUT_HI = 0x4C484440u; // mag 4..7: 2.0, 3.0, 4.0, 6.0

    uint32_t mag0, s0, mag1, s1;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag0) : "r"(LUT_LO), "r"(LUT_HI), "r"(packed & 0x00007777u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(s0)   : "r"(packed), "r"(0u),     "r"(0x1100u));
    b0 = mag0 | (s0 & 0x80008000u) | ((s0 << 4) & 0x00800080u);

    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(mag1) : "r"(LUT_LO), "r"(LUT_HI), "r"((packed >> 16) & 0x00007777u));
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(s1)   : "r"(packed), "r"(0u),     "r"(0x3322u));
    b1 = mag1 | (s1 & 0x80008000u) | ((s1 << 4) & 0x00800080u);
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
struct alignas(16) PrefillSplitDSmem {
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

__device__ __forceinline__ float pf2_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ uint4 pf2_apply_gate_u4(uint4 o_vec, uint4 g_vec) {
    const __nv_bfloat162* ob = reinterpret_cast<const __nv_bfloat162*>(&o_vec);
    const __nv_bfloat162* gb = reinterpret_cast<const __nv_bfloat162*>(&g_vec);
    uint32_t res[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 of = __bfloat1622float2(ob[i]);
        float2 gf = __bfloat1622float2(gb[i]);
        __nv_bfloat162 r = __floats2bfloat162_rn(
            of.x * pf2_sigmoid_f32(gf.x),
            of.y * pf2_sigmoid_f32(gf.y)
        );
        res[i] = *reinterpret_cast<uint32_t*>(&r);
    }
    return make_uint4(res[0], res[1], res[2], res[3]);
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
    float scale_log2e,
    const int32_t* __restrict__ g_status_opt = nullptr,
    int g_status_shift = 3,
    const __nv_bfloat16* __restrict__ gate_ptr = nullptr,
    int64_t g_st_m = 0,
    int64_t g_st_h = 0
) {
    __shared__ __align__(128) PrefillSplitDSmem smem;

    int query = blockIdx.x;
    if (query >= total_q) return;
    if (g_status_opt != nullptr && g_status_opt[query >> g_status_shift] == 0) return;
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
    const __nv_bfloat16* g_h0 = (gate_ptr != nullptr) ? (gate_ptr + (int64_t)query * g_st_m + (int64_t)(kv_head * 8 + h0) * g_st_h + warp_id * 128) : nullptr;
    const __nv_bfloat16* g_h1 = (gate_ptr != nullptr) ? (gate_ptr + (int64_t)query * g_st_m + (int64_t)(kv_head * 8 + h1) * g_st_h + warp_id * 128) : nullptr;

    #pragma unroll
    for (int db = 0; db < 8; ++db) {
        int d0 = db * 16 + group_id;
        int d1 = d0 + 8;
        if (gate_ptr != nullptr) {
            float v0 = __bfloat162float(__float2bfloat16_rn(acc[db][0] * inv_l0));
            float v1 = __bfloat162float(__float2bfloat16_rn(acc[db][1] * inv_l1));
            float v2 = __bfloat162float(__float2bfloat16_rn(acc[db][2] * inv_l0));
            float v3 = __bfloat162float(__float2bfloat16_rn(acc[db][3] * inv_l1));
            out_h0[d0] = __float2bfloat16_rn(v0 * pf2_sigmoid_f32(__bfloat162float(g_h0[d0])));
            out_h1[d0] = __float2bfloat16_rn(v1 * pf2_sigmoid_f32(__bfloat162float(g_h1[d0])));
            out_h0[d1] = __float2bfloat16_rn(v2 * pf2_sigmoid_f32(__bfloat162float(g_h0[d1])));
            out_h1[d1] = __float2bfloat16_rn(v3 * pf2_sigmoid_f32(__bfloat162float(g_h1[d1])));
        } else {
            out_h0[d0] = __float2bfloat16_rn(acc[db][0] * inv_l0);
            out_h1[d0] = __float2bfloat16_rn(acc[db][1] * inv_l1);
            out_h0[d1] = __float2bfloat16_rn(acc[db][2] * inv_l0);
            out_h1[d1] = __float2bfloat16_rn(acc[db][3] * inv_l1);
        }
    }
}

// ============================================================================
// 4B. SM89 Adaptive Multi-Q Union-Tile NVFP4 Prefill Attention (BQ=4 x 2D, TK=32)
//     Breaks the 93.8% L2 BW wall & 59.5% ALU dequant bottleneck of 1-Q/CTA!
//     - High overlap (n_grp <= 900, e.g. dense prefix & typical Qwen4 QSA):
//         All 8 warps cooperatively load & dequant each unique KV token ONCE into
//         XOR-swizzled sKV[32][256] (0% bank conflict, 0 spill, 2-stage cp.async),
//         cutting L2 traffic & ALU dequant by up to 4x!
//     - Low overlap (n_grp > 900 or multi-batch boundary):
//         All 4 warp-pairs execute independently in parallel via hardware named
//         barriers (bar.sync q_r+1, 64) on overlaid u.ind[4] -> ZERO idle warps,
//         NEVER slower than single-Q even at 0% overlap!
// ============================================================================
static constexpr int MQ_HT_SIZE = 2048;
static constexpr int MQ_HT_MASK = MQ_HT_SIZE - 1;
static constexpr int MQ_MAX_COMP = 1088; // 1088*6 = 6528 B (128B aligned!), covers down to ~65% overlap!

struct alignas(128) MultiQPrefillSmem {
    int32_t  comp_g[MQ_MAX_COMP];       //  4,352 B
    uint16_t comp_m[MQ_MAX_COMP];       //  2,176 B -> offset 6,528 (128B aligned!)
    union alignas(128) {
        struct {
            int32_t  grp_key[MQ_HT_SIZE];   //  8,192 B
            uint32_t grp_mask[MQ_HT_SIZE];  //  8,192 B
        } ht;
        struct {
            __half   sKV[32][256];       // 16,384 B (XOR-swizzled -> 0% BC!)
            uint8_t  raw_k[2][32][128];  //  8,192 B
            uint8_t  raw_v[2][32][128];  //  8,192 B
            uint8_t  ks[2][32][16];      //  1,024 B
            uint8_t  vs[2][32][16];      //  1,024 B
            float    sS1[4][32][10];     //  5,120 B (padded 10 -> 0 bank conflicts!)
            __half   sP_T[4][8][40];     //  2,560 B (padded 40 -> 0 bank conflicts!)
            float    a_sc[4][8];         //    128 B
            uint8_t  tok_mask[2][32];    //     64 B
        } kv;
        PrefillSplitDSmem ind[4];        // 32,912 B (4 independent 2-warp fallback buffers!)
    } u;
    int32_t  n_grp;
    int32_t  overflow;
    int32_t  q_b[4];
}; // Total = 5,400 + 42,688 + 24 = ~48.1 KB (< 50 KB -> 2 blocks/SM on Ada 100 KB SMEM!)

__device__ __forceinline__ int swz_mq_col(int tk, int ch16) {
    return (ch16 ^ (tk & 7)) * 8;
}

__device__ __forceinline__ bool mq_ht_insert(
    int32_t* grp_key, uint32_t* grp_mask, int32_t g, uint32_t add_m
) {
    uint32_t h = (static_cast<uint32_t>(g) * 2654435761u) >> 21;
    #pragma unroll 4
    for (int p = 0; p < 20; ++p) {
        int slot = static_cast<int>((h + p) & MQ_HT_MASK);
        int32_t cur = grp_key[slot];
        if (cur == g) {
            atomicOr(&grp_mask[slot], add_m);
            return true;
        }
        if (cur == -1) {
            int32_t old = atomicCAS(&grp_key[slot], -1, g);
            if (old == -1 || old == g) {
                atomicOr(&grp_mask[slot], add_m);
                return true;
            }
        }
    }
    return false;
}

__device__ __forceinline__ void dequant_32x256_mq(
    const uint8_t (*raw)[128],
    const uint8_t (*sc)[16],
    __half (*sKV)[256],
    int tid
) {
    const int q8 = tid >> 3;
    const int tk0 = ((q8 >> 2) << 1) | ((tid >> 2) & 1);
    const int blk = ((q8 & 3) << 2) | (tid & 3);
    const int ch0 = blk * 2;
    const int ch1 = blk * 2 + 1;

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int tk = tk0 + half * 16;
        const uint2 c8 = *reinterpret_cast<const uint2*>(&raw[tk][blk * 8]);
        __nv_fp8_e4m3 sf;
        sf.__x = sc[tk][blk];
        const __half2 sh2 = __half2half2(static_cast<__half>(sf));

        uint32_t e0, e1, e2, e3;
        e2m1x8_to_e4m3x8(c8.x, e0, e1);
        e2m1x8_to_e4m3x8(c8.y, e2, e3);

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
        *reinterpret_cast<uint4*>(&sKV[tk][swz_mq_col(tk, ch0)]) = *reinterpret_cast<const uint4*>(h0);
        *reinterpret_cast<uint4*>(&sKV[tk][swz_mq_col(tk, ch1)]) = *reinterpret_cast<const uint4*>(h1);
    }
}

__global__ void __launch_bounds__(256, 2)
sm89_qsa_prefill_nvfp4_multiq_kernel(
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
    float scale_log2e,
    const __nv_bfloat16* __restrict__ gate_ptr = nullptr,
    int64_t g_st_m = 0,
    int64_t g_st_h = 0
) {
    extern __shared__ uint8_t smem_raw[];
    MultiQPrefillSmem& smem = *reinterpret_cast<MultiQPrefillSmem*>(smem_raw);

    const int q0 = blockIdx.x * 4;
    const int kv_head = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int q_r = warp_id >> 1;
    const int d_half = warp_id & 1;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int tid_in_group = lane_id & 3;
    const int a_ld_row = lane_id & 15;
    const int a_ld_half = lane_id >> 4;
    const int b_ld_row = lane_id & 7;
    const int b_ld_half = (lane_id >> 3) & 1;
    const int h0 = tid_in_group * 2;
    const int h1 = h0 + 1;

    const int my_q = q0 + q_r;
    const bool my_q_valid = (my_q < total_q);

    int my_b = -1, my_kv_len = 0, my_req_idx = 0, my_row_limit = 0;
    if (my_q_valid) {
        int lo = 0, hi = batch - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (cu_q[mid] <= my_q) lo = mid;
            else hi = mid - 1;
        }
        my_b = lo;
        int qs = cu_q[my_b], qe = cu_q[my_b + 1];
        my_kv_len = kv_lens[my_b];
        my_req_idx = req_indices[my_b];
        int visible = (my_q - qs) + my_kv_len - (qe - qs) + 1;
        my_row_limit = min(topk, visible);
    }

    // Load warp's 128 dims of Q into q_frag[8][2] (16 regs)
    const int H_q = num_kv_heads * 8;
    uint32_t q_frag[8][2];
    {
        __half* my_qbuf = &smem.u.kv.sKV[warp_id * 2][0];
        const __nv_bfloat16* q_base = Q + ((int64_t)(my_q_valid ? my_q : 0) * H_q + kv_head * 8) * 256 + d_half * 128;
        const int q_h = lane_id >> 2;
        const int q_g = (lane_id & 3) * 16;
        #pragma unroll
        for (int sl = 0; sl < 2; ++sl) {
            int d_base = sl * 64;
            if (my_q_valid) {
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
                    *reinterpret_cast<uint2*>(&my_qbuf[q_h * 64 + d4]) = *reinterpret_cast<const uint2*>(h2);
                }
            }
            __syncwarp();
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t qaddr = smem_u32(&my_qbuf[b_ld_row * 64 + k * 16 + b_ld_half * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                             : "=r"(q_frag[sl * 4 + k][0]), "=r"(q_frag[sl * 4 + k][1]) : "r"(qaddr));
            }
            __syncwarp();
        }
    }

    if (d_half == 0 && lane_id == 0) {
        smem.q_b[q_r] = my_q_valid ? my_b : -1;
    }
    __syncthreads();

    // Check if all valid queries in this 4-query CTA share the same sequence b
    bool same_seq = true;
    int seq_b = smem.q_b[0];
    if (seq_b < 0) same_seq = false;
    else {
        #pragma unroll
        for (int r = 1; r < 4; ++r) {
            if (smem.q_b[r] >= 0 && smem.q_b[r] != seq_b) same_seq = false;
        }
    }

    float acc[8][4];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;

    bool use_union = false;
    int n_grp = 0;
    if (same_seq) {
        const int seq_kv_len = kv_lens[seq_b];
        #pragma unroll
        for (int i = tid; i < MQ_HT_SIZE; i += 256) {
            smem.u.ht.grp_key[i] = -1;
            smem.u.ht.grp_mask[i] = 0u;
        }
        if (tid == 0) { smem.n_grp = 0; smem.overflow = 0; }
        __syncthreads();

        if (my_q_valid) {
            const int32_t* idx_row = topk_indices + (int64_t)my_q * si_m + (int64_t)kv_head * si_g;
            const int lim = my_row_limit;
            const int lim4 = lim & ~3;
            const int q_tid = d_half * 32 + lane_id;
            bool ok = true;
            for (int ki = q_tid * 4; ki < lim4; ki += 256) {
                int p0 = __ldg(idx_row + ki);
                int p1 = __ldg(idx_row + ki + 1);
                int p2 = __ldg(idx_row + ki + 2);
                int p3 = __ldg(idx_row + ki + 3);
                if (p0 >= 0 && (p0 & 3) == 0 && p1 == p0 + 1 && p2 == p0 + 2 && p3 == p0 + 3 && p3 < seq_kv_len) {
                    if (!mq_ht_insert(smem.u.ht.grp_key, smem.u.ht.grp_mask, p0 >> 2, 0x1111u << q_r)) { ok = false; break; }
                } else {
                    if (p0 >= 0 && p0 < seq_kv_len && !mq_ht_insert(smem.u.ht.grp_key, smem.u.ht.grp_mask, p0 >> 2, 1u << (((p0 & 3) << 2) + q_r))) { ok = false; break; }
                    if (p1 >= 0 && p1 < seq_kv_len && !mq_ht_insert(smem.u.ht.grp_key, smem.u.ht.grp_mask, p1 >> 2, 1u << (((p1 & 3) << 2) + q_r))) { ok = false; break; }
                    if (p2 >= 0 && p2 < seq_kv_len && !mq_ht_insert(smem.u.ht.grp_key, smem.u.ht.grp_mask, p2 >> 2, 1u << (((p2 & 3) << 2) + q_r))) { ok = false; break; }
                    if (p3 >= 0 && p3 < seq_kv_len && !mq_ht_insert(smem.u.ht.grp_key, smem.u.ht.grp_mask, p3 >> 2, 1u << (((p3 & 3) << 2) + q_r))) { ok = false; break; }
                }
            }
            if (ok) {
                for (int ki = lim4 + q_tid; ki < lim; ki += 64) {
                    int p = __ldg(idx_row + ki);
                    if (p >= 0 && p < seq_kv_len) {
                        if (!mq_ht_insert(smem.u.ht.grp_key, smem.u.ht.grp_mask, p >> 2, 1u << (((p & 3) << 2) + q_r))) { ok = false; break; }
                    }
                }
            }
            if (!ok) atomicExch(&smem.overflow, 1);
        }
        __syncthreads();

        if (smem.overflow == 0) {
            for (int i = tid; i < MQ_HT_SIZE; i += 256) {
                int g = smem.u.ht.grp_key[i];
                if (g >= 0) {
                    int pos_c = atomicAdd(&smem.n_grp, 1);
                    if (pos_c < MQ_MAX_COMP) {
                        smem.comp_g[pos_c] = g;
                        smem.comp_m[pos_c] = static_cast<uint16_t>(smem.u.ht.grp_mask[i]);
                    } else {
                        atomicExch(&smem.overflow, 1);
                    }
                }
            }
            __syncthreads();
        }
        if (smem.overflow == 0) {
            use_union = true;
            n_grp = smem.n_grp;
        }
    }

    if (use_union && n_grp > 0) {
        // ====================================================================
        // FAST PATH: Cooperative Multi-Q Union Loop (4-barrier pipeline, TK=32)
        // ====================================================================
        const int seq_kv_len = kv_lens[seq_b];
        const int seq_req_idx = req_indices[seq_b];
        const int32_t* r2t_row = req_to_token + (int64_t)seq_req_idx * req_stride;
        const int num_tiles_32 = (n_grp + 7) >> 3;

        auto issue_tile_32 = [&](int t_idx, int stg) {
            const int l_tk = tid >> 3;
            const int l_ch = tid & 7;
            int64_t sl = -1;
            uint8_t tm = 0u;
            int gi = t_idx * 8 + (l_tk >> 2);
            int o = l_tk & 3;
            if (gi < n_grp) {
                int g = smem.comp_g[gi];
                uint16_t m4 = smem.comp_m[gi];
                tm = static_cast<uint8_t>((m4 >> (o * 4)) & 0xFu);
                int pos = (g << 2) + o;
                if (tm != 0u && pos < seq_kv_len) sl = static_cast<int64_t>(__ldg(r2t_row + pos));
            }
            const bool vld = (sl >= 0);
            if (l_ch == 0) smem.u.kv.tok_mask[stg][l_tk] = vld ? tm : 0u;
            const bool uva = vld && (sl >= n_gpu_slots && k_codes_host != nullptr);
            const int64_t row_off = vld ? ((uva ? (sl - n_gpu_slots) : sl) * num_kv_heads + kv_head) : 0;

            uint8_t* dk = &smem.u.kv.raw_k[stg][l_tk][l_ch * 16];
            uint8_t* dv = &smem.u.kv.raw_v[stg][l_tk][l_ch * 16];
            if (!vld) {
                *reinterpret_cast<uint4*>(dk) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dv) = make_uint4(0u, 0u, 0u, 0u);
            } else if (!uva) {
                cp_async16_cg(dk, k_codes_gpu + row_off * 128 + l_ch * 16, true);
                cp_async16_cg(dv, v_codes_gpu + row_off * 128 + l_ch * 16, true);
            } else {
                *reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(k_codes_host + row_off * 128 + l_ch * 16);
                *reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(v_codes_host + row_off * 128 + l_ch * 16);
            }
            if (l_ch == 0) {
                uint8_t* dks = &smem.u.kv.ks[stg][l_tk][0];
                uint8_t* dvs = &smem.u.kv.vs[stg][l_tk][0];
                if (!vld) {
                    *reinterpret_cast<uint4*>(dks) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(dvs) = make_uint4(0u, 0u, 0u, 0u);
                } else if (!uva) {
                    cp_async16_cg(dks, k_scales_gpu + row_off * 16, true);
                    cp_async16_cg(dvs, v_scales_gpu + row_off * 16, true);
                } else {
                    *reinterpret_cast<uint4*>(dks) = *reinterpret_cast<const uint4*>(k_scales_host + row_off * 16);
                    *reinterpret_cast<uint4*>(dvs) = *reinterpret_cast<const uint4*>(v_scales_host + row_off * 16);
                }
            }
            asm volatile("cp.async.commit_group;\n");
        };

        issue_tile_32(0, 0);
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        for (int t_idx = 0; t_idx < num_tiles_32; ++t_idx) {
            const int cur = t_idx & 1;
            const int nxt = cur ^ 1;
            const bool has_nxt = (t_idx + 1 < num_tiles_32);

            // Dequant K[cur] -> sKV[32][256] (raw_k[cur] already ready!)
            dequant_32x256_mq(smem.u.kv.raw_k[cur], smem.u.kv.ks[cur], smem.u.kv.sKV, tid);
            if (has_nxt) {
                // Overlap nxt tile's L2 fetch across BOTH Q@K^T AND P@V!
                issue_tile_32(t_idx + 1, nxt);
            }
            __syncthreads(); // BARRIER 1 of 4: sKV(K) ready!

            uint32_t my_vmask = 0u;
            if (my_q_valid) {
                bool vt = ((smem.u.kv.tok_mask[cur][lane_id] >> q_r) & 1u) != 0;
                my_vmask = __ballot_sync(0xffffffffu, vt);
            }

            float S0_a = 0.f, S1_a = 0.f, S2_a = 0.f, S3_a = 0.f;
            float S0_b = 0.f, S1_b = 0.f, S2_b = 0.f, S3_b = 0.f;
            if (my_vmask != 0u) {
                const int ch_base = d_half * 16;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int ch = ch_base + k * 2 + a_ld_half;
                    uint32_t a0, a1, a2, a3;
                    uint32_t aaddr0 = smem_u32(&smem.u.kv.sKV[a_ld_row][swz_mq_col(a_ld_row, ch)]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(aaddr0));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(S0_a), "+f"(S1_a), "+f"(S2_a), "+f"(S3_a)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(q_frag[k][0]), "r"(q_frag[k][1])
                    );
                    uint32_t b0, b1, b2, b3;
                    uint32_t aaddr1 = smem_u32(&smem.u.kv.sKV[16 + a_ld_row][swz_mq_col(16 + a_ld_row, ch)]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(aaddr1));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(S0_b), "+f"(S1_b), "+f"(S2_b), "+f"(S3_b)
                        : "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(q_frag[k][0]), "r"(q_frag[k][1])
                    );
                }
                if (d_half == 1) {
                    smem.u.kv.sS1[q_r][group_id][h0]      = S0_a;
                    smem.u.kv.sS1[q_r][group_id][h1]      = S1_a;
                    smem.u.kv.sS1[q_r][group_id + 8][h0]  = S2_a;
                    smem.u.kv.sS1[q_r][group_id + 8][h1]  = S3_a;
                    smem.u.kv.sS1[q_r][group_id + 16][h0] = S0_b;
                    smem.u.kv.sS1[q_r][group_id + 16][h1] = S1_b;
                    smem.u.kv.sS1[q_r][group_id + 24][h0] = S2_b;
                    smem.u.kv.sS1[q_r][group_id + 24][h1] = S3_b;
                }
            }
            __syncthreads(); // BARRIER 2 of 4: Q@K^T done + sS1 ready!

            float a0_sc = 1.0f, a1_sc = 1.0f;
            if (my_vmask != 0u && d_half == 0) {
                S0_a += smem.u.kv.sS1[q_r][group_id][h0];
                S1_a += smem.u.kv.sS1[q_r][group_id][h1];
                S2_a += smem.u.kv.sS1[q_r][group_id + 8][h0];
                S3_a += smem.u.kv.sS1[q_r][group_id + 8][h1];
                S0_b += smem.u.kv.sS1[q_r][group_id + 16][h0];
                S1_b += smem.u.kv.sS1[q_r][group_id + 16][h1];
                S2_b += smem.u.kv.sS1[q_r][group_id + 24][h0];
                S3_b += smem.u.kv.sS1[q_r][group_id + 24][h1];

                if (((my_vmask >> group_id) & 1u) == 0u)        { S0_a = -INFINITY; S1_a = -INFINITY; }
                if (((my_vmask >> (group_id + 8)) & 1u) == 0u)  { S2_a = -INFINITY; S3_a = -INFINITY; }
                if (((my_vmask >> (group_id + 16)) & 1u) == 0u) { S0_b = -INFINITY; S1_b = -INFINITY; }
                if (((my_vmask >> (group_id + 24)) & 1u) == 0u) { S2_b = -INFINITY; S3_b = -INFINITY; }

                float mt0 = fmaxf(fmaxf(S0_a, S2_a), fmaxf(S0_b, S2_b));
                float mt1 = fmaxf(fmaxf(S1_a, S3_a), fmaxf(S1_b, S3_b));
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
                    smem.u.kv.a_sc[q_r][h0] = a0_sc;
                    smem.u.kv.a_sc[q_r][h1] = a1_sc;
                }
                float pr0a = (S0_a == -INFINITY) ? 0.0f : exp2f(S0_a - m0);
                float pr1a = (S1_a == -INFINITY) ? 0.0f : exp2f(S1_a - m1);
                float pr2a = (S2_a == -INFINITY) ? 0.0f : exp2f(S2_a - m0);
                float pr3a = (S3_a == -INFINITY) ? 0.0f : exp2f(S3_a - m1);
                float pr0b = (S0_b == -INFINITY) ? 0.0f : exp2f(S0_b - m0);
                float pr1b = (S1_b == -INFINITY) ? 0.0f : exp2f(S1_b - m1);
                float pr2b = (S2_b == -INFINITY) ? 0.0f : exp2f(S2_b - m0);
                float pr3b = (S3_b == -INFINITY) ? 0.0f : exp2f(S3_b - m1);

                smem.u.kv.sP_T[q_r][h0][group_id]      = __float2half_rn(pr0a);
                smem.u.kv.sP_T[q_r][h1][group_id]      = __float2half_rn(pr1a);
                smem.u.kv.sP_T[q_r][h0][group_id + 8]  = __float2half_rn(pr2a);
                smem.u.kv.sP_T[q_r][h1][group_id + 8]  = __float2half_rn(pr3a);
                smem.u.kv.sP_T[q_r][h0][group_id + 16] = __float2half_rn(pr0b);
                smem.u.kv.sP_T[q_r][h1][group_id + 16] = __float2half_rn(pr1b);
                smem.u.kv.sP_T[q_r][h0][group_id + 24] = __float2half_rn(pr2b);
                smem.u.kv.sP_T[q_r][h1][group_id + 24] = __float2half_rn(pr3b);

                float lt0 = (pr0a + pr2a) + (pr0b + pr2b);
                float lt1 = (pr1a + pr3a) + (pr1b + pr3b);
                #pragma unroll
                for (int o = 4; o <= 16; o <<= 1) {
                    lt0 += __shfl_xor_sync(0xffffffffu, lt0, o);
                    lt1 += __shfl_xor_sync(0xffffffffu, lt1, o);
                }
                l0 = l0 * a0_sc + lt0;
                l1 = l1 * a1_sc + lt1;
            }
            dequant_32x256_mq(smem.u.kv.raw_v[cur], smem.u.kv.vs[cur], smem.u.kv.sKV, tid);
            __syncthreads(); // BARRIER 3 of 4: sKV(V) + sP_T + a_sc ready!

            if (my_vmask != 0u) {
                if (d_half == 1) {
                    a0_sc = smem.u.kv.a_sc[q_r][h0];
                    a1_sc = smem.u.kv.a_sc[q_r][h1];
                }
                uint32_t pb0, pb1, pb2, pb3;
                uint32_t paddr0 = smem_u32(&smem.u.kv.sP_T[q_r][b_ld_row][b_ld_half * 8]);
                uint32_t paddr1 = smem_u32(&smem.u.kv.sP_T[q_r][b_ld_row][16 + b_ld_half * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(pb0), "=r"(pb1) : "r"(paddr0));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(pb2), "=r"(pb3) : "r"(paddr1));

                const int ch_base = d_half * 16;
                #pragma unroll
                for (int db = 0; db < 8; ++db) {
                    acc[db][0] *= a0_sc; acc[db][1] *= a1_sc;
                    acc[db][2] *= a0_sc; acc[db][3] *= a1_sc;
                    int ch = ch_base + db * 2 + a_ld_half;
                    uint32_t a0, a1, a2, a3;
                    uint32_t vaddr0 = smem_u32(&smem.u.kv.sKV[a_ld_row][swz_mq_col(a_ld_row, ch)]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a2), "=r"(a1), "=r"(a3) : "r"(vaddr0));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[db][0]), "+f"(acc[db][1]), "+f"(acc[db][2]), "+f"(acc[db][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(pb0), "r"(pb1)
                    );
                    uint32_t b0, b1, b2, b3;
                    uint32_t vaddr1 = smem_u32(&smem.u.kv.sKV[16 + a_ld_row][swz_mq_col(16 + a_ld_row, ch)]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(b0), "=r"(b2), "=r"(b1), "=r"(b3) : "r"(vaddr1));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(acc[db][0]), "+f"(acc[db][1]), "+f"(acc[db][2]), "+f"(acc[db][3])
                        : "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(pb2), "r"(pb3)
                    );
                }
            }
            if (has_nxt) {
                asm volatile("cp.async.wait_group 0;\n");
            }
            __syncthreads(); // BARRIER 4 of 4: P@V done AND nxt raw_k/v ready!
        }
    } else if (my_q_valid) {
        // ====================================================================
        // LOW-OVERLAP FALLBACK: 4 independent 2-warp pairs using hardware
        // named barriers (bar.sync q_r+1, 64) on u.ind[q_r] -> 0 idle warps!
        // ====================================================================
        PrefillSplitDSmem& ps = smem.u.ind[q_r];
        __half (*my_sKV)[72] = ps.sKV[d_half];
        const int32_t* idx_row = topk_indices + (int64_t)my_q * si_m + (int64_t)kv_head * si_g;
        const int32_t* r2t_row = req_to_token + (int64_t)my_req_idx * req_stride;
        const int l_tk = lane_id >> 1;
        const int l_hf = lane_id & 1;
        const int w_byte_base = d_half * 64;
        const int w_sc_base   = d_half * 8;
        auto sync_pair = [&]() {
            if (q_r == 0)      asm volatile("bar.sync 1, 64;\n");
            else if (q_r == 1) asm volatile("bar.sync 2, 64;\n");
            else if (q_r == 2) asm volatile("bar.sync 3, 64;\n");
            else               asm volatile("bar.sync 4, 64;\n");
        };

        for (int tile_start = 0; tile_start < my_row_limit; tile_start += 16) {
            if (d_half == 0) {
                int64_t sl_lane = -1;
                if (lane_id < 16) {
                    int ki = tile_start + lane_id;
                    int pos = (ki < my_row_limit) ? __ldg(idx_row + ki) : -1;
                    sl_lane = (pos >= 0 && pos < my_kv_len) ? static_cast<int64_t>(__ldg(r2t_row + pos)) : -1;
                    ps.slots[lane_id] = sl_lane;
                }
                uint32_t vmask = __ballot_sync(0xffffffffu, lane_id < 16 && sl_lane >= 0);
                if (lane_id == 0) ps.valid_mask = vmask;
            }
            sync_pair();
            uint32_t valid_mask = ps.valid_mask;
            if (valid_mask == 0u) continue;

            int64_t my_sl = ps.slots[l_tk];
            bool my_valid = (my_sl >= 0);
            bool my_uva = my_valid && (my_sl >= n_gpu_slots && k_codes_host != nullptr);
            int64_t my_row_off = my_valid ? ((my_uva ? (my_sl - n_gpu_slots) : my_sl) * num_kv_heads + kv_head) : 0;

            auto issue_slice = [&](const uint8_t* c_gpu, const uint8_t* c_host, int s64, int stg) {
                uint8_t* dst = &ps.raw_c[d_half][stg][l_tk][l_hf * 16];
                if (!my_valid) *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                else if (!my_uva) cp_async16_cg(dst, c_gpu + my_row_off * 128 + w_byte_base + s64 * 32 + l_hf * 16, true);
                else *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(c_host + my_row_off * 128 + w_byte_base + s64 * 32 + l_hf * 16);
            };

            if (lane_id < 16) {
                int64_t sc_sl = ps.slots[lane_id];
                bool sc_v = (sc_sl >= 0);
                bool sc_u = sc_v && (sc_sl >= n_gpu_slots && k_scales_host != nullptr);
                int64_t sc_off = sc_v ? ((sc_u ? (sc_sl - n_gpu_slots) : sc_sl) * num_kv_heads + kv_head) : 0;
                if (d_half == 0) {
                    if (!sc_v) *reinterpret_cast<uint4*>(&ps.ks[lane_id][0]) = make_uint4(0u, 0u, 0u, 0u);
                    else if (!sc_u) cp_async16_cg(&ps.ks[lane_id][0], k_scales_gpu + sc_off * 16, true);
                    else *reinterpret_cast<uint4*>(&ps.ks[lane_id][0]) = *reinterpret_cast<const uint4*>(k_scales_host + sc_off * 16);
                } else {
                    if (!sc_v) *reinterpret_cast<uint4*>(&ps.vs[lane_id][0]) = make_uint4(0u, 0u, 0u, 0u);
                    else if (!sc_u) cp_async16_cg(&ps.vs[lane_id][0], v_scales_gpu + sc_off * 16, true);
                    else *reinterpret_cast<uint4*>(&ps.vs[lane_id][0]) = *reinterpret_cast<const uint4*>(v_scales_host + sc_off * 16);
                }
            }
            issue_slice(k_codes_gpu, k_codes_host, 0, 0);
            asm volatile("cp.async.commit_group;\n");
            issue_slice(k_codes_gpu, k_codes_host, 1, 1);
            asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;\n");
            sync_pair();

            float S0 = 0.f, S1 = 0.f, S2 = 0.f, S3 = 0.f;
            #pragma unroll
            for (int s64 = 0; s64 < 2; ++s64) {
                if (s64 == 1) {
                    issue_slice(v_codes_gpu, v_codes_host, 0, 0);
                    asm volatile("cp.async.commit_group;\ncp.async.wait_group 1;\n");
                    __syncwarp();
                }
                dequant_32dims_smem_to_f16_smem(
                    &ps.raw_c[d_half][s64][l_tk][l_hf * 16],
                    ps.ks[l_tk][w_sc_base + s64 * 4 + l_hf * 2],
                    ps.ks[l_tk][w_sc_base + s64 * 4 + l_hf * 2 + 1],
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
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                 : "+f"(S0), "+f"(S1), "+f"(S2), "+f"(S3)
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(q_frag[qk][0]), "r"(q_frag[qk][1]));
                }
                __syncwarp();
            }

            if (d_half == 1) {
                ps.sS1[group_id][h0] = S0; ps.sS1[group_id][h1] = S1;
                ps.sS1[group_id + 8][h0] = S2; ps.sS1[group_id + 8][h1] = S3;
                issue_slice(v_codes_gpu, v_codes_host, 1, 1);
                asm volatile("cp.async.commit_group;\n");
            }
            sync_pair();

            float a0_sc, a1_sc;
            if (d_half == 0) {
                S0 += ps.sS1[group_id][h0]; S1 += ps.sS1[group_id][h1];
                S2 += ps.sS1[group_id + 8][h0]; S3 += ps.sS1[group_id + 8][h1];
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
                if (group_id == 0) { ps.a_sc[h0] = a0_sc; ps.a_sc[h1] = a1_sc; }
                float pr0 = (S0 == -INFINITY) ? 0.0f : exp2f(S0 - m0);
                float pr1 = (S1 == -INFINITY) ? 0.0f : exp2f(S1 - m1);
                float pr2 = (S2 == -INFINITY) ? 0.0f : exp2f(S2 - m0);
                float pr3 = (S3 == -INFINITY) ? 0.0f : exp2f(S3 - m1);
                ps.sP_T[h0][group_id] = __float2half_rn(pr0); ps.sP_T[h1][group_id] = __float2half_rn(pr1);
                ps.sP_T[h0][group_id + 8] = __float2half_rn(pr2); ps.sP_T[h1][group_id + 8] = __float2half_rn(pr3);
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
            sync_pair();

            if (d_half == 1) { a0_sc = ps.a_sc[h0]; a1_sc = ps.a_sc[h1]; }
            uint32_t pb0, pb1;
            uint32_t paddr = smem_u32(&ps.sP_T[b_ld_row][b_ld_half * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(pb0), "=r"(pb1) : "r"(paddr));

            #pragma unroll
            for (int s64 = 0; s64 < 2; ++s64) {
                if (s64 == 0) asm volatile("cp.async.wait_group 1;\n");
                else          asm volatile("cp.async.wait_group 0;\n");
                __syncwarp();
                dequant_32dims_smem_to_f16_smem(
                    &ps.raw_c[d_half][s64][l_tk][l_hf * 16],
                    ps.vs[l_tk][w_sc_base + s64 * 4 + l_hf * 2],
                    ps.vs[l_tk][w_sc_base + s64 * 4 + l_hf * 2 + 1],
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
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                 : "+f"(acc[db][0]), "+f"(acc[db][1]), "+f"(acc[db][2]), "+f"(acc[db][3])
                                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(pb0), "r"(pb1));
                }
                __syncwarp();
            }
        }
    }

    __syncthreads();
    if (d_half == 0 && group_id == 0) {
        smem.u.kv.a_sc[q_r][h0] = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        smem.u.kv.a_sc[q_r][h1] = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    }
    __syncthreads();

    if (my_q_valid) {
        const float inv_l0 = smem.u.kv.a_sc[q_r][h0];
        const float inv_l1 = smem.u.kv.a_sc[q_r][h1];
        __nv_bfloat16* out_h0 = Out + ((int64_t)my_q * H_q + kv_head * 8 + h0) * 256 + d_half * 128;
        __nv_bfloat16* out_h1 = Out + ((int64_t)my_q * H_q + kv_head * 8 + h1) * 256 + d_half * 128;
        const __nv_bfloat16* g_h0 = (gate_ptr != nullptr) ? (gate_ptr + (int64_t)my_q * g_st_m + (int64_t)(kv_head * 8 + h0) * g_st_h + d_half * 128) : nullptr;
        const __nv_bfloat16* g_h1 = (gate_ptr != nullptr) ? (gate_ptr + (int64_t)my_q * g_st_m + (int64_t)(kv_head * 8 + h1) * g_st_h + d_half * 128) : nullptr;
        #pragma unroll
        for (int db = 0; db < 8; ++db) {
            int d0 = db * 16 + group_id;
            int d1 = d0 + 8;
            if (gate_ptr != nullptr) {
                float v0 = __bfloat162float(__float2bfloat16_rn(acc[db][0] * inv_l0));
                float v1 = __bfloat162float(__float2bfloat16_rn(acc[db][1] * inv_l1));
                float v2 = __bfloat162float(__float2bfloat16_rn(acc[db][2] * inv_l0));
                float v3 = __bfloat162float(__float2bfloat16_rn(acc[db][3] * inv_l1));
                out_h0[d0] = __float2bfloat16_rn(v0 * pf2_sigmoid_f32(__bfloat162float(g_h0[d0])));
                out_h1[d0] = __float2bfloat16_rn(v1 * pf2_sigmoid_f32(__bfloat162float(g_h1[d0])));
                out_h0[d1] = __float2bfloat16_rn(v2 * pf2_sigmoid_f32(__bfloat162float(g_h0[d1])));
                out_h1[d1] = __float2bfloat16_rn(v3 * pf2_sigmoid_f32(__bfloat162float(g_h1[d1])));
            } else {
                out_h0[d0] = __float2bfloat16_rn(acc[db][0] * inv_l0);
                out_h1[d0] = __float2bfloat16_rn(acc[db][1] * inv_l1);
                out_h0[d1] = __float2bfloat16_rn(acc[db][2] * inv_l0);
                out_h1[d1] = __float2bfloat16_rn(acc[db][3] * inv_l1);
            }
        }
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
    int64_t n_gpu_slots,
    c10::optional<torch::Tensor> output_gate = c10::nullopt
) {
    int total_q = q.size(0);
    int num_kv_heads = k_codes.size(1);
    int batch = cu_q.size(0) - 1;
    int topk = topk_indices.size(-1);
    int64_t si_m = topk_indices.stride(0);
    int64_t si_g = (topk_indices.dim() == 3) ? topk_indices.stride(1) : 0;
    auto out = torch::empty_like(q);
    if (total_q == 0 || batch == 0) return out;

    const __nv_bfloat16* gate_ptr = nullptr;
    int64_t g_st_m = 0, g_st_h = 0;
    if (output_gate.has_value() && output_gate->defined() && output_gate->numel() > 0) {
        const auto& gt = *output_gate;
        if (gt.scalar_type() == torch::kBFloat16 && gt.stride(-1) == 1) {
            gate_ptr = reinterpret_cast<const __nv_bfloat16*>(gt.data_ptr());
            g_st_m = gt.stride(0);
            g_st_h = (gt.dim() == 3) ? gt.stride(1) : 256;
        }
    }

    auto stream = at::cuda::getCurrentCUDAStream();
    if (total_q >= 64) {
        static bool g_mq_cfg = false;
        if (!g_mq_cfg) {
            cudaFuncSetAttribute(
                sm89_qsa_prefill_nvfp4_multiq_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(sizeof(MultiQPrefillSmem))
            );
            cudaFuncSetAttribute(
                sm89_qsa_prefill_nvfp4_multiq_kernel,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100
            );
            g_mq_cfg = true;
        }
        int num_q_groups = (total_q + 3) >> 2;
        sm89_qsa_prefill_nvfp4_multiq_kernel<<<dim3(num_q_groups, num_kv_heads), 256, sizeof(MultiQPrefillSmem), stream>>>(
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
            static_cast<float>(softmax_scale * LOG2E),
            gate_ptr, g_st_m, g_st_h
        );
    } else {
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
            static_cast<float>(softmax_scale * LOG2E),
            nullptr, 3, gate_ptr, g_st_m, g_st_h
        );
    }
    return out;
}

// ============================================================================
// P1 v2 Zero-Spill QSA Prefill (BQ=8 + STEAL2, STRICT STACK: 0!)
//   - 1-Warp-Per-Query Zero-Division Schedule (qsa_sched_bq8_v2_k)
//   - Dual-Tier GPU + Lazy-Host UVA NVFP4 -> Contiguous FP16 Dequant
//   - 2Q/Warp Full-D=256 Hybrid-Q (sQ_hi 16KB), Cross-k Ring-Buffer QK,
//     4-Step Ring-Buffer PV, Branchless MUFU.EX2, Zero-DRAM 2-Pair STEAL2,
//     Zero-BC Padded Epilogue, and Zero-Sync Per-Group Fallback!
// ============================================================================
static constexpr int PF2_MAX_SH_8  = 2048;
static constexpr int PF2_MAX_SUB_8 = 1024;

__device__ __forceinline__ int pf2_swz_h(int tk, int ch8) {
    return ((ch8 ^ (tk & 7)) * 8);
}

__device__ __forceinline__ void pf2_sync_64(int id) {
    if (id == 0) asm volatile("bar.sync 1, 64;\n" ::: "memory");
    else         asm volatile("bar.sync 2, 64;\n" ::: "memory");
}

__device__ __forceinline__ void pf2_cp_async16_cg(void* dst, const void* src, bool pred) {
    uint32_t smem_addr = smem_u32(dst);
    int src_bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(src), "r"(src_bytes));
}

__device__ __forceinline__ uint32_t pf2_gray_inv4(uint32_t x) {
    x ^= (x >> 2);
    x ^= (x >> 1);
    return x & 0xFu;
}

__device__ __forceinline__ uint4 pf2_decode_8fp4_1mul(uint32_t w, __half2 hs) {
    uint32_t u04 = ((w << 12) & 0x80008000u) | ((w << 9) & 0x0E000E00u);
    uint32_t u15 = ((w << 8)  & 0x80008000u) | ((w << 5) & 0x0E000E00u);
    uint32_t u26 = ((w << 4)  & 0x80008000u) | ((w << 1) & 0x0E000E00u);
    uint32_t u37 = ( w        & 0x80008000u) | ((w >> 3) & 0x0E000E00u);
    __half2 h04 = __hmul2(*reinterpret_cast<__half2*>(&u04), hs);
    __half2 h15 = __hmul2(*reinterpret_cast<__half2*>(&u15), hs);
    __half2 h26 = __hmul2(*reinterpret_cast<__half2*>(&u26), hs);
    __half2 h37 = __hmul2(*reinterpret_cast<__half2*>(&u37), hs);
    uint32_t r04 = *reinterpret_cast<uint32_t*>(&h04), r15 = *reinterpret_cast<uint32_t*>(&h15);
    uint32_t r26 = *reinterpret_cast<uint32_t*>(&h26), r37 = *reinterpret_cast<uint32_t*>(&h37);
    return make_uint4(__byte_perm(r04, r15, 0x5410u), __byte_perm(r26, r37, 0x5410u),
                      __byte_perm(r04, r15, 0x7632u), __byte_perm(r26, r37, 0x7632u));
}

__device__ __forceinline__ uint4 pf2_decode_8fp4_2mul(uint32_t w, __half2 hs16) {
    const __half2 c1024 = __float2half2_rn(1024.0f);
    uint32_t u04 = ((w << 12) & 0x80008000u) | ((w << 9) & 0x0E000E00u);
    uint32_t u15 = ((w << 8)  & 0x80008000u) | ((w << 5) & 0x0E000E00u);
    uint32_t u26 = ((w << 4)  & 0x80008000u) | ((w << 1) & 0x0E000E00u);
    uint32_t u37 = ( w        & 0x80008000u) | ((w >> 3) & 0x0E000E00u);
    __half2 h04 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&u04), c1024), hs16);
    __half2 h15 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&u15), c1024), hs16);
    __half2 h26 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&u26), c1024), hs16);
    __half2 h37 = __hmul2(__hmul2(*reinterpret_cast<__half2*>(&u37), c1024), hs16);
    uint32_t r04 = *reinterpret_cast<uint32_t*>(&h04), r15 = *reinterpret_cast<uint32_t*>(&h15);
    uint32_t r26 = *reinterpret_cast<uint32_t*>(&h26), r37 = *reinterpret_cast<uint32_t*>(&h37);
    return make_uint4(__byte_perm(r04, r15, 0x5410u), __byte_perm(r26, r37, 0x5410u),
                      __byte_perm(r04, r15, 0x7632u), __byte_perm(r26, r37, 0x7632u));
}

__device__ __forceinline__ void pf2_decode_16fp4_opt(uint2 c8, uint8_t sc_byte, uint4& o0, uint4& o1) {
    float sc = e4m3_to_f32(sc_byte);
    if (fabsf(sc) < 3.99f) {
        __half2 hs = __float2half2_rn(sc * 16384.0f);
        o0 = pf2_decode_8fp4_1mul(c8.x, hs); o1 = pf2_decode_8fp4_1mul(c8.y, hs);
    } else {
        __half2 hs16 = __float2half2_rn(sc * 16.0f);
        o0 = pf2_decode_8fp4_2mul(c8.x, hs16); o1 = pf2_decode_8fp4_2mul(c8.y, hs16);
    }
}

__global__ void qsa_sched_bq8_v2_k(
    const int32_t* __restrict__ topk_indices,
    const int32_t* __restrict__ cu_q,
    const int32_t* __restrict__ cu_kv,
    const int32_t* __restrict__ kv_lens,
    int32_t*  __restrict__ sh_blks,  uint32_t* __restrict__ sh_masks,  int32_t* __restrict__ n_sh_out,
    int32_t*  __restrict__ sub_blks, uint16_t* __restrict__ sub_masks, int32_t* __restrict__ n_sub_out,
    int32_t*  __restrict__ g_status, uint8_t*  __restrict__ g_work,
    int total_q, int batch, int total_kv_b1, int topk, int64_t tk_stride
) {
    constexpr int HT_SIZE = 4096;
    constexpr int HT_MASK = HT_SIZE - 1;
    extern __shared__ uint32_t pf2_sched_smem[];
    uint32_t* ht_key  = pf2_sched_smem;
    uint32_t* ht_mask = pf2_sched_smem + HT_SIZE;
    __shared__ int s_cnt[16], s_n_sh, s_n_sub[4], s_ovf, s_seq_ok, s_kv_off, s_kv_len, s_q_start, s_q_end;

    const int g = blockIdx.x, tid = threadIdx.x;
    const int q_base = g * 8;

    for (int i = tid; i < HT_SIZE; i += 256) { ht_key[i] = 0xFFFFFFFFu; ht_mask[i] = 0u; }
    if (tid < 16) s_cnt[tid] = 0;
    if (tid < 4)  s_n_sub[tid] = 0;
    if (tid == 0) {
        s_n_sh = 0; s_ovf = 0; s_seq_ok = 1;
        if (batch == 1) {
            s_q_start = 0; s_q_end = total_q;
            s_kv_off = 0; s_kv_len = kv_lens[0];
        } else {
            int lo = 0, hi = batch;
            while (lo + 1 < hi) {
                int mid = (lo + hi) >> 1;
                if (cu_q[mid] <= q_base) lo = mid; else hi = mid;
            }
            if (min(q_base + 8, total_q) > cu_q[lo + 1]) s_seq_ok = 0;
            s_q_start = cu_q[lo]; s_q_end = cu_q[lo + 1];
            s_kv_off = cu_kv[lo]; s_kv_len = kv_lens[lo];
        }
    }
    __syncthreads();

    if (!s_seq_ok) {
        if (tid == 0) {
            g_status[g] = 1; g_work[g] = 0; n_sh_out[g] = 0;
            for (int w = 0; w < 4; ++w) n_sub_out[g * 4 + w] = 0;
        }
        return;
    }

    auto ht_ins = [&](uint32_t blk, uint32_t mbit) -> bool {
        uint32_t slot = ((blk * 2654435761u) >> 20) & HT_MASK;
        #pragma unroll 1
        for (int probe = 0; probe < 128; ++probe) {
            uint32_t prev = atomicCAS(&ht_key[slot], 0xFFFFFFFFu, blk);
            if (prev == 0xFFFFFFFFu || prev == blk) { atomicOr(&ht_mask[slot], mbit); return true; }
            slot = (slot + 1u) & HT_MASK;
        }
        return false;
    };

    const int kv_off = s_kv_off, kv_len = s_kv_len;
    const int q_start = s_q_start, q_end = s_q_end;
    const int qi = tid >> 5;
    const int lane = tid & 31;
    const int mq = q_base + qi;
    if (mq < total_q) {
        const int visible = (mq - q_start) + kv_len - (q_end - q_start) + 1;
        const int row_limit = min(topk, visible);
        const int lim4 = row_limit & ~3;
        const int32_t* tk_row = topk_indices + (int64_t)mq * tk_stride;
        bool ok = true;
        // 4-token aligned fast path: 4x fewer hash probes & atomics!
        for (int k = lane * 4; k < lim4; k += 128) {
            int p0 = __ldg(tk_row + k), p1 = __ldg(tk_row + k + 1), p2 = __ldg(tk_row + k + 2), p3 = __ldg(tk_row + k + 3);
            if (p0 >= 0 && (p0 & 3) == 0 && p1 == p0 + 1 && p2 == p0 + 2 && p3 == p0 + 3 && p3 < kv_len) {
                if (!ht_ins(static_cast<uint32_t>(p0 >> 2), 0x01010101u << qi)) { ok = false; break; }
            } else {
                if (p0 >= 0 && p0 < kv_len && !ht_ins(static_cast<uint32_t>(p0 >> 2), 1u << ((p0 & 3) * 8 + qi))) { ok = false; break; }
                if (p1 >= 0 && p1 < kv_len && !ht_ins(static_cast<uint32_t>(p1 >> 2), 1u << ((p1 & 3) * 8 + qi))) { ok = false; break; }
                if (p2 >= 0 && p2 < kv_len && !ht_ins(static_cast<uint32_t>(p2 >> 2), 1u << ((p2 & 3) * 8 + qi))) { ok = false; break; }
                if (p3 >= 0 && p3 < kv_len && !ht_ins(static_cast<uint32_t>(p3 >> 2), 1u << ((p3 & 3) * 8 + qi))) { ok = false; break; }
            }
        }
        if (ok) {
            for (int k = lim4 + lane; k < row_limit; k += 32) {
                int p = __ldg(tk_row + k);
                if (p >= 0 && p < kv_len) {
                    if (!ht_ins(static_cast<uint32_t>(p >> 2), 1u << ((p & 3) * 8 + qi))) { ok = false; break; }
                }
            }
        }
        if (!ok) atomicExch(&s_ovf, 1);
    }
    __syncthreads();

    if (s_ovf) {
        if (tid == 0) {
            g_status[g] = 2; g_work[g] = 0; n_sh_out[g] = 0;
            for (int w = 0; w < 4; ++w) n_sub_out[g * 4 + w] = 0;
        }
        return;
    }

    // Pass 1: count shared blocks into exact 16-bucket Gray-code pmask order + emit private blocks!
    for (int i = tid; i < HT_SIZE; i += 256) {
        uint32_t blk = ht_key[i];
        if (blk == 0xFFFFFFFFu) continue;
        uint32_t m32 = ht_mask[i];
        uint32_t qpres = (m32 | (m32 >> 8) | (m32 >> 16) | (m32 >> 24)) & 0xFFu;
        uint32_t pmask = ((qpres & 0x03u) ? 1u : 0u) | ((qpres & 0x0Cu) ? 2u : 0u)
                       | ((qpres & 0x30u) ? 4u : 0u) | ((qpres & 0xC0u) ? 8u : 0u);
        if (__popc(pmask) >= 2) {
            atomicAdd(&s_cnt[pf2_gray_inv4(pmask)], 1);
        } else if (pmask != 0u) {
            int w = __ffs(pmask) - 1;
            int base_tok = kv_off + static_cast<int>(blk << 2);
            uint16_t sm = static_cast<uint16_t>(
                (((m32 >> (0  + w*2)) & 3u) << 0) | (((m32 >> (8  + w*2)) & 3u) << 2) |
                (((m32 >> (16 + w*2)) & 3u) << 4) | (((m32 >> (24 + w*2)) & 3u) << 6));
            int pos = atomicAdd(&s_n_sub[w], 1);
            if (pos < PF2_MAX_SUB_8) {
                sub_blks[((int64_t)g * 4 + w) * PF2_MAX_SUB_8 + pos] = base_tok;
                sub_masks[((int64_t)g * 4 + w) * PF2_MAX_SUB_8 + pos] = sm;
            } else atomicExch(&s_ovf, 1);
        }
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        for (int b = 0; b < 16; ++b) {
            int c = s_cnt[b];
            s_cnt[b] = off;
            off += c;
        }
        if (off > PF2_MAX_SH_8) s_ovf = 1;
        s_n_sh = off;
    }
    __syncthreads();

    if (s_ovf) {
        if (tid == 0) {
            g_status[g] = 3; g_work[g] = 0; n_sh_out[g] = 0;
            for (int w = 0; w < 4; ++w) n_sub_out[g * 4 + w] = 0;
        }
        return;
    }

    // Pass 2: scatter shared blocks in exact Gray-code pmask order (minimizes masked MMA waste!)
    int32_t*  my_sh_b = sh_blks  + (int64_t)g * PF2_MAX_SH_8;
    uint32_t* my_sh_m = sh_masks + (int64_t)g * PF2_MAX_SH_8;
    for (int i = tid; i < HT_SIZE; i += 256) {
        uint32_t blk = ht_key[i];
        if (blk == 0xFFFFFFFFu) continue;
        uint32_t m32 = ht_mask[i];
        uint32_t qpres = (m32 | (m32 >> 8) | (m32 >> 16) | (m32 >> 24)) & 0xFFu;
        uint32_t pmask = ((qpres & 0x03u) ? 1u : 0u) | ((qpres & 0x0Cu) ? 2u : 0u)
                       | ((qpres & 0x30u) ? 4u : 0u) | ((qpres & 0xC0u) ? 8u : 0u);
        if (__popc(pmask) < 2) continue;
        int out_pos = atomicAdd(&s_cnt[pf2_gray_inv4(pmask)], 1);
        if (out_pos < PF2_MAX_SH_8) {
            my_sh_b[out_pos] = kv_off + static_cast<int>(blk << 2);
            my_sh_m[out_pos] = m32;
        }
    }
    __syncthreads();

    if (tid == 0) {
        g_status[g] = 0;
        n_sh_out[g] = s_n_sh;
        int a0 = s_n_sub[0], a1 = s_n_sub[1], a2 = s_n_sub[2], a3 = s_n_sub[3];
        n_sub_out[g * 4 + 0] = a0; n_sub_out[g * 4 + 1] = a1;
        n_sub_out[g * 4 + 2] = a2; n_sub_out[g * 4 + 3] = a3;
        auto cs = [](int& a, int& b) { int lo = min(a, b), hi = max(a, b); a = lo; b = hi; };
        cs(a0, a1); cs(a2, a3); cs(a0, a2); cs(a1, a3); cs(a1, a2);
        int eff_p2 = max((a3 + a0) >> 1, (a2 + a1) >> 1);
        g_work[g] = static_cast<uint8_t>(min(63, (s_n_sh + eff_p2) >> 5));
    }
}

__global__ void qsa_sort_lpt64_v2_k(
    const uint8_t* __restrict__ g_work,
    int32_t* __restrict__ g_order,
    int num_g
) {
    __shared__ int s_cnt[64];
    const int tid = threadIdx.x;
    if (tid < 64) s_cnt[tid] = 0;
    __syncthreads();

    for (int g = tid; g < num_g; g += 256) {
        int b = 63 - static_cast<int>(g_work[g]);
        atomicAdd(&s_cnt[b], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        for (int b = 0; b < 64; ++b) { int c = s_cnt[b]; s_cnt[b] = off; off += c; }
    }
    __syncthreads();

    for (int i = tid; i < num_g; i += 256) {
        int g = num_g - 1 - i;
        int b = 63 - static_cast<int>(g_work[g]);
        int pos = atomicAdd(&s_cnt[b], 1);
        g_order[pos] = g;
    }
}

__global__ void dequant_nvfp4_kv_f16_v2_k(
    const uint8_t* __restrict__ k_codes_gpu, const uint8_t* __restrict__ k_scales_gpu,
    const uint8_t* __restrict__ v_codes_gpu, const uint8_t* __restrict__ v_scales_gpu,
    const uint8_t* __restrict__ k_codes_host, const uint8_t* __restrict__ k_scales_host,
    const uint8_t* __restrict__ v_codes_host, const uint8_t* __restrict__ v_scales_host,
    int64_t n_gpu_slots,
    const int32_t* __restrict__ req_to_token, const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ cu_kv,
    __half* __restrict__ K_f16, __half* __restrict__ V_f16,
    int batch, int total_kv, int H_kv, int r2t_stride
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total_work = total_kv * H_kv * 16;
    if (tid >= total_work) return;
    int g16 = tid & 15;
    int tmp = tid >> 4;
    int kv_head = tmp % H_kv;
    int kv_pos = tmp / H_kv;

    int b = 0, tok_in_seq = kv_pos;
    if (batch > 1) {
        int lo = 0, hi = batch;
        while (lo + 1 < hi) {
            int mid = (lo + hi) >> 1;
            if (cu_kv[mid] <= kv_pos) lo = mid; else hi = mid;
        }
        b = lo;
        tok_in_seq = kv_pos - cu_kv[b];
    }
    int64_t slot = static_cast<int64_t>(__ldg(req_to_token + (int64_t)req_indices[b] * r2t_stride + tok_in_seq));
    int64_t o_base = ((int64_t)kv_head * total_kv + kv_pos) * 256 + g16 * 16;
    if (slot < 0) {
        uint4 z = {0, 0, 0, 0};
        *reinterpret_cast<uint4*>(K_f16 + o_base)     = z;
        *reinterpret_cast<uint4*>(K_f16 + o_base + 8) = z;
        *reinterpret_cast<uint4*>(V_f16 + o_base)     = z;
        *reinterpret_cast<uint4*>(V_f16 + o_base + 8) = z;
        return;
    }
    const bool on_gpu = (slot < n_gpu_slots) || (k_codes_host == nullptr);
    const int64_t adj_slot = on_gpu ? slot : (slot - n_gpu_slots);
    const uint8_t* kc_src = on_gpu ? k_codes_gpu  : k_codes_host;
    const uint8_t* ks_src = on_gpu ? k_scales_gpu : k_scales_host;
    const uint8_t* vc_src = on_gpu ? v_codes_gpu  : v_codes_host;
    const uint8_t* vs_src = on_gpu ? v_scales_gpu : v_scales_host;

    int64_t c_base = (adj_slot * H_kv + kv_head) * 128 + g16 * 8;
    int64_t s_idx  = (adj_slot * H_kv + kv_head) * 16 + g16;

    uint4 o0, o1;
    pf2_decode_16fp4_opt(__ldg(reinterpret_cast<const uint2*>(kc_src + c_base)), __ldg(ks_src + s_idx), o0, o1);
    *reinterpret_cast<uint4*>(K_f16 + o_base)     = o0;
    *reinterpret_cast<uint4*>(K_f16 + o_base + 8) = o1;

    pf2_decode_16fp4_opt(__ldg(reinterpret_cast<const uint2*>(vc_src + c_base)), __ldg(vs_src + s_idx), o0, o1);
    *reinterpret_cast<uint4*>(V_f16 + o_base)     = o0;
    *reinterpret_cast<uint4*>(V_f16 + o_base + 8) = o1;
}

struct PF2Smem {
    alignas(16) __half sQ_hi[4][16][128]; // 16 KB (preserved across all phases!)
    union {
        alignas(16) __half q_tmp[4][16][128];
        struct {
            alignas(16) __half sK[32][256]; // 16 KB
            alignas(16) __half sV[32][256]; // 16 KB
        } sh;
        alignas(16) __half p2[4][2][16][128]; // 32 KB (8 KB/warp -> also obuf & O_h!)
    } u;
    int32_t kp_off[2][32];  // 256 B
    uint8_t tok_m[2][32];   // 64 B
    float2  ml_exch[2][16]; // 256 B
};

__global__ void __launch_bounds__(128, 2)
sm89_qsa_prefill_nvfp4_bq8_steal2_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __half* __restrict__ K_f16, const __half* __restrict__ V_f16,
    const int32_t* __restrict__ sh_blks,  const uint32_t* __restrict__ sh_masks,  const int32_t* __restrict__ n_sh_in,
    const int32_t* __restrict__ sub_blks, const uint16_t* __restrict__ sub_masks, const int32_t* __restrict__ n_sub_in,
    const int32_t* __restrict__ g_status, const int32_t*  __restrict__ g_order,
    __nv_bfloat16* __restrict__ Out,
    int total_q, int total_kv, int H_kv, float scale_log2, int num_g,
    const __nv_bfloat16* __restrict__ gate_ptr = nullptr,
    int64_t g_st_m = 0,
    int64_t g_st_h = 0
) {
    const int g       = (gridDim.y > 1) ? g_order[blockIdx.x] : g_order[blockIdx.x / H_kv];
    const int kv_head = (gridDim.y > 1) ? blockIdx.y          : (blockIdx.x % H_kv);
    if (g < 0 || g >= num_g || g_status[g] != 0) return;

    extern __shared__ char smem_bytes[];
    PF2Smem& smem = *reinterpret_cast<PF2Smem*>(smem_bytes);

    const int tid = threadIdx.x;
    const int qp = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int t4 = lane_id & 3;
    const int H_q = H_kv * 8;
    const int q_base = g * 8;

    const int mq_even = q_base + qp * 2;
    const int mq_odd  = mq_even + 1;
    const bool v_even = (mq_even < total_q);
    const bool v_odd  = (mq_odd  < total_q);

    {
        const int r_lo = lane_id >> 4, c_init = (lane_id & 15) * 8;
        #pragma unroll 1
        for (int p = 0; p < 8; ++p) {
            int row = p * 2 + r_lo;
            int mq = (row < 8) ? mq_even : mq_odd;
            bool vq = (row < 8) ? v_even : v_odd;
            int h = row & 7;
            __half* dst_lo = &smem.u.q_tmp[qp][row][pf2_swz_h(row, c_init >> 3)];
            __half* dst_hi = &smem.sQ_hi[qp][row][pf2_swz_h(row, c_init >> 3)];
            if (vq) {
                const __nv_bfloat16* qptr = Q + ((int64_t)mq * H_q + kv_head * 8 + h) * 256;
                uint4 raw0 = *reinterpret_cast<const uint4*>(qptr + c_init);
                __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&raw0);
                uint32_t out0[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(b0[i]);
                    __half2 h2 = __floats2half2_rn(f.x * scale_log2, f.y * scale_log2);
                    out0[i] = *reinterpret_cast<uint32_t*>(&h2);
                }
                *reinterpret_cast<uint4*>(dst_lo) = *reinterpret_cast<uint4*>(out0);

                uint4 raw1 = *reinterpret_cast<const uint4*>(qptr + 128 + c_init);
                __nv_bfloat162* b1 = reinterpret_cast<__nv_bfloat162*>(&raw1);
                uint32_t out1[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(b1[i]);
                    __half2 h2 = __floats2half2_rn(f.x * scale_log2, f.y * scale_log2);
                    out1[i] = *reinterpret_cast<uint32_t*>(&h2);
                }
                *reinterpret_cast<uint4*>(dst_hi) = *reinterpret_cast<uint4*>(out1);
            } else {
                uint4 z = {0, 0, 0, 0};
                *reinterpret_cast<uint4*>(dst_lo) = z;
                *reinterpret_cast<uint4*>(dst_hi) = z;
            }
        }
        __syncwarp();
    }

    uint32_t q_lo[8][4];
    const int a_r = lane_id & 15, a_h = (lane_id >> 4) & 1;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t addr = smem_u32(&smem.u.q_tmp[qp][a_r][pf2_swz_h(a_r, k * 2 + a_h)]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(q_lo[k][0]), "=r"(q_lo[k][1]), "=r"(q_lo[k][2]), "=r"(q_lo[k][3]) : "r"(addr));
    }
    __syncthreads();

    float acc[32][4];
    #pragma unroll
    for (int d = 0; d < 32; ++d) { acc[d][0] = 0.f; acc[d][1] = 0.f; acc[d][2] = 0.f; acc[d][3] = 0.f; }
    float m_e = -INFINITY, l_e = 0.f;
    float m_o = -INFINITY, l_o = 0.f;

    const __half* K_head = K_f16 + (int64_t)kv_head * total_kv * 256;
    const __half* V_head = V_f16 + (int64_t)kv_head * total_kv * 256;
    const int b_ld_r = lane_id & 7, b_ld_h = (lane_id >> 3) & 1;
    const int vt_ld_r = lane_id & 15;

    // PHASE 1: SHARED BLOCKS (TK=32, Cross-k Ring-Buffer QK, Seamless 4-Step PV!)
    {
        const int n_sh = n_sh_in[g];
        if (n_sh > 0) {
            const int32_t*  my_sh_b = sh_blks  + (int64_t)g * PF2_MAX_SH_8;
            const uint32_t* my_sh_m = sh_masks + (int64_t)g * PF2_MAX_SH_8;
            const int num_tiles = (n_sh + 7) >> 3;
            const int lt0 = tid >> 5, lc = tid & 31;

            auto stage_meta32 = [&](int ti, int stg) {
                if (tid < 32) {
                    int bi = ti * 8 + (tid >> 2), o = tid & 3;
                    int kp = (bi < n_sh) ? (__ldg(my_sh_b + bi) + o) : -1;
                    uint8_t tm = (bi < n_sh) ? static_cast<uint8_t>((__ldg(my_sh_m + bi) >> (o * 8)) & 0xFFu) : 0u;
                    bool v = (kp >= 0 && kp < total_kv && tm != 0u);
                    smem.kp_off[stg][tid] = v ? (kp << 8) : -1;
                    smem.tok_m[stg][tid]  = v ? tm : 0u;
                }
            };
            auto issue32 = [&](__half (*dst)[256], const __half* src_head, int stg) {
                const __half* src_c = src_head + lc * 8;
                #pragma unroll 4
                for (int p = 0; p < 8; ++p) {
                    int tk = lt0 + p * 4;
                    int koff = smem.kp_off[stg][tk];
                    bool v = (koff >= 0);
                    pf2_cp_async16_cg(&dst[tk][pf2_swz_h(tk, lc)], v ? (src_c + koff) : src_c, v);
                }
                asm volatile("cp.async.commit_group;\n");
            };

            stage_meta32(0, 0);
            __syncthreads();
            issue32(smem.u.sh.sK, K_head, 0);
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();

            #pragma unroll 1
            for (int ti = 0; ti < num_tiles; ++ti) {
                const int cur = ti & 1, nxt = cur ^ 1;
                const bool has_nxt = (ti + 1 < num_tiles);
                issue32(smem.u.sh.sV, V_head, cur);
                if (has_nxt) stage_meta32(ti + 1, nxt);

                uint8_t tm_l = smem.tok_m[cur][lane_id];
                uint32_t vm_e = v_even ? __ballot_sync(0xffffffffu, ((tm_l >> (qp * 2)) & 1u) != 0u) : 0u;
                uint32_t vm_o = v_odd  ? __ballot_sync(0xffffffffu, ((tm_l >> (qp * 2 + 1)) & 1u) != 0u) : 0u;
                uint32_t vm_any = vm_e | vm_o;

                uint32_t pr[2][4];
                float a_e = 1.f, a_o = 1.f;

                if (vm_any != 0u) {
                    float S[4][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
                    uint32_t b0[4], b1[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int kr = j * 8 + b_ld_r;
                        uint32_t ka = smem_u32(&smem.u.sh.sK[kr][pf2_swz_h(kr, b_ld_h)]);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[j]), "=r"(b1[j]) : "r"(ka));
                    }
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        int ch_n = (k + 1) * 2 + b_ld_h;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                         : "+f"(S[j][0]), "+f"(S[j][1]), "+f"(S[j][2]), "+f"(S[j][3])
                                         : "r"(q_lo[k][0]), "r"(q_lo[k][1]), "r"(q_lo[k][2]), "r"(q_lo[k][3]), "r"(b0[j]), "r"(b1[j]));
                            int kr = j * 8 + b_ld_r;
                            uint32_t kan = smem_u32(&smem.u.sh.sK[kr][pf2_swz_h(kr, ch_n)]);
                            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[j]), "=r"(b1[j]) : "r"(kan));
                        }
                    }

                    uint32_t qc0, qc1, qc2, qc3, qn0, qn1, qn2, qn3;
                    {
                        uint32_t qa0 = smem_u32(&smem.sQ_hi[qp][a_r][pf2_swz_h(a_r, a_h)]);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                     : "=r"(qc0), "=r"(qc1), "=r"(qc2), "=r"(qc3) : "r"(qa0));
                    }
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        if (k < 7) {
                            uint32_t qan = smem_u32(&smem.sQ_hi[qp][a_r][pf2_swz_h(a_r, (k + 1) * 2 + a_h)]);
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                         : "=r"(qn0), "=r"(qn1), "=r"(qn2), "=r"(qn3) : "r"(qan));
                        }
                        int ch_n = 16 + (k + 1) * 2 + b_ld_h;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                         : "+f"(S[j][0]), "+f"(S[j][1]), "+f"(S[j][2]), "+f"(S[j][3])
                                         : "r"(qc0), "r"(qc1), "r"(qc2), "r"(qc3), "r"(b0[j]), "r"(b1[j]));
                            if (k < 7) {
                                int kr = j * 8 + b_ld_r;
                                uint32_t kan = smem_u32(&smem.u.sh.sK[kr][pf2_swz_h(kr, ch_n)]);
                                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[j]), "=r"(b1[j]) : "r"(kan));
                            }
                        }
                        qc0 = qn0; qc1 = qn1; qc2 = qn2; qc3 = qn3;
                    }

                    float se[8], so[8];
                    float mt_e = -INFINITY, mt_o = -INFINITY;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int tk0 = j * 8 + t4 * 2, tk1 = tk0 + 1;
                        se[j*2+0] = ((vm_e >> tk0) & 1u) ? S[j][0] : -INFINITY;
                        se[j*2+1] = ((vm_e >> tk1) & 1u) ? S[j][1] : -INFINITY;
                        so[j*2+0] = ((vm_o >> tk0) & 1u) ? S[j][2] : -INFINITY;
                        so[j*2+1] = ((vm_o >> tk1) & 1u) ? S[j][3] : -INFINITY;
                        mt_e = fmaxf(mt_e, fmaxf(se[j*2], se[j*2+1]));
                        mt_o = fmaxf(mt_o, fmaxf(so[j*2], so[j*2+1]));
                    }
                    mt_e = fmaxf(mt_e, __shfl_xor_sync(0xffffffffu, mt_e, 1));
                    mt_e = fmaxf(mt_e, __shfl_xor_sync(0xffffffffu, mt_e, 2));
                    mt_o = fmaxf(mt_o, __shfl_xor_sync(0xffffffffu, mt_o, 1));
                    mt_o = fmaxf(mt_o, __shfl_xor_sync(0xffffffffu, mt_o, 2));
                    float me_new = fmaxf(m_e, mt_e), mo_new = fmaxf(m_o, mt_o);
                    float me_safe = (me_new == -INFINITY) ? 0.f : me_new;
                    float mo_safe = (mo_new == -INFINITY) ? 0.f : mo_new;
                    a_e = exp2f(m_e - me_safe);
                    a_o = exp2f(m_o - mo_safe);
                    m_e = me_new; m_o = mo_new;
                    float lte = 0.f, lto = 0.f;
                    #pragma unroll
                    for (int k2 = 0; k2 < 2; ++k2) {
                        int b = k2 * 4;
                        float pe0 = exp2f(se[b+0] - me_safe), pe1 = exp2f(se[b+1] - me_safe);
                        float pe2 = exp2f(se[b+2] - me_safe), pe3 = exp2f(se[b+3] - me_safe);
                        float po0 = exp2f(so[b+0] - mo_safe), po1 = exp2f(so[b+1] - mo_safe);
                        float po2 = exp2f(so[b+2] - mo_safe), po3 = exp2f(so[b+3] - mo_safe);
                        lte += (pe0+pe1)+(pe2+pe3); lto += (po0+po1)+(po2+po3);
                        __half2 ha0=__floats2half2_rn(pe0,pe1), ha1=__floats2half2_rn(po0,po1);
                        __half2 ha2=__floats2half2_rn(pe2,pe3), ha3=__floats2half2_rn(po2,po3);
                        pr[k2][0]=*reinterpret_cast<uint32_t*>(&ha0); pr[k2][1]=*reinterpret_cast<uint32_t*>(&ha1);
                        pr[k2][2]=*reinterpret_cast<uint32_t*>(&ha2); pr[k2][3]=*reinterpret_cast<uint32_t*>(&ha3);
                    }
                    lte += __shfl_xor_sync(0xffffffffu, lte, 1); lte += __shfl_xor_sync(0xffffffffu, lte, 2);
                    lto += __shfl_xor_sync(0xffffffffu, lto, 1); lto += __shfl_xor_sync(0xffffffffu, lto, 2);
                    l_e = l_e * a_e + lte; l_o = l_o * a_o + lto;
                }

                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                if (has_nxt) issue32(smem.u.sh.sK, K_head, nxt);

                if (vm_any != 0u) {
                    uint32_t b0[4], b1[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t va = smem_u32(&smem.u.sh.sV[vt_ld_r][pf2_swz_h(vt_ld_r, i)]);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[i]), "=r"(b1[i]) : "r"(va));
                        acc[i][0] *= a_e; acc[i][1] *= a_e;
                        acc[i][2] *= a_o; acc[i][3] *= a_o;
                    }
                    #pragma unroll
                    for (int d8 = 0; d8 < 32; ++d8) {
                        int s = d8 & 3;
                        if (d8 + 4 < 32) {
                            acc[d8 + 4][0] *= a_e; acc[d8 + 4][1] *= a_e;
                            acc[d8 + 4][2] *= a_o; acc[d8 + 4][3] *= a_o;
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[d8][0]), "+f"(acc[d8][1]), "+f"(acc[d8][2]), "+f"(acc[d8][3])
                                     : "r"(pr[0][0]), "r"(pr[0][1]), "r"(pr[0][2]), "r"(pr[0][3]), "r"(b0[s]), "r"(b1[s]));
                        if (d8 + 4 < 32) {
                            uint32_t van = smem_u32(&smem.u.sh.sV[vt_ld_r][pf2_swz_h(vt_ld_r, d8 + 4)]);
                            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[s]), "=r"(b1[s]) : "r"(van));
                        } else {
                            uint32_t van = smem_u32(&smem.u.sh.sV[16 + vt_ld_r][pf2_swz_h(16 + vt_ld_r, d8 - 28)]);
                            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[s]), "=r"(b1[s]) : "r"(van));
                        }
                    }
                    #pragma unroll
                    for (int d8 = 0; d8 < 32; ++d8) {
                        int s = d8 & 3;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[d8][0]), "+f"(acc[d8][1]), "+f"(acc[d8][2]), "+f"(acc[d8][3])
                                     : "r"(pr[1][0]), "r"(pr[1][1]), "r"(pr[1][2]), "r"(pr[1][3]), "r"(b0[s]), "r"(b1[s]));
                        if (d8 + 4 < 32) {
                            uint32_t van = smem_u32(&smem.u.sh.sV[16 + vt_ld_r][pf2_swz_h(16 + vt_ld_r, d8 + 4)]);
                            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[s]), "=r"(b1[s]) : "r"(van));
                        }
                    }
                }
                if (has_nxt) asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
            }
        }
    }

    auto write_out_bf16 = [&](int target_mq_e, int target_mq_o, bool tv_e, bool tv_o) {
        float inv_le = (l_e > 0.f) ? __frcp_rn(l_e) : 0.f;
        float inv_lo = (l_o > 0.f) ? __frcp_rn(l_o) : 0.f;
        const int c_off = (lane_id & 3) * 32;
        const int h_r = lane_id >> 2;
        __nv_bfloat16 (*obuf)[136] = reinterpret_cast<__nv_bfloat16 (*)[136]>(smem.u.p2[qp]);
        #pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                int d8 = dh * 16 + d;
                int col = d * 8 + t4 * 2;
                *reinterpret_cast<__nv_bfloat162*>(&obuf[group_id][col])     = __floats2bfloat162_rn(acc[d8][0] * inv_le, acc[d8][1] * inv_le);
                *reinterpret_cast<__nv_bfloat162*>(&obuf[group_id + 8][col]) = __floats2bfloat162_rn(acc[d8][2] * inv_lo, acc[d8][3] * inv_lo);
            }
            __syncwarp();
            if (tv_e) {
                __nv_bfloat16* o_dst = Out + ((int64_t)target_mq_e * H_q + kv_head * 8 + h_r) * 256 + dh * 128 + c_off;
                if (gate_ptr != nullptr) {
                    const __nv_bfloat16* g_src = gate_ptr + (int64_t)target_mq_e * g_st_m + (int64_t)(kv_head * 8 + h_r) * g_st_h + dh * 128 + c_off;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        uint4 ov = *reinterpret_cast<const uint4*>(&obuf[h_r][c_off + c * 8]);
                        uint4 gv = *reinterpret_cast<const uint4*>(g_src + c * 8);
                        *reinterpret_cast<uint4*>(o_dst + c * 8) = pf2_apply_gate_u4(ov, gv);
                    }
                } else {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) *reinterpret_cast<uint4*>(o_dst + c * 8) = *reinterpret_cast<const uint4*>(&obuf[h_r][c_off + c * 8]);
                }
            }
            if (tv_o) {
                __nv_bfloat16* o_dst = Out + ((int64_t)target_mq_o * H_q + kv_head * 8 + h_r) * 256 + dh * 128 + c_off;
                if (gate_ptr != nullptr) {
                    const __nv_bfloat16* g_src = gate_ptr + (int64_t)target_mq_o * g_st_m + (int64_t)(kv_head * 8 + h_r) * g_st_h + dh * 128 + c_off;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        uint4 ov = *reinterpret_cast<const uint4*>(&obuf[8 + h_r][c_off + c * 8]);
                        uint4 gv = *reinterpret_cast<const uint4*>(g_src + c * 8);
                        *reinterpret_cast<uint4*>(o_dst + c * 8) = pf2_apply_gate_u4(ov, gv);
                    }
                } else {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) *reinterpret_cast<uint4*>(o_dst + c * 8) = *reinterpret_cast<const uint4*>(&obuf[8 + h_r][c_off + c * 8]);
                }
            }
            __syncwarp();
        }
    };

    // PHASE 2: PRIVATE + CALIBRATED 2-PAIR ZERO-DRAM WORK-STEALING (STRICT STACK: 0!)
    int steal_role = 0, partner_qp = qp, pair_id = 0;
    int own_end_t  = (n_sub_in[g * 4 + qp] + 3) >> 2;
    int h_start_t  = 0, h_end_t = 0;
    {
        int v0 = (n_sub_in[g * 4 + 0] << 2) | 0;
        int v1 = (n_sub_in[g * 4 + 1] << 2) | 1;
        int v2 = (n_sub_in[g * 4 + 2] << 2) | 2;
        int v3 = (n_sub_in[g * 4 + 3] << 2) | 3;
        auto cswap = [](int& a, int& b) { int lo = min(a, b), hi = max(a, b); a = lo; b = hi; };
        cswap(v0, v1); cswap(v2, v3);
        cswap(v0, v2); cswap(v1, v3);
        cswap(v1, v2);
        auto assign_pair = [&](int pid, int dn, int hl, int ndn, int nhl) {
            int diff = ndn - nhl;
            if (diff >= 16 && (q_base + dn * 2 < total_q)) {
                int tot_t = (ndn + 3) >> 2;
                int steal_t = (diff - 8) >> 3;
                if (steal_t < 1) steal_t = 1;
                if (steal_t < tot_t) {
                    int split_t = tot_t - steal_t;
                    if (qp == dn) { steal_role = 1; partner_qp = hl; pair_id = pid; own_end_t = split_t; }
                    else if (qp == hl) { steal_role = 2; partner_qp = dn; pair_id = pid; h_start_t = split_t; h_end_t = tot_t; }
                }
            }
        };
        assign_pair(0, v3 & 3, v0 & 3, v3 >> 2, v0 >> 2);
        assign_pair(1, v2 & 3, v1 & 3, v2 >> 2, v1 >> 2);
    }

    const int lt_p = lane_id >> 4, lc_p = lane_id & 15;
    int cur_target_qp = qp, cur_t_start = 0, cur_t_end = own_end_t;
    bool cur_ve = v_even, cur_vo = v_odd;
    int cur_n_sub = n_sub_in[g * 4 + qp];

    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            if (steal_role != 2) break;
            write_out_bf16(mq_even, mq_odd, v_even, v_odd);
            cur_target_qp = partner_qp;
            cur_t_start   = h_start_t;
            cur_t_end     = h_end_t;
            cur_n_sub     = n_sub_in[g * 4 + partner_qp];
            int d_mq_e = q_base + partner_qp * 2, d_mq_o = d_mq_e + 1;
            cur_ve = (d_mq_e < total_q);
            cur_vo = (d_mq_o < total_q);
            {
                const int r_lo = lane_id >> 4, c_init = (lane_id & 15) * 8;
                #pragma unroll 1
                for (int p = 0; p < 8; ++p) {
                    int row = p * 2 + r_lo;
                    int mq = (row < 8) ? d_mq_e : d_mq_o;
                    bool vq = (row < 8) ? cur_ve : cur_vo;
                    int h = row & 7;
                    __half* dst_lo = &smem.u.p2[qp][0][row][pf2_swz_h(row, c_init >> 3)];
                    if (vq) {
                        const __nv_bfloat16* qptr = Q + ((int64_t)mq * H_q + kv_head * 8 + h) * 256;
                        uint4 raw0 = *reinterpret_cast<const uint4*>(qptr + c_init);
                        __nv_bfloat162* b0 = reinterpret_cast<__nv_bfloat162*>(&raw0);
                        uint32_t out0[4];
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float2 f = __bfloat1622float2(b0[i]);
                            __half2 h2 = __floats2half2_rn(f.x * scale_log2, f.y * scale_log2);
                            out0[i] = *reinterpret_cast<uint32_t*>(&h2);
                        }
                        *reinterpret_cast<uint4*>(dst_lo) = *reinterpret_cast<uint4*>(out0);
                    } else {
                        uint4 z = {0, 0, 0, 0};
                        *reinterpret_cast<uint4*>(dst_lo) = z;
                    }
                }
                __syncwarp();
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    uint32_t addr = smem_u32(&smem.u.p2[qp][0][a_r][pf2_swz_h(a_r, k * 2 + a_h)]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(q_lo[k][0]), "=r"(q_lo[k][1]), "=r"(q_lo[k][2]), "=r"(q_lo[k][3]) : "r"(addr));
                }
                __syncwarp();
            }
            #pragma unroll
            for (int d = 0; d < 32; ++d) { acc[d][0] = 0.f; acc[d][1] = 0.f; acc[d][2] = 0.f; acc[d][3] = 0.f; }
            m_e = -INFINITY; l_e = 0.f;
            m_o = -INFINITY; l_o = 0.f;
        }

        if (cur_t_start < cur_t_end && (cur_ve || cur_vo)) {
            const int32_t*  my_sb = sub_blks  + ((int64_t)g * 4 + cur_target_qp) * PF2_MAX_SUB_8;
            const uint16_t* my_sm = sub_masks + ((int64_t)g * 4 + cur_target_qp) * PF2_MAX_SUB_8;

            auto issue_half = [&](int koff_lane, int off_d, __half (*dst)[128], const __half* src_head) {
                const __half* src_c = src_head + off_d + lc_p * 8;
                #pragma unroll 4
                for (int p = 0; p < 8; ++p) {
                    int tk = p * 2 + lt_p;
                    int koff = __shfl_sync(0xffffffffu, koff_lane, tk);
                    bool v = (koff >= 0);
                    pf2_cp_async16_cg(&dst[tk][pf2_swz_h(tk, lc_p)], v ? (src_c + koff) : src_c, v);
                }
                asm volatile("cp.async.commit_group;\n");
            };
            auto load_tm = [&](int ti, int& koff_lane, uint8_t& tm_lane) {
                int bi = ti * 4 + (lane_id >> 2), o = lane_id & 3;
                if (lane_id < 16 && bi < cur_n_sub) {
                    int kp = __ldg(my_sb + bi) + o;
                    uint8_t tm = static_cast<uint8_t>((__ldg(my_sm + bi) >> (o * 2)) & 3u);
                    bool v = (kp >= 0 && kp < total_kv && tm != 0u);
                    koff_lane = v ? (kp << 8) : -1; tm_lane = v ? tm : 0u;
                } else { koff_lane = -1; tm_lane = 0u; }
            };

            int koff_cur, koff_nxt; uint8_t tm_cur, tm_nxt;
            load_tm(cur_t_start, koff_cur, tm_cur);
            issue_half(koff_cur, 0,   smem.u.p2[qp][0], K_head);
            issue_half(koff_cur, 128, smem.u.p2[qp][1], K_head);

            #pragma unroll 1
            for (int ti = cur_t_start; ti < cur_t_end; ++ti) {
                const bool has_nxt = (ti + 1 < cur_t_end);
                if (has_nxt) load_tm(ti + 1, koff_nxt, tm_nxt);

                uint32_t vm_e = cur_ve ? __ballot_sync(0xffffffffu, (tm_cur & 1u) != 0u) : 0u;
                uint32_t vm_o = cur_vo ? __ballot_sync(0xffffffffu, (tm_cur & 2u) != 0u) : 0u;
                float S[2][4] = {{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};

                asm volatile("cp.async.wait_group 1;\n");
                {
                    uint32_t b0[2][2], b1[2][2];
                    #pragma unroll
                    for (int pk = 0; pk < 2; ++pk) {
                        int ch = pk * 2 + b_ld_h;
                        uint32_t ka0 = smem_u32(&smem.u.p2[qp][0][b_ld_r][pf2_swz_h(b_ld_r, ch)]);
                        uint32_t ka1 = smem_u32(&smem.u.p2[qp][0][8 + b_ld_r][pf2_swz_h(8 + b_ld_r, ch)]);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[pk][0]), "=r"(b1[pk][0]) : "r"(ka0));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[pk][1]), "=r"(b1[pk][1]) : "r"(ka1));
                    }
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        int s = k & 1;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(S[0][0]), "+f"(S[0][1]), "+f"(S[0][2]), "+f"(S[0][3])
                                     : "r"(q_lo[k][0]), "r"(q_lo[k][1]), "r"(q_lo[k][2]), "r"(q_lo[k][3]), "r"(b0[s][0]), "r"(b1[s][0]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(S[1][0]), "+f"(S[1][1]), "+f"(S[1][2]), "+f"(S[1][3])
                                     : "r"(q_lo[k][0]), "r"(q_lo[k][1]), "r"(q_lo[k][2]), "r"(q_lo[k][3]), "r"(b0[s][1]), "r"(b1[s][1]));
                        if (k + 2 < 8) {
                            int ch_n = (k + 2) * 2 + b_ld_h;
                            uint32_t ka0 = smem_u32(&smem.u.p2[qp][0][b_ld_r][pf2_swz_h(b_ld_r, ch_n)]);
                            uint32_t ka1 = smem_u32(&smem.u.p2[qp][0][8 + b_ld_r][pf2_swz_h(8 + b_ld_r, ch_n)]);
                            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[s][0]), "=r"(b1[s][0]) : "r"(ka0));
                            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[s][1]), "=r"(b1[s][1]) : "r"(ka1));
                        }
                    }
                }
                issue_half(koff_cur, 0, smem.u.p2[qp][0], V_head);

                asm volatile("cp.async.wait_group 1;\n");
                {
                    uint32_t qc0, qc1, qc2, qc3, qn0, qn1, qn2, qn3;
                    uint32_t qa0 = smem_u32(&smem.sQ_hi[cur_target_qp][a_r][pf2_swz_h(a_r, a_h)]);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(qc0), "=r"(qc1), "=r"(qc2), "=r"(qc3) : "r"(qa0));
                    uint32_t b0[2][2], b1[2][2];
                    #pragma unroll
                    for (int pk = 0; pk < 2; ++pk) {
                        int ch = pk * 2 + b_ld_h;
                        uint32_t ka0 = smem_u32(&smem.u.p2[qp][1][b_ld_r][pf2_swz_h(b_ld_r, ch)]);
                        uint32_t ka1 = smem_u32(&smem.u.p2[qp][1][8 + b_ld_r][pf2_swz_h(8 + b_ld_r, ch)]);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[pk][0]), "=r"(b1[pk][0]) : "r"(ka0));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[pk][1]), "=r"(b1[pk][1]) : "r"(ka1));
                    }
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        int s = k & 1;
                        if (k < 7) {
                            uint32_t qan = smem_u32(&smem.sQ_hi[cur_target_qp][a_r][pf2_swz_h(a_r, (k + 1) * 2 + a_h)]);
                            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                         : "=r"(qn0), "=r"(qn1), "=r"(qn2), "=r"(qn3) : "r"(qan));
                        }
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(S[0][0]), "+f"(S[0][1]), "+f"(S[0][2]), "+f"(S[0][3])
                                     : "r"(qc0), "r"(qc1), "r"(qc2), "r"(qc3), "r"(b0[s][0]), "r"(b1[s][0]));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(S[1][0]), "+f"(S[1][1]), "+f"(S[1][2]), "+f"(S[1][3])
                                     : "r"(qc0), "r"(qc1), "r"(qc2), "r"(qc3), "r"(b0[s][1]), "r"(b1[s][1]));
                        if (k + 2 < 8) {
                            int ch_n = (k + 2) * 2 + b_ld_h;
                            uint32_t ka0 = smem_u32(&smem.u.p2[qp][1][b_ld_r][pf2_swz_h(b_ld_r, ch_n)]);
                            uint32_t ka1 = smem_u32(&smem.u.p2[qp][1][8 + b_ld_r][pf2_swz_h(8 + b_ld_r, ch_n)]);
                            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[s][0]), "=r"(b1[s][0]) : "r"(ka0));
                            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[s][1]), "=r"(b1[s][1]) : "r"(ka1));
                        }
                        qc0 = qn0; qc1 = qn1; qc2 = qn2; qc3 = qn3;
                    }
                }
                issue_half(koff_cur, 128, smem.u.p2[qp][1], V_head);

                float se[4], so[4];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int tk0 = j * 8 + t4 * 2, tk1 = tk0 + 1;
                    se[j*2+0] = ((vm_e >> tk0) & 1u) ? S[j][0] : -INFINITY;
                    se[j*2+1] = ((vm_e >> tk1) & 1u) ? S[j][1] : -INFINITY;
                    so[j*2+0] = ((vm_o >> tk0) & 1u) ? S[j][2] : -INFINITY;
                    so[j*2+1] = ((vm_o >> tk1) & 1u) ? S[j][3] : -INFINITY;
                }
                float mt_e = fmaxf(fmaxf(se[0], se[1]), fmaxf(se[2], se[3]));
                float mt_o = fmaxf(fmaxf(so[0], so[1]), fmaxf(so[2], so[3]));
                mt_e = fmaxf(mt_e, __shfl_xor_sync(0xffffffffu, mt_e, 1));
                mt_e = fmaxf(mt_e, __shfl_xor_sync(0xffffffffu, mt_e, 2));
                mt_o = fmaxf(mt_o, __shfl_xor_sync(0xffffffffu, mt_o, 1));
                mt_o = fmaxf(mt_o, __shfl_xor_sync(0xffffffffu, mt_o, 2));
                float me_new = fmaxf(m_e, mt_e), mo_new = fmaxf(m_o, mt_o);
                float me_safe = (me_new == -INFINITY) ? 0.f : me_new;
                float mo_safe = (mo_new == -INFINITY) ? 0.f : mo_new;
                float a_e = exp2f(m_e - me_safe), a_o = exp2f(m_o - mo_safe);
                m_e = me_new; m_o = mo_new;
                float pe0=exp2f(se[0]-me_safe), pe1=exp2f(se[1]-me_safe), pe2=exp2f(se[2]-me_safe), pe3=exp2f(se[3]-me_safe);
                float po0=exp2f(so[0]-mo_safe), po1=exp2f(so[1]-mo_safe), po2=exp2f(so[2]-mo_safe), po3=exp2f(so[3]-mo_safe);
                float lte = (pe0+pe1)+(pe2+pe3), lto = (po0+po1)+(po2+po3);
                lte += __shfl_xor_sync(0xffffffffu, lte, 1); lte += __shfl_xor_sync(0xffffffffu, lte, 2);
                lto += __shfl_xor_sync(0xffffffffu, lto, 1); lto += __shfl_xor_sync(0xffffffffu, lto, 2);
                l_e = l_e * a_e + lte; l_o = l_o * a_o + lto;
                __half2 ha0=__floats2half2_rn(pe0,pe1), ha1=__floats2half2_rn(po0,po1);
                __half2 ha2=__floats2half2_rn(pe2,pe3), ha3=__floats2half2_rn(po2,po3);
                uint32_t pr0=*reinterpret_cast<uint32_t*>(&ha0), pr1=*reinterpret_cast<uint32_t*>(&ha1);
                uint32_t pr2=*reinterpret_cast<uint32_t*>(&ha2), pr3=*reinterpret_cast<uint32_t*>(&ha3);
                #pragma unroll
                for (int d8 = 0; d8 < 32; ++d8) {
                    acc[d8][0] *= a_e; acc[d8][1] *= a_e;
                    acc[d8][2] *= a_o; acc[d8][3] *= a_o;
                }

                asm volatile("cp.async.wait_group 1;\n");
                {
                    uint32_t b0[4], b1[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t va = smem_u32(&smem.u.p2[qp][0][vt_ld_r][pf2_swz_h(vt_ld_r, i)]);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[i]), "=r"(b1[i]) : "r"(va));
                    }
                    #pragma unroll
                    for (int d8 = 0; d8 < 16; ++d8) {
                        int s = d8 & 3;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[d8][0]), "+f"(acc[d8][1]), "+f"(acc[d8][2]), "+f"(acc[d8][3])
                                     : "r"(pr0), "r"(pr1), "r"(pr2), "r"(pr3), "r"(b0[s]), "r"(b1[s]));
                        if (d8 + 4 < 16) {
                            uint32_t van = smem_u32(&smem.u.p2[qp][0][vt_ld_r][pf2_swz_h(vt_ld_r, d8 + 4)]);
                            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[s]), "=r"(b1[s]) : "r"(van));
                        }
                    }
                }
                if (has_nxt) issue_half(koff_nxt, 0, smem.u.p2[qp][0], K_head);

                if (has_nxt) asm volatile("cp.async.wait_group 1;\n");
                else         asm volatile("cp.async.wait_group 0;\n");
                {
                    uint32_t b0[4], b1[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t va = smem_u32(&smem.u.p2[qp][1][vt_ld_r][pf2_swz_h(vt_ld_r, i)]);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[i]), "=r"(b1[i]) : "r"(va));
                    }
                    #pragma unroll
                    for (int d8 = 0; d8 < 16; ++d8) {
                        int s = d8 & 3;
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[16 + d8][0]), "+f"(acc[16 + d8][1]), "+f"(acc[16 + d8][2]), "+f"(acc[16 + d8][3])
                                     : "r"(pr0), "r"(pr1), "r"(pr2), "r"(pr3), "r"(b0[s]), "r"(b1[s]));
                        if (d8 + 4 < 16) {
                            uint32_t van = smem_u32(&smem.u.p2[qp][1][vt_ld_r][pf2_swz_h(vt_ld_r, d8 + 4)]);
                            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[s]), "=r"(b1[s]) : "r"(van));
                        }
                    }
                }
                if (has_nxt) {
                    issue_half(koff_nxt, 128, smem.u.p2[qp][1], K_head);
                    koff_cur = koff_nxt; tm_cur = tm_nxt;
                }
            }
        }
    }

    if (steal_role == 2) {
        float inv_le = (l_e > 0.f) ? __frcp_rn(l_e) : 0.f;
        float inv_lo = (l_o > 0.f) ? __frcp_rn(l_o) : 0.f;
        if (t4 == 0) {
            smem.ml_exch[pair_id][group_id]     = make_float2(m_e, l_e);
            smem.ml_exch[pair_id][group_id + 8] = make_float2(m_o, l_o);
        }
        __half (*Oh)[256] = reinterpret_cast<__half (*)[256]>(smem.u.p2[qp]);
        #pragma unroll
        for (int d8 = 0; d8 < 32; ++d8) {
            *reinterpret_cast<__half2*>(&Oh[group_id][pf2_swz_h(group_id, d8) + t4 * 2]) =
                __floats2half2_rn(acc[d8][0] * inv_le, acc[d8][1] * inv_le);
            *reinterpret_cast<__half2*>(&Oh[group_id + 8][pf2_swz_h(group_id + 8, d8) + t4 * 2]) =
                __floats2half2_rn(acc[d8][2] * inv_lo, acc[d8][3] * inv_lo);
        }
        pf2_sync_64(pair_id);
        return;
    } else if (steal_role == 1) {
        pf2_sync_64(pair_id);
        float2 ml_h_e = smem.ml_exch[pair_id][group_id];
        float2 ml_h_o = smem.ml_exch[pair_id][group_id + 8];
        float me_f = fmaxf(m_e, ml_h_e.x), me_s = (me_f == -INFINITY) ? 0.f : me_f;
        float mo_f = fmaxf(m_o, ml_h_o.x), mo_s = (mo_f == -INFINITY) ? 0.f : mo_f;
        float wd_e = exp2f(m_e - me_s), wh_e = ml_h_e.y * exp2f(ml_h_e.x - me_s);
        float wd_o = exp2f(m_o - mo_s), wh_o = ml_h_o.y * exp2f(ml_h_o.x - mo_s);
        l_e = l_e * wd_e + wh_e;
        l_o = l_o * wd_o + wh_o;
        const __half (*Oh)[256] = reinterpret_cast<const __half (*)[256]>(smem.u.p2[partner_qp]);
        #pragma unroll
        for (int d8 = 0; d8 < 32; ++d8) {
            float2 he = __half22float2(*reinterpret_cast<const __half2*>(&Oh[group_id][pf2_swz_h(group_id, d8) + t4 * 2]));
            float2 ho = __half22float2(*reinterpret_cast<const __half2*>(&Oh[group_id + 8][pf2_swz_h(group_id + 8, d8) + t4 * 2]));
            acc[d8][0] = acc[d8][0] * wd_e + he.x * wh_e;
            acc[d8][1] = acc[d8][1] * wd_e + he.y * wh_e;
            acc[d8][2] = acc[d8][2] * wd_o + ho.x * wh_o;
            acc[d8][3] = acc[d8][3] * wd_o + ho.y * wh_o;
        }
    }

    write_out_bf16(mq_even, mq_odd, v_even, v_odd);
}

// ============================================================================
// Shared FP8 SMEM Swizzle & 4x4 Byte Transpose Helpers (0% Bank Conflict!)
// ============================================================================
__device__ __forceinline__ int pf2_swz_b256(int row, int ch16) {
    return ((ch16 ^ (row & 7)) << 4);
}
__device__ __forceinline__ int pf2_swz_b128(int row, int ch16) {
    return ((ch16 ^ (row & 7)) << 4);
}
__device__ __forceinline__ void pf2_transpose_4x4_bytes(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
    uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3
) {
    uint32_t t0 = __byte_perm(r0, r1, 0x5140u);
    uint32_t t1 = __byte_perm(r2, r3, 0x5140u);
    uint32_t t2 = __byte_perm(r0, r1, 0x7362u);
    uint32_t t3 = __byte_perm(r2, r3, 0x7362u);
    c0 = __byte_perm(t0, t1, 0x5410u);
    c1 = __byte_perm(t0, t1, 0x7632u);
    c2 = __byte_perm(t2, t3, 0x5410u);
    c3 = __byte_perm(t2, t3, 0x7632u);
}

// ============================================================================
// Variant B-8 (V24=3): Zero-Transpose 1-Barrier 2-CTA/SM FP8 QMMA.16832 (BQ=8)
//   - dequant_nvfp4_kv_fp8_t4_v2_k writes V_fp8 directly in 4-token-transposed
//     [H_kv, num_blks4, 256, 4] layout -> matches mma.m16n8k32 B-fragment natively!
//   - ZERO sV_raw, ZERO sV_t, ZERO PRMT transpose, ZERO ldmatrix for V!
//   - ONLY 1 __syncthreads() per 32-token tile! 33.4 KB SMEM -> 2 CTAs/SM + 33 KB L1!
//   - __forceinline__ device helpers -> ZERO CALL.REL.NOINC, STRICT STACK: 0!
// ============================================================================
__device__ __forceinline__ int pf2_swz_v4_d4(int b, int d4) {
    return (d4 ^ ((b & 3) << 1));
}


// V26-P2-1b: Data-free Orthogonal 256-point FWHT across 16 half-warp lanes (ZERO SMEM, ZERO BARRIERS!)
// Spreads Qwen4 RoPE outlier channels across D=256 + upgrades QK from 3-bit E4M3 to 7-bit INT8 (20x lower logit err!)
__device__ __forceinline__ void pf2_fwht256_hw16(float v[16], int idx16) {
    #pragma unroll
    for (int i = 0; i < 16; i += 2) { float a = v[i], b = v[i+1]; v[i] = a + b; v[i+1] = a - b; }
    #pragma unroll
    for (int i = 0; i < 16; i += 4) {
        float a0 = v[i], a1 = v[i+1], b0 = v[i+2], b1 = v[i+3];
        v[i] = a0 + b0; v[i+1] = a1 + b1; v[i+2] = a0 - b0; v[i+3] = a1 - b1;
    }
    #pragma unroll
    for (int i = 0; i < 16; i += 8) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) { float a = v[i+j], b = v[i+j+4]; v[i+j] = a + b; v[i+j+4] = a - b; }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) { float a = v[j], b = v[j+8]; v[j] = a + b; v[j+8] = a - b; }
    #pragma unroll
    for (int off = 1; off <= 8; off <<= 1) {
        bool hi = (idx16 & off) != 0;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            float p = __shfl_xor_sync(0xffffffffu, v[j], off);
            v[j] = hi ? (p - v[j]) : (v[j] + p);
        }
    }
    #pragma unroll
    for (int j = 0; j < 16; ++j) v[j] *= 0.0625f;
}

__device__ __forceinline__ uint32_t pf2_f32x4_to_s8x4(float a, float b, float c, float d) {
    int q0 = max(-127, min(127, __float2int_rn(a)));
    int q1 = max(-127, min(127, __float2int_rn(b)));
    int q2 = max(-127, min(127, __float2int_rn(c)));
    int q3 = max(-127, min(127, __float2int_rn(d)));
    return (static_cast<uint32_t>(static_cast<uint8_t>(q0)))
         | (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8)
         | (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16)
         | (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
}

__global__ void __launch_bounds__(256)
dequant_nvfp4_kv_fp8_t4_v2_k(
    const uint8_t* __restrict__ k_codes_gpu, const uint8_t* __restrict__ k_scales_gpu,
    const uint8_t* __restrict__ v_codes_gpu, const uint8_t* __restrict__ v_scales_gpu,
    const uint8_t* __restrict__ k_codes_host, const uint8_t* __restrict__ k_scales_host,
    const uint8_t* __restrict__ v_codes_host, const uint8_t* __restrict__ v_scales_host,
    int64_t n_gpu_slots,
    const int32_t* __restrict__ req_to_token, const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ cu_kv4, const int32_t* __restrict__ kv_lens,
    uint8_t* __restrict__ K_fp8, uint8_t* __restrict__ V_fp8_t4,
    float* __restrict__ K_s, float* __restrict__ V_s,
    int batch, int num_blks4, int H_kv, int r2t_stride
) {
    // 256 threads = 4 blocks-of-4-tokens x 4 tokens x 16 block-16s (256 dims)
    __shared__ alignas(16) uint8_t sV_blk[4][4][256]; // 4 KB -> 100% Occ!
    const int tid = threadIdx.x;
    const int blk_loc = tid >> 6;         // 0..3
    const int tok_o   = (tid >> 4) & 3;   // 0..3
    const int g16     = tid & 15;         // 0..15

    const int blk_glob = blockIdx.x * 4 + blk_loc;
    const int total_blks = num_blks4 * H_kv;
    const bool valid_blk = (blk_glob < total_blks);
    const int total_kv4 = num_blks4 * 4;

    int kv_head = 0, blk_pos = 0, kv_pos = 0;
    int64_t slot = -1;
    if (valid_blk) {
        kv_head = blk_glob % H_kv;
        blk_pos = blk_glob / H_kv;
        kv_pos  = blk_pos * 4 + tok_o;
        int b = 0, tok_in_seq = kv_pos;
        if (batch > 1) {
            int lo = 0, hi = batch;
            while (lo + 1 < hi) {
                int mid = (lo + hi) >> 1;
                if (cu_kv4[mid] <= kv_pos) lo = mid; else hi = mid;
            }
            b = lo;
            tok_in_seq = kv_pos - cu_kv4[b];
        }
        if (tok_in_seq < kv_lens[b]) {
            slot = static_cast<int64_t>(__ldg(req_to_token + (int64_t)req_indices[b] * r2t_stride + tok_in_seq));
        }
    }

    // 1. K -> contiguous K_fp8[H_kv, total_kv4, 256] + K_s[H_kv, total_kv4]
    {
        float2 f[8];
        float amax = 0.0f;
        if (valid_blk && slot >= 0) {
            const bool on_gpu = (slot < n_gpu_slots) || (k_codes_host == nullptr);
            const int64_t adj_slot = on_gpu ? slot : (slot - n_gpu_slots);
            const uint8_t* cs = on_gpu ? k_codes_gpu  : k_codes_host;
            const uint8_t* ss = on_gpu ? k_scales_gpu : k_scales_host;
            int64_t c_base = (adj_slot * H_kv + kv_head) * 128 + g16 * 8;
            int64_t s_idx  = (adj_slot * H_kv + kv_head) * 16 + g16;
            uint4 o0, o1;
            pf2_decode_16fp4_opt(__ldg(reinterpret_cast<const uint2*>(cs + c_base)), __ldg(ss + s_idx), o0, o1);
            const __half2* h0 = reinterpret_cast<const __half2*>(&o0);
            const __half2* h1 = reinterpret_cast<const __half2*>(&o1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                f[i]     = __half22float2(h0[i]);
                f[i + 4] = __half22float2(h1[i]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) f[i] = make_float2(0.0f, 0.0f);
        }
        float kv16[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) { kv16[i*2] = f[i].x; kv16[i*2+1] = f[i].y; }
        pf2_fwht256_hw16(kv16, g16);
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(kv16[i]));
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if (valid_blk) {
            int64_t o_base = ((int64_t)kv_head * total_kv4 + kv_pos) * 256 + g16 * 16;
            if (slot < 0 || amax <= 0.0f) {
                *reinterpret_cast<uint4*>(K_fp8 + o_base) = make_uint4(0u, 0u, 0u, 0u);
                if (g16 == 0) K_s[(int64_t)kv_head * total_kv4 + kv_pos] = 0.0f;
            } else {
                float sc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
                float inv_sc = 1.0f / sc;
                uint32_t q0 = pf2_f32x4_to_s8x4(kv16[0]*inv_sc,  kv16[1]*inv_sc,  kv16[2]*inv_sc,  kv16[3]*inv_sc);
                uint32_t q1 = pf2_f32x4_to_s8x4(kv16[4]*inv_sc,  kv16[5]*inv_sc,  kv16[6]*inv_sc,  kv16[7]*inv_sc);
                uint32_t q2 = pf2_f32x4_to_s8x4(kv16[8]*inv_sc,  kv16[9]*inv_sc,  kv16[10]*inv_sc, kv16[11]*inv_sc);
                uint32_t q3 = pf2_f32x4_to_s8x4(kv16[12]*inv_sc, kv16[13]*inv_sc, kv16[14]*inv_sc, kv16[15]*inv_sc);
                *reinterpret_cast<uint4*>(K_fp8 + o_base) = make_uint4(q0, q1, q2, q3);
                if (g16 == 0) K_s[(int64_t)kv_head * total_kv4 + kv_pos] = sc;
            }
        }
    }

    // 2. V -> SMEM sV_blk[4][4][256] + V_s[H_kv, total_kv4], then 4x4 transpose -> V_fp8_t4[H_kv, num_blks4, 256, 4]!
    {
        float2 f[8];
        float amax = 0.0f;
        if (valid_blk && slot >= 0) {
            const bool on_gpu = (slot < n_gpu_slots) || (v_codes_host == nullptr);
            const int64_t adj_slot = on_gpu ? slot : (slot - n_gpu_slots);
            const uint8_t* cs = on_gpu ? v_codes_gpu  : v_codes_host;
            const uint8_t* ss = on_gpu ? v_scales_gpu : v_scales_host;
            int64_t c_base = (adj_slot * H_kv + kv_head) * 128 + g16 * 8;
            int64_t s_idx  = (adj_slot * H_kv + kv_head) * 16 + g16;
            uint4 o0, o1;
            pf2_decode_16fp4_opt(__ldg(reinterpret_cast<const uint2*>(cs + c_base)), __ldg(ss + s_idx), o0, o1);
            const __half2* h0 = reinterpret_cast<const __half2*>(&o0);
            const __half2* h1 = reinterpret_cast<const __half2*>(&o1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                f[i]     = __half22float2(h0[i]);
                f[i + 4] = __half22float2(h1[i]);
                amax = fmaxf(amax, fmaxf(fabsf(f[i].x), fabsf(f[i].y)));
                amax = fmaxf(amax, fmaxf(fabsf(f[i + 4].x), fabsf(f[i + 4].y)));
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) f[i] = make_float2(0.0f, 0.0f);
        }
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        if (valid_blk) {
            if (slot < 0 || amax <= 0.0f) {
                *reinterpret_cast<uint4*>(&sV_blk[blk_loc][tok_o][g16 * 16]) = make_uint4(0u, 0u, 0u, 0u);
                if (g16 == 0) V_s[(int64_t)kv_head * total_kv4 + kv_pos] = 0.0f;
            } else {
                float sc = fmaxf(amax * (1.0f / 448.0f), 1e-12f);
                float inv_sc = 1.0f / sc;
                uint32_t q0 = f32x4_to_e4m3x4(f[0].x*inv_sc, f[0].y*inv_sc, f[1].x*inv_sc, f[1].y*inv_sc);
                uint32_t q1 = f32x4_to_e4m3x4(f[2].x*inv_sc, f[2].y*inv_sc, f[3].x*inv_sc, f[3].y*inv_sc);
                uint32_t q2 = f32x4_to_e4m3x4(f[4].x*inv_sc, f[4].y*inv_sc, f[5].x*inv_sc, f[5].y*inv_sc);
                uint32_t q3 = f32x4_to_e4m3x4(f[6].x*inv_sc, f[6].y*inv_sc, f[7].x*inv_sc, f[7].y*inv_sc);
                *reinterpret_cast<uint4*>(&sV_blk[blk_loc][tok_o][g16 * 16]) = make_uint4(q0, q1, q2, q3);
                if (g16 == 0) V_s[(int64_t)kv_head * total_kv4 + kv_pos] = sc;
            }
        }
    }
    __syncthreads();

    if (valid_blk) {
        const int d4 = tid & 63; // 0..63 -> dims d4*4 .. d4*4+3!
        const int d0 = d4 * 4;
        uint32_t r0 = *reinterpret_cast<const uint32_t*>(&sV_blk[blk_loc][0][d0]);
        uint32_t r1 = *reinterpret_cast<const uint32_t*>(&sV_blk[blk_loc][1][d0]);
        uint32_t r2 = *reinterpret_cast<const uint32_t*>(&sV_blk[blk_loc][2][d0]);
        uint32_t r3 = *reinterpret_cast<const uint32_t*>(&sV_blk[blk_loc][3][d0]);
        uint32_t c0, c1, c2, c3;
        pf2_transpose_4x4_bytes(r0, r1, r2, r3, c0, c1, c2, c3);
        int64_t v_out_off = ((int64_t)kv_head * num_blks4 + blk_pos) * 1024 + d4 * 16;
        *reinterpret_cast<uint4*>(V_fp8_t4 + v_out_off) = make_uint4(c0, c1, c2, c3);
    }
}

struct PF2Smem8FP8 {
    union {
        alignas(16) uint8_t q_tmp[4][16][256];      // 16 KB (startup Q quantization only!)
        struct {
            alignas(16) uint8_t  sK[2][32][256];    // 16 KB (2-stage double buffer!)
            alignas(16) uint32_t sV[2][8][256];     // 16 KB (2-stage pre-transposed 4-tok blocks!)
            float sKs[2][32];                       // 256 B
            float sVs[2][32];                       // 256 B
        } sh;                                       // 33,280 B (32.5 KB!)
        alignas(16) uint8_t p2[4][2][32][128];      // 32,768 B (32 KB = 2 x 4 KB/warp -> also obuf & Oh!)
    } u;
    int32_t blk_idx[3][8];  //  96 B (3-slot metadata ring for 1-barrier loop! 8 4-tok blocks/tile!)
    uint8_t tok_m[3][32];   //  96 B
    float2  ml_exch[2][16]; // 256 B (also startup q_sc[4][16]!)
}; // Total = 33,728 B (~33 KB -> 2 CTAs/SM + 33 KB extra L1 cache!)

__device__ __forceinline__ void pf2_load_quant_q_fp8(
    const __nv_bfloat16* __restrict__ Q,
    int t_mq_e, int t_mq_o, bool tv_e, bool tv_o,
    int H_q, int kv_head, float scale_log2,
    int lane_id, int group_id, int a_r, int a_h,
    uint8_t (*qbuf)[256], float* qsc_buf,
    uint32_t q_reg[8][4], float& qs_e, float& qs_o
) {
    const int r_lo = lane_id >> 4;
    const int c16  = lane_id & 15;
    #pragma unroll 1
    for (int p = 0; p < 8; ++p) {
        int row = p * 2 + r_lo;
        int mq = (row < 8) ? t_mq_e : t_mq_o;
        bool vq = (row < 8) ? tv_e : tv_o;
        int h = row & 7;
        float qv16[16];
        if (vq) {
            const __nv_bfloat16* qptr = Q + ((int64_t)mq * H_q + kv_head * 8 + h) * 256 + c16 * 16;
            uint4 r0 = *reinterpret_cast<const uint4*>(qptr);
            uint4 r1 = *reinterpret_cast<const uint4*>(qptr + 8);
            const __nv_bfloat162* b0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
            const __nv_bfloat162* b1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f0 = __bfloat1622float2(b0[i]);
                float2 f1 = __bfloat1622float2(b1[i]);
                qv16[i*2] = f0.x; qv16[i*2+1] = f0.y;
                qv16[8+i*2] = f1.x; qv16[8+i*2+1] = f1.y;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) qv16[i] = 0.0f;
        }
        pf2_fwht256_hw16(qv16, c16);
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(qv16[i]));
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        uint8_t* dst = &qbuf[row][pf2_swz_b256(row, c16)];
        if (vq && amax > 0.0f) {
            float qsc = fmaxf(amax * (1.0f / 127.0f), 1e-12f);
            float inv_qsc = 1.0f / qsc;
            uint32_t q0 = pf2_f32x4_to_s8x4(qv16[0]*inv_qsc,  qv16[1]*inv_qsc,  qv16[2]*inv_qsc,  qv16[3]*inv_qsc);
            uint32_t q1 = pf2_f32x4_to_s8x4(qv16[4]*inv_qsc,  qv16[5]*inv_qsc,  qv16[6]*inv_qsc,  qv16[7]*inv_qsc);
            uint32_t q2 = pf2_f32x4_to_s8x4(qv16[8]*inv_qsc,  qv16[9]*inv_qsc,  qv16[10]*inv_qsc, qv16[11]*inv_qsc);
            uint32_t q3 = pf2_f32x4_to_s8x4(qv16[12]*inv_qsc, qv16[13]*inv_qsc, qv16[14]*inv_qsc, qv16[15]*inv_qsc);
            *reinterpret_cast<uint4*>(dst) = make_uint4(q0, q1, q2, q3);
            if (c16 == 0) qsc_buf[row] = qsc * scale_log2;
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            if (c16 == 0) qsc_buf[row] = 0.0f;
        }
    }
    __syncwarp();
    qs_e = qsc_buf[group_id];
    qs_o = qsc_buf[group_id + 8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        uint32_t addr = smem_u32(&qbuf[a_r][pf2_swz_b256(a_r, k * 2 + a_h)]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(q_reg[k][0]), "=r"(q_reg[k][1]), "=r"(q_reg[k][2]), "=r"(q_reg[k][3]) : "r"(addr));
    }
    __syncwarp();
}

__device__ __forceinline__ void pf2_softmax_pack_fp8_inplace(
    float S[4][4],
    const float* smem_vs_opt,
    float vs_lane,
    int lane_id, int t4,
    float& m_e, float& l_e, float& o_sc_e,
    float& m_o, float& l_o, float& o_sc_o,
    uint32_t pr[4],
    float& acc_mul_e, float& acc_mul_o
) {
    float mt_e = -INFINITY, mt_o = -INFINITY;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        mt_e = fmaxf(mt_e, fmaxf(S[j][0], S[j][1]));
        mt_o = fmaxf(mt_o, fmaxf(S[j][2], S[j][3]));
    }
    mt_e = fmaxf(mt_e, __shfl_xor_sync(0xffffffffu, mt_e, 1));
    mt_e = fmaxf(mt_e, __shfl_xor_sync(0xffffffffu, mt_e, 2));
    mt_o = fmaxf(mt_o, __shfl_xor_sync(0xffffffffu, mt_o, 1));
    mt_o = fmaxf(mt_o, __shfl_xor_sync(0xffffffffu, mt_o, 2));

    float me_new = fmaxf(m_e, mt_e), mo_new = fmaxf(m_o, mt_o);
    float me_safe = (me_new == -INFINITY) ? 0.f : me_new;
    float mo_safe = (mo_new == -INFINITY) ? 0.f : mo_new;
    float a_e = exp2f(m_e - me_safe);
    float a_o = exp2f(m_o - mo_safe);
    m_e = me_new; m_o = mo_new;

    float lte = 0.f, lto = 0.f;
    float pmax_e = 0.f, pmax_o = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int tk0 = j * 8 + t4 * 2;
        float vs0, vs1;
        if (smem_vs_opt != nullptr) {
            float2 vs2 = *reinterpret_cast<const float2*>(&smem_vs_opt[tk0]);
            vs0 = vs2.x; vs1 = vs2.y;
        } else {
            vs0 = __shfl_sync(0xffffffffu, vs_lane, tk0);
            vs1 = __shfl_sync(0xffffffffu, vs_lane, tk0 + 1);
        }
        float pe0 = exp2f(S[j][0] - me_safe), pe1 = exp2f(S[j][1] - me_safe);
        float po0 = exp2f(S[j][2] - mo_safe), po1 = exp2f(S[j][3] - mo_safe);
        lte += pe0 + pe1;
        lto += po0 + po1;
        S[j][0] = pe0 * vs0; S[j][1] = pe1 * vs1;
        S[j][2] = po0 * vs0; S[j][3] = po1 * vs1;
        pmax_e = fmaxf(pmax_e, fmaxf(S[j][0], S[j][1]));
        pmax_o = fmaxf(pmax_o, fmaxf(S[j][2], S[j][3]));
    }
    lte += __shfl_xor_sync(0xffffffffu, lte, 1); lte += __shfl_xor_sync(0xffffffffu, lte, 2);
    lto += __shfl_xor_sync(0xffffffffu, lto, 1); lto += __shfl_xor_sync(0xffffffffu, lto, 2);
    l_e = l_e * a_e + lte;
    l_o = l_o * a_o + lto;

    pmax_e = fmaxf(pmax_e, __shfl_xor_sync(0xffffffffu, pmax_e, 1));
    pmax_e = fmaxf(pmax_e, __shfl_xor_sync(0xffffffffu, pmax_e, 2));
    pmax_o = fmaxf(pmax_o, __shfl_xor_sync(0xffffffffu, pmax_o, 1));
    pmax_o = fmaxf(pmax_o, __shfl_xor_sync(0xffffffffu, pmax_o, 2));

    float inv_osc_e = 0.f;
    {
        float prev_osc = a_e * o_sc_e;
        float new_osc  = fmaxf(pmax_e * (1.0f / 448.0f), prev_osc);
        if (new_osc > 0.f) {
            inv_osc_e = 1.0f / new_osc;
            acc_mul_e = prev_osc * inv_osc_e;
            o_sc_e    = new_osc;
        } else {
            acc_mul_e = a_e;
            o_sc_e    = 0.f;
        }
    }

    float inv_osc_o = 0.f;
    {
        float prev_osc = a_o * o_sc_o;
        float new_osc  = fmaxf(pmax_o * (1.0f / 448.0f), prev_osc);
        if (new_osc > 0.f) {
            inv_osc_o = 1.0f / new_osc;
            acc_mul_o = prev_osc * inv_osc_o;
            o_sc_o    = new_osc;
        } else {
            acc_mul_o = a_o;
            o_sc_o    = 0.f;
        }
    }

    uint32_t e01 = f32x4_to_e4m3x4(S[0][0]*inv_osc_e, S[0][1]*inv_osc_e, S[1][0]*inv_osc_e, S[1][1]*inv_osc_e);
    uint32_t e23 = f32x4_to_e4m3x4(S[2][0]*inv_osc_e, S[2][1]*inv_osc_e, S[3][0]*inv_osc_e, S[3][1]*inv_osc_e);
    uint32_t o01 = f32x4_to_e4m3x4(S[0][2]*inv_osc_o, S[0][3]*inv_osc_o, S[1][2]*inv_osc_o, S[1][3]*inv_osc_o);
    uint32_t o23 = f32x4_to_e4m3x4(S[2][2]*inv_osc_o, S[2][3]*inv_osc_o, S[3][2]*inv_osc_o, S[3][3]*inv_osc_o);

    const int src0 = (lane_id & ~3) | ((t4 & 1) << 1);
    const int src1 = src0 | 1;
    const uint32_t sel = (t4 < 2) ? 0x5410u : 0x7632u;
    pr[0] = __byte_perm(__shfl_sync(0xffffffffu, e01, src0), __shfl_sync(0xffffffffu, e01, src1), sel);
    pr[1] = __byte_perm(__shfl_sync(0xffffffffu, o01, src0), __shfl_sync(0xffffffffu, o01, src1), sel);
    pr[2] = __byte_perm(__shfl_sync(0xffffffffu, e23, src0), __shfl_sync(0xffffffffu, e23, src1), sel);
    pr[3] = __byte_perm(__shfl_sync(0xffffffffu, o23, src0), __shfl_sync(0xffffffffu, o23, src1), sel);
}

__device__ __forceinline__ void pf2_write_out_bf16_fp8(
    const float acc[32][4],
    float l_e, float o_sc_e, float l_o, float o_sc_o,
    int target_mq_e, int target_mq_o, bool tv_e, bool tv_o,
    int H_q, int kv_head, int lane_id, int group_id, int t4,
    __nv_bfloat16 (*obuf)[136],
    __nv_bfloat16* __restrict__ Out,
    const __nv_bfloat16* __restrict__ gate_ptr,
    int64_t g_st_m, int64_t g_st_h
) {
    float sc_e = (l_e > 0.f) ? (o_sc_e / l_e) : 0.f;
    float sc_o = (l_o > 0.f) ? (o_sc_o / l_o) : 0.f;
    const int c_off = (lane_id & 3) * 32;
    const int h_r = lane_id >> 2;
    #pragma unroll
    for (int dh = 0; dh < 2; ++dh) {
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            int d8 = dh * 16 + d;
            int col = d * 8 + t4 * 2;
            *reinterpret_cast<__nv_bfloat162*>(&obuf[group_id][col])     = __floats2bfloat162_rn(acc[d8][0] * sc_e, acc[d8][1] * sc_e);
            *reinterpret_cast<__nv_bfloat162*>(&obuf[group_id + 8][col]) = __floats2bfloat162_rn(acc[d8][2] * sc_o, acc[d8][3] * sc_o);
        }
        __syncwarp();
        if (tv_e) {
            __nv_bfloat16* o_dst = Out + ((int64_t)target_mq_e * H_q + kv_head * 8 + h_r) * 256 + dh * 128 + c_off;
            if (gate_ptr != nullptr) {
                const __nv_bfloat16* g_src = gate_ptr + (int64_t)target_mq_e * g_st_m + (int64_t)(kv_head * 8 + h_r) * g_st_h + dh * 128 + c_off;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint4 ov = *reinterpret_cast<const uint4*>(&obuf[h_r][c_off + c * 8]);
                    uint4 gv = *reinterpret_cast<const uint4*>(g_src + c * 8);
                    *reinterpret_cast<uint4*>(o_dst + c * 8) = pf2_apply_gate_u4(ov, gv);
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 4; ++c) *reinterpret_cast<uint4*>(o_dst + c * 8) = *reinterpret_cast<const uint4*>(&obuf[h_r][c_off + c * 8]);
            }
        }
        if (tv_o) {
            __nv_bfloat16* o_dst = Out + ((int64_t)target_mq_o * H_q + kv_head * 8 + h_r) * 256 + dh * 128 + c_off;
            if (gate_ptr != nullptr) {
                const __nv_bfloat16* g_src = gate_ptr + (int64_t)target_mq_o * g_st_m + (int64_t)(kv_head * 8 + h_r) * g_st_h + dh * 128 + c_off;
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint4 ov = *reinterpret_cast<const uint4*>(&obuf[8 + h_r][c_off + c * 8]);
                    uint4 gv = *reinterpret_cast<const uint4*>(g_src + c * 8);
                    *reinterpret_cast<uint4*>(o_dst + c * 8) = pf2_apply_gate_u4(ov, gv);
                }
            } else {
                #pragma unroll
                for (int c = 0; c < 4; ++c) *reinterpret_cast<uint4*>(o_dst + c * 8) = *reinterpret_cast<const uint4*>(&obuf[8 + h_r][c_off + c * 8]);
            }
        }
        __syncwarp();
    }
}

__global__ void __launch_bounds__(128, 2)
sm89_qsa_prefill_nvfp4_bq8_fp8_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const uint8_t* __restrict__ K_fp8, const uint8_t* __restrict__ V_fp8_t4,
    const float* __restrict__ K_s, const float* __restrict__ V_s,
    const int32_t* __restrict__ sh_blks,  const uint32_t* __restrict__ sh_masks,  const int32_t* __restrict__ n_sh_in,
    const int32_t* __restrict__ sub_blks, const uint16_t* __restrict__ sub_masks, const int32_t* __restrict__ n_sub_in,
    const int32_t* __restrict__ g_status, const int32_t*  __restrict__ g_order,
    __nv_bfloat16* __restrict__ Out,
    int total_q, int total_kv4, int H_kv, float scale_log2, int num_g,
    const __nv_bfloat16* __restrict__ gate_ptr = nullptr,
    int64_t g_st_m = 0,
    int64_t g_st_h = 0
) {
    const int g       = (gridDim.y > 1) ? g_order[blockIdx.x] : g_order[blockIdx.x / H_kv];
    const int kv_head = (gridDim.y > 1) ? blockIdx.y          : (blockIdx.x % H_kv);
    if (g < 0 || g >= num_g || g_status[g] != 0) return;

    extern __shared__ char smem_bytes[];
    PF2Smem8FP8& smem = *reinterpret_cast<PF2Smem8FP8*>(smem_bytes);

    const int tid = threadIdx.x;
    const int qp = tid >> 5;
    const int lane_id = tid & 31;
    const int group_id = lane_id >> 2;
    const int t4 = lane_id & 3;
    const int H_q = H_kv * 8;
    const int q_base = g * 8;
    const int num_blks4 = total_kv4 >> 2;

    const int mq_even = q_base + qp * 2;
    const int mq_odd  = mq_even + 1;
    const bool v_even = (mq_even < total_q);
    const bool v_odd  = (mq_odd  < total_q);

    uint32_t q_reg[8][4];
    float qs_e = 0.f, qs_o = 0.f;
    const int a_r = lane_id & 15, a_h = (lane_id >> 4) & 1;

    pf2_load_quant_q_fp8(
        Q, mq_even, mq_odd, v_even, v_odd, H_q, kv_head, scale_log2,
        lane_id, group_id, a_r, a_h,
        smem.u.q_tmp[qp], reinterpret_cast<float*>(smem.ml_exch) + qp * 16,
        q_reg, qs_e, qs_o
    );
    __syncthreads();

    float acc[32][4];
    #pragma unroll
    for (int d = 0; d < 32; ++d) { acc[d][0] = 0.f; acc[d][1] = 0.f; acc[d][2] = 0.f; acc[d][3] = 0.f; }
    float m_e = -INFINITY, l_e = 0.f, o_sc_e = 0.f;
    float m_o = -INFINITY, l_o = 0.f, o_sc_o = 0.f;

    const uint8_t* K_head   = K_fp8    + (int64_t)kv_head * total_kv4 * 256;
    const uint8_t* V_head   = V_fp8_t4 + (int64_t)kv_head * num_blks4 * 1024;
    const float*   K_s_head = K_s      + (int64_t)kv_head * total_kv4;
    const float*   V_s_head = V_s      + (int64_t)kv_head * total_kv4;
    const int b_ld_r = lane_id & 7, b_ld_h = (lane_id >> 3) & 1;

    // PHASE 1: SHARED BLOCKS — ONLY 1 __syncthreads() PER TILE! ZERO TRANSPOSE! 2 CTAs/SM!
    {
        const int n_sh = n_sh_in[g];
        if (n_sh > 0) {
            const int32_t*  my_sh_b = sh_blks  + (int64_t)g * PF2_MAX_SH_8;
            const uint32_t* my_sh_m = sh_masks + (int64_t)g * PF2_MAX_SH_8;
            const int num_tiles = (n_sh + 7) >> 3;
            const int lt0 = tid >> 4, lc = tid & 15;     // K: 8 rows x 16 chunks = 4 iters
            const int vb0 = tid >> 6, vd4 = tid & 63;    // V: 2 blocks x 64 d4-chunks = 4 iters

            auto stage_meta32 = [&](int ti, int m_stg) {
                if (tid < 32) {
                    int bi = ti * 8 + (tid >> 2), o = tid & 3;
                    int btok = (bi < n_sh) ? __ldg(my_sh_b + bi) : -1;
                    int kp = (btok >= 0) ? (btok + o) : -1;
                    uint8_t tm = (bi < n_sh) ? static_cast<uint8_t>((__ldg(my_sh_m + bi) >> (o * 8)) & 0xFFu) : 0u;
                    bool v = (kp >= 0 && kp < total_kv4 && tm != 0u);
                    smem.tok_m[m_stg][tid] = v ? tm : 0u;
                    if (o == 0) {
                        smem.blk_idx[m_stg][tid >> 2] = (btok >= 0 && btok < total_kv4) ? (btok >> 2) : -1;
                    }
                }
            };
            auto issue32_kv_t4 = [&](int kv_stg, int m_stg) {
                const uint8_t* k_src_c = K_head + lc * 16;
                const uint8_t* v_src_c = V_head + vd4 * 16;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    int tk = lt0 + p * 8;
                    int b4 = smem.blk_idx[m_stg][tk >> 2];
                    bool vk = (b4 >= 0);
                    int64_t koff = vk ? ((int64_t)((b4 << 2) | (tk & 3)) << 8) : 0;
                    pf2_cp_async16_cg(&smem.u.sh.sK[kv_stg][tk][pf2_swz_b256(tk, lc)], vk ? (k_src_c + koff) : k_src_c, vk);

                    int vb = vb0 + p * 2;
                    int vb4 = smem.blk_idx[m_stg][vb];
                    bool vv = (vb4 >= 0);
                    int64_t voff = vv ? ((int64_t)vb4 << 10) : 0;
                    pf2_cp_async16_cg(&smem.u.sh.sV[kv_stg][vb][pf2_swz_v4_d4(vb, vd4) * 4], vv ? (v_src_c + voff) : v_src_c, vv);
                }
                if (tid < 32) {
                    int b4 = smem.blk_idx[m_stg][tid >> 2];
                    int kp = (b4 >= 0) ? ((b4 << 2) | (tid & 3)) : -1;
                    smem.u.sh.sKs[kv_stg][tid] = (kp >= 0) ? __ldg(K_s_head + kp) : 0.f;
                    smem.u.sh.sVs[kv_stg][tid] = (kp >= 0) ? __ldg(V_s_head + kp) : 0.f;
                }
                asm volatile("cp.async.commit_group;\n");
            };

            stage_meta32(0, 0);
            if (num_tiles > 1) stage_meta32(1, 1);
            __syncthreads();
            issue32_kv_t4(0, 0);
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();

            int m_cur = 0, m_nxt = 1, m_nxt2 = 2;
            #pragma unroll 1
            for (int ti = 0; ti < num_tiles; ++ti) {
                const int cur = ti & 1, nxt = cur ^ 1;
                const bool has_nxt = (ti + 1 < num_tiles);

                if (has_nxt) issue32_kv_t4(nxt, m_nxt);
                if (ti + 2 < num_tiles) stage_meta32(ti + 2, m_nxt2);

                uint8_t tm_l = smem.tok_m[m_cur][lane_id];
                uint32_t vm_e = v_even ? __ballot_sync(0xffffffffu, ((tm_l >> (qp * 2)) & 1u) != 0u) : 0u;
                uint32_t vm_o = v_odd  ? __ballot_sync(0xffffffffu, ((tm_l >> (qp * 2 + 1)) & 1u) != 0u) : 0u;
                uint32_t vm_any = vm_e | vm_o;

                if (vm_any != 0u) {
                    int32_t Si[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
                    uint32_t b0[4], b1[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int kr = j * 8 + b_ld_r;
                        uint32_t ka = smem_u32(&smem.u.sh.sK[cur][kr][pf2_swz_b256(kr, b_ld_h)]);
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[j]), "=r"(b1[j]) : "r"(ka));
                    }
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        int ch_n = (k + 1) * 2 + b_ld_h;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                         : "+r"(Si[j][0]), "+r"(Si[j][1]), "+r"(Si[j][2]), "+r"(Si[j][3])
                                         : "r"(q_reg[k][0]), "r"(q_reg[k][1]), "r"(q_reg[k][2]), "r"(q_reg[k][3]), "r"(b0[j]), "r"(b1[j]));
                            if (k < 7) {
                                int kr = j * 8 + b_ld_r;
                                uint32_t kan = smem_u32(&smem.u.sh.sK[cur][kr][pf2_swz_b256(kr, ch_n)]);
                                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0[j]), "=r"(b1[j]) : "r"(kan));
                            }
                        }
                    }
                    float S[4][4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int tk0 = j * 8 + t4 * 2, tk1 = tk0 + 1;
                        float2 ks2 = *reinterpret_cast<const float2*>(&smem.u.sh.sKs[cur][tk0]);
                        S[j][0] = ((vm_e >> tk0) & 1u) ? (static_cast<float>(Si[j][0]) * (qs_e * ks2.x)) : -INFINITY;
                        S[j][1] = ((vm_e >> tk1) & 1u) ? (static_cast<float>(Si[j][1]) * (qs_e * ks2.y)) : -INFINITY;
                        S[j][2] = ((vm_o >> tk0) & 1u) ? (static_cast<float>(Si[j][2]) * (qs_o * ks2.x)) : -INFINITY;
                        S[j][3] = ((vm_o >> tk1) & 1u) ? (static_cast<float>(Si[j][3]) * (qs_o * ks2.y)) : -INFINITY;
                    }
                    uint32_t pr[4];
                    float acc_mul_e, acc_mul_o;
                    pf2_softmax_pack_fp8_inplace(S, smem.u.sh.sVs[cur], 0.f, lane_id, t4, m_e, l_e, o_sc_e, m_o, l_o, o_sc_o, pr, acc_mul_e, acc_mul_o);

                    // Immediate PV via 0-BC direct LDS.32 from sV[cur] — ZERO __syncthreads() between QK and PV!
                    const int g_hi = group_id >> 2, g_lo = group_id & 3;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int swd = pf2_swz_v4_d4(t4, i * 2 + g_hi) * 4 + g_lo;
                        b0[i] = smem.u.sh.sV[cur][t4][swd];
                        b1[i] = smem.u.sh.sV[cur][4 + t4][swd];
                        acc[i][0] *= acc_mul_e; acc[i][1] *= acc_mul_e;
                        acc[i][2] *= acc_mul_o; acc[i][3] *= acc_mul_o;
                    }
                    #pragma unroll
                    for (int d8 = 0; d8 < 32; ++d8) {
                        int s = d8 & 3;
                        if (d8 + 4 < 32) {
                            acc[d8 + 4][0] *= acc_mul_e; acc[d8 + 4][1] *= acc_mul_e;
                            acc[d8 + 4][2] *= acc_mul_o; acc[d8 + 4][3] *= acc_mul_o;
                        }
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[d8][0]), "+f"(acc[d8][1]), "+f"(acc[d8][2]), "+f"(acc[d8][3])
                                     : "r"(pr[0]), "r"(pr[1]), "r"(pr[2]), "r"(pr[3]), "r"(b0[s]), "r"(b1[s]));
                        if (d8 + 4 < 32) {
                            int swd = pf2_swz_v4_d4(t4, (d8 + 4) * 2 + g_hi) * 4 + g_lo;
                            b0[s] = smem.u.sh.sV[cur][t4][swd];
                            b1[s] = smem.u.sh.sV[cur][4 + t4][swd];
                        }
                    }
                }

                if (has_nxt) asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
                int tmp_m = m_cur; m_cur = m_nxt; m_nxt = m_nxt2; m_nxt2 = tmp_m;
            }
        }
    }

    // PHASE 2: PRIVATE (TK=32 FP8 QMMA.16832, ZERO TRANSPOSE!) + 2-PAIR STEAL2 (STRICT STACK: 0!)
    // Pack (steal_role:2, partner_qp:2, pair_id:1, h_start_t:13, h_end_t:13) into 1 uint32_t!
    uint32_t steal_meta = static_cast<uint32_t>(qp << 2);
    int own_end_t = (n_sub_in[g * 4 + qp] + 7) >> 3;
    {
        int v0 = (n_sub_in[g * 4 + 0] << 2) | 0;
        int v1 = (n_sub_in[g * 4 + 1] << 2) | 1;
        int v2 = (n_sub_in[g * 4 + 2] << 2) | 2;
        int v3 = (n_sub_in[g * 4 + 3] << 2) | 3;
        auto cs = [](int& a, int& b) { int lo = min(a, b), hi = max(a, b); a = lo; b = hi; };
        cs(v0, v1); cs(v2, v3); cs(v0, v2); cs(v1, v3); cs(v1, v2);
        auto assign_pair = [&](int pid, int dn, int hl, int ndn, int nhl) {
            int diff = ndn - nhl;
            if (diff >= 32 && (q_base + dn * 2 < total_q)) {
                int tot_t = (ndn + 7) >> 3;
                int steal_t = (diff - 16) >> 4;
                if (steal_t < 1) steal_t = 1;
                if (steal_t < tot_t) {
                    int split_t = tot_t - steal_t;
                    if (qp == dn) {
                        steal_meta = 1u | (static_cast<uint32_t>(hl) << 2) | (static_cast<uint32_t>(pid) << 4);
                        own_end_t = split_t;
                    } else if (qp == hl) {
                        steal_meta = 2u | (static_cast<uint32_t>(dn) << 2) | (static_cast<uint32_t>(pid) << 4)
                                   | (static_cast<uint32_t>(split_t) << 5) | (static_cast<uint32_t>(tot_t) << 18);
                    }
                }
            }
        };
        assign_pair(0, v3 & 3, v0 & 3, v3 >> 2, v0 >> 2);
        assign_pair(1, v2 & 3, v1 & 3, v2 >> 2, v1 >> 2);
    }

    const int lt_p = lane_id >> 3, lc_p = lane_id & 7;
    const int g_hi = group_id >> 2, g_lo = group_id & 3;
    int cur_target_qp = qp, cur_t_start = 0, cur_t_end = own_end_t;
    bool cur_ve = v_even, cur_vo = v_odd;
    int cur_n_sub = n_sub_in[g * 4 + qp];

    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        if (pass == 1) {
            if ((steal_meta & 3u) != 2u) break;
            pf2_write_out_bf16_fp8(
                acc, l_e, o_sc_e, l_o, o_sc_o, mq_even, mq_odd, v_even, v_odd,
                H_q, kv_head, lane_id, group_id, t4,
                reinterpret_cast<__nv_bfloat16 (*)[136]>(smem.u.p2[qp]), Out, gate_ptr, g_st_m, g_st_h
            );
            int p_qp = static_cast<int>((steal_meta >> 2) & 3u);
            cur_target_qp = p_qp;
            cur_t_start   = static_cast<int>((steal_meta >> 5) & 0x1FFFu);
            cur_t_end     = static_cast<int>((steal_meta >> 18) & 0x1FFFu);
            cur_n_sub     = n_sub_in[g * 4 + p_qp];
            int d_mq_e = q_base + p_qp * 2, d_mq_o = d_mq_e + 1;
            cur_ve = (d_mq_e < total_q);
            cur_vo = (d_mq_o < total_q);
            pf2_load_quant_q_fp8(
                Q, d_mq_e, d_mq_o, cur_ve, cur_vo, H_q, kv_head, scale_log2,
                lane_id, group_id, a_r, a_h,
                reinterpret_cast<uint8_t (*)[256]>(smem.u.p2[qp][0]),
                reinterpret_cast<float*>(smem.u.p2[qp][1]),
                q_reg, qs_e, qs_o
            );
            #pragma unroll
            for (int d = 0; d < 32; ++d) { acc[d][0] = 0.f; acc[d][1] = 0.f; acc[d][2] = 0.f; acc[d][3] = 0.f; }
            m_e = -INFINITY; l_e = 0.f; o_sc_e = 0.f;
            m_o = -INFINITY; l_o = 0.f; o_sc_o = 0.f;
        }

        if (cur_t_start < cur_t_end && (cur_ve || cur_vo)) {
            const int32_t*  my_sb = sub_blks  + ((int64_t)g * 4 + cur_target_qp) * PF2_MAX_SUB_8;
            const uint16_t* my_sm = sub_masks + ((int64_t)g * 4 + cur_target_qp) * PF2_MAX_SUB_8;

            auto issue_k_half32 = [&](int b4_lane, int off_d, uint8_t (*dst)[128]) __attribute__((always_inline)) {
                const uint8_t* src_c = K_head + off_d + lc_p * 16;
                #pragma unroll 4
                for (int p = 0; p < 8; ++p) {
                    int tk = p * 4 + lt_p;
                    int b4 = __shfl_sync(0xffffffffu, b4_lane, tk >> 2);
                    bool v = (b4 >= 0);
                    int64_t koff = v ? ((int64_t)((b4 << 2) | (tk & 3)) << 8) : 0;
                    pf2_cp_async16_cg(&dst[tk][pf2_swz_b128(tk, lc_p)], v ? (src_c + koff) : src_c, v);
                }
                asm volatile("cp.async.commit_group;\n");
            };
            auto issue_v_half32 = [&](int b4_lane, int off_d4, uint32_t (*dst)[128]) __attribute__((always_inline)) {
                // 8 blocks x 32 d4-chunks (16B each = 128 dims) -> 32 threads do 8 iters!
                const uint8_t* src_c = V_head + (off_d4 + lane_id) * 16;
                #pragma unroll 4
                for (int b = 0; b < 8; ++b) {
                    int b4 = __shfl_sync(0xffffffffu, b4_lane, b);
                    bool v = (b4 >= 0);
                    int64_t voff = v ? ((int64_t)b4 << 10) : 0;
                    pf2_cp_async16_cg(&dst[b][pf2_swz_v4_d4(b, lane_id) * 4], v ? (src_c + voff) : src_c, v);
                }
                asm volatile("cp.async.commit_group;\n");
            };
            auto load_tm32 = [&](int ti, int& b4_lane, uint8_t& tm_lane, float& ks_lane, float& vs_lane) __attribute__((always_inline)) {
                int bi = ti * 8 + (lane_id >> 2), o = lane_id & 3;
                if (bi < cur_n_sub) {
                    int btok = __ldg(my_sb + bi);
                    int kp = btok + o;
                    uint8_t tm = static_cast<uint8_t>((__ldg(my_sm + bi) >> (o * 2)) & 3u);
                    bool v = (btok >= 0 && kp < total_kv4 && tm != 0u);
                    tm_lane = v ? tm : 0u;
                    ks_lane = v ? __ldg(K_s_head + kp) : 0.f;
                    vs_lane = v ? __ldg(V_s_head + kp) : 0.f;
                } else {
                    tm_lane = 0u; ks_lane = 0.f; vs_lane = 0.f;
                }
                int bi_b = ti * 8 + lane_id;
                if (lane_id < 8 && bi_b < cur_n_sub) {
                    int btok = __ldg(my_sb + bi_b);
                    b4_lane = (btok >= 0 && btok < total_kv4) ? (btok >> 2) : -1;
                } else {
                    b4_lane = -1;
                }
            };

            int b4_cur;
            uint8_t tm_cur;
            float ks_cur, vs_cur;
            load_tm32(cur_t_start, b4_cur, tm_cur, ks_cur, vs_cur);
            issue_k_half32(b4_cur, 0,   smem.u.p2[qp][0]);
            issue_k_half32(b4_cur, 128, smem.u.p2[qp][1]);

            uint32_t (*sV_p0)[128] = reinterpret_cast<uint32_t (*)[128]>(smem.u.p2[qp][0]);
            uint32_t (*sV_p1)[128] = reinterpret_cast<uint32_t (*)[128]>(smem.u.p2[qp][1]);

            #pragma unroll 1
            for (int ti = cur_t_start; ti < cur_t_end; ++ti) {
                const bool has_nxt = (ti + 1 < cur_t_end);
                uint32_t vm_e = cur_ve ? __ballot_sync(0xffffffffu, (tm_cur & 1u) != 0u) : 0u;
                uint32_t vm_o = cur_vo ? __ballot_sync(0xffffffffu, (tm_cur & 2u) != 0u) : 0u;
                int32_t Si[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};

                asm volatile("cp.async.wait_group 1;\n");
                {
                    uint32_t b0, b1;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int ch = k * 2 + b_ld_h;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            int kr = j * 8 + b_ld_r;
                            uint32_t ka = smem_u32(&smem.u.p2[qp][0][kr][pf2_swz_b128(kr, ch)]);
                            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ka));
                            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                         : "+r"(Si[j][0]), "+r"(Si[j][1]), "+r"(Si[j][2]), "+r"(Si[j][3])
                                         : "r"(q_reg[k][0]), "r"(q_reg[k][1]), "r"(q_reg[k][2]), "r"(q_reg[k][3]), "r"(b0), "r"(b1));
                        }
                    }
                }
                issue_v_half32(b4_cur, 0, sV_p0);

                asm volatile("cp.async.wait_group 1;\n");
                {
                    uint32_t b0, b1;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int ch = k * 2 + b_ld_h;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            int kr = j * 8 + b_ld_r;
                            uint32_t ka = smem_u32(&smem.u.p2[qp][1][kr][pf2_swz_b128(kr, ch)]);
                            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(ka));
                            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                         : "+r"(Si[j][0]), "+r"(Si[j][1]), "+r"(Si[j][2]), "+r"(Si[j][3])
                                         : "r"(q_reg[4 + k][0]), "r"(q_reg[4 + k][1]), "r"(q_reg[4 + k][2]), "r"(q_reg[4 + k][3]), "r"(b0), "r"(b1));
                        }
                    }
                }
                issue_v_half32(b4_cur, 32, sV_p1);

                float S[4][4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int tk0 = j * 8 + t4 * 2, tk1 = tk0 + 1;
                    float ks0 = __shfl_sync(0xffffffffu, ks_cur, tk0);
                    float ks1 = __shfl_sync(0xffffffffu, ks_cur, tk1);
                    S[j][0] = ((vm_e >> tk0) & 1u) ? (static_cast<float>(Si[j][0]) * (qs_e * ks0)) : -INFINITY;
                    S[j][1] = ((vm_e >> tk1) & 1u) ? (static_cast<float>(Si[j][1]) * (qs_e * ks1)) : -INFINITY;
                    S[j][2] = ((vm_o >> tk0) & 1u) ? (static_cast<float>(Si[j][2]) * (qs_o * ks0)) : -INFINITY;
                    S[j][3] = ((vm_o >> tk1) & 1u) ? (static_cast<float>(Si[j][3]) * (qs_o * ks1)) : -INFINITY;
                }
                uint32_t pr[4];
                float acc_mul_e, acc_mul_o;
                pf2_softmax_pack_fp8_inplace(S, nullptr, vs_cur, lane_id, t4, m_e, l_e, o_sc_e, m_o, l_o, o_sc_o, pr, acc_mul_e, acc_mul_o);

                if (has_nxt) load_tm32(ti + 1, b4_cur, tm_cur, ks_cur, vs_cur);

                // PV_lo directly from sV_p0 (ZERO TRANSPOSE!)
                asm volatile("cp.async.wait_group 1;\n");
                {
                    uint32_t b0[2], b1[2];
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        int swd = pf2_swz_v4_d4(t4, i * 2 + g_hi) * 4 + g_lo;
                        b0[i] = sV_p0[t4][swd];
                        b1[i] = sV_p0[4 + t4][swd];
                        acc[i][0] *= acc_mul_e; acc[i][1] *= acc_mul_e;
                        acc[i][2] *= acc_mul_o; acc[i][3] *= acc_mul_o;
                    }
                    #pragma unroll
                    for (int d8 = 0; d8 < 16; ++d8) {
                        int s = d8 & 1;
                        if (d8 + 2 < 16) {
                            acc[d8 + 2][0] *= acc_mul_e; acc[d8 + 2][1] *= acc_mul_e;
                            acc[d8 + 2][2] *= acc_mul_o; acc[d8 + 2][3] *= acc_mul_o;
                        }
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[d8][0]), "+f"(acc[d8][1]), "+f"(acc[d8][2]), "+f"(acc[d8][3])
                                     : "r"(pr[0]), "r"(pr[1]), "r"(pr[2]), "r"(pr[3]), "r"(b0[s]), "r"(b1[s]));
                        if (d8 + 2 < 16) {
                            int swd = pf2_swz_v4_d4(t4, (d8 + 2) * 2 + g_hi) * 4 + g_lo;
                            b0[s] = sV_p0[t4][swd];
                            b1[s] = sV_p0[4 + t4][swd];
                        }
                    }
                }
                if (has_nxt) issue_k_half32(b4_cur, 0, smem.u.p2[qp][0]);

                // PV_hi directly from sV_p1 (ZERO TRANSPOSE!)
                if (has_nxt) asm volatile("cp.async.wait_group 1;\n");
                else         asm volatile("cp.async.wait_group 0;\n");
                {
                    uint32_t b0[2], b1[2];
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        int swd = pf2_swz_v4_d4(t4, i * 2 + g_hi) * 4 + g_lo;
                        b0[i] = sV_p1[t4][swd];
                        b1[i] = sV_p1[4 + t4][swd];
                        acc[16 + i][0] *= acc_mul_e; acc[16 + i][1] *= acc_mul_e;
                        acc[16 + i][2] *= acc_mul_o; acc[16 + i][3] *= acc_mul_o;
                    }
                    #pragma unroll
                    for (int d8 = 0; d8 < 16; ++d8) {
                        int s = d8 & 1;
                        if (d8 + 2 < 16) {
                            acc[16 + d8 + 2][0] *= acc_mul_e; acc[16 + d8 + 2][1] *= acc_mul_e;
                            acc[16 + d8 + 2][2] *= acc_mul_o; acc[16 + d8 + 2][3] *= acc_mul_o;
                        }
                        asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(acc[16 + d8][0]), "+f"(acc[16 + d8][1]), "+f"(acc[16 + d8][2]), "+f"(acc[16 + d8][3])
                                     : "r"(pr[0]), "r"(pr[1]), "r"(pr[2]), "r"(pr[3]), "r"(b0[s]), "r"(b1[s]));
                        if (d8 + 2 < 16) {
                            int swd = pf2_swz_v4_d4(t4, (d8 + 2) * 2 + g_hi) * 4 + g_lo;
                            b0[s] = sV_p1[t4][swd];
                            b1[s] = sV_p1[4 + t4][swd];
                        }
                    }
                }
                if (has_nxt) issue_k_half32(b4_cur, 128, smem.u.p2[qp][1]);
            }
        }
    }

    const int s_role = static_cast<int>(steal_meta & 3u);
    const int s_partner = static_cast<int>((steal_meta >> 2) & 3u);
    const int s_pair = static_cast<int>((steal_meta >> 4) & 1u);
    if (s_role == 2) {
        float sc_e = (l_e > 0.f) ? (o_sc_e / l_e) : 0.f;
        float sc_o = (l_o > 0.f) ? (o_sc_o / l_o) : 0.f;
        if (t4 == 0) {
            smem.ml_exch[s_pair][group_id]     = make_float2(m_e, l_e);
            smem.ml_exch[s_pair][group_id + 8] = make_float2(m_o, l_o);
        }
        __half (*Oh)[256] = reinterpret_cast<__half (*)[256]>(smem.u.p2[qp]);
        #pragma unroll
        for (int d8 = 0; d8 < 32; ++d8) {
            *reinterpret_cast<__half2*>(&Oh[group_id][pf2_swz_h(group_id, d8) + t4 * 2]) =
                __floats2half2_rn(acc[d8][0] * sc_e, acc[d8][1] * sc_e);
            *reinterpret_cast<__half2*>(&Oh[group_id + 8][pf2_swz_h(group_id + 8, d8) + t4 * 2]) =
                __floats2half2_rn(acc[d8][2] * sc_o, acc[d8][3] * sc_o);
        }
        pf2_sync_64(s_pair);
        return;
    } else if (s_role == 1) {
        pf2_sync_64(s_pair);
        float2 ml_h_e = smem.ml_exch[s_pair][group_id];
        float2 ml_h_o = smem.ml_exch[s_pair][group_id + 8];
        float me_f = fmaxf(m_e, ml_h_e.x), me_s = (me_f == -INFINITY) ? 0.f : me_f;
        float mo_f = fmaxf(m_o, ml_h_o.x), mo_s = (mo_f == -INFINITY) ? 0.f : mo_f;
        float ed_e = exp2f(m_e - me_s), wh_e = ml_h_e.y * exp2f(ml_h_e.x - me_s);
        float ed_o = exp2f(m_o - mo_s), wh_o = ml_h_o.y * exp2f(ml_h_o.x - mo_s);
        float wd_e = ed_e * o_sc_e;
        float wd_o = ed_o * o_sc_o;
        l_e = l_e * ed_e + wh_e;
        l_o = l_o * ed_o + wh_o;
        o_sc_e = 1.0f;
        o_sc_o = 1.0f;
        const __half (*Oh)[256] = reinterpret_cast<const __half (*)[256]>(smem.u.p2[s_partner]);
        #pragma unroll
        for (int d8 = 0; d8 < 32; ++d8) {
            float2 he = __half22float2(*reinterpret_cast<const __half2*>(&Oh[group_id][pf2_swz_h(group_id, d8) + t4 * 2]));
            float2 ho = __half22float2(*reinterpret_cast<const __half2*>(&Oh[group_id + 8][pf2_swz_h(group_id + 8, d8) + t4 * 2]));
            acc[d8][0] = acc[d8][0] * wd_e + he.x * wh_e;
            acc[d8][1] = acc[d8][1] * wd_e + he.y * wh_e;
            acc[d8][2] = acc[d8][2] * wd_o + ho.x * wh_o;
            acc[d8][3] = acc[d8][3] * wd_o + ho.y * wh_o;
        }
    }

    pf2_write_out_bf16_fp8(
        acc, l_e, o_sc_e, l_o, o_sc_o, mq_even, mq_odd, v_even, v_odd,
        H_q, kv_head, lane_id, group_id, t4,
        reinterpret_cast<__nv_bfloat16 (*)[136]>(smem.u.p2[qp]), Out, gate_ptr, g_st_m, g_st_h
    );
}

struct ScratchPF2 {
    torch::Tensor K_f16, V_f16, sh_blks, sh_masks, n_sh, sub_blks, sub_masks, n_sub, g_status, g_work, g_order;
    torch::Tensor K_fp8, V_fp8, K_s, V_s;
    int cap_kv = 0, cap_kv_fp8 = 0, cap_g8 = 0;
};
static ScratchPF2 g_pf2;

torch::Tensor qsa_prefill_nvfp4_v2(
    torch::Tensor q, // [total_q, 16, 256] bf16 contiguous
    torch::Tensor k_codes, torch::Tensor k_scales,
    torch::Tensor v_codes, torch::Tensor v_scales,
    torch::Tensor req_to_token,
    torch::Tensor req_indices,
    torch::Tensor topk_indices,
    torch::Tensor cu_q,
    torch::Tensor cu_kv,
    torch::Tensor kv_lens,
    int total_kv,
    double softmax_scale,
    int64_t host_kc_ptr, int64_t host_ks_ptr,
    int64_t host_vc_ptr, int64_t host_vs_ptr,
    int64_t n_gpu_slots,
    c10::optional<torch::Tensor> output_gate = c10::nullopt
) {
    int total_q = q.size(0);
    int num_kv_heads = k_codes.size(1);
    int batch = cu_q.size(0) - 1;
    int topk = topk_indices.size(-1);
    if (total_q == 0 || batch == 0) return torch::empty_like(q);
    if (total_kv <= 0 || topk <= 0) return torch::zeros_like(q);

    static int max_kv_cap = []() {
        const char* env = std::getenv("SGLANG_QWEN4_SM89_QSA_PF_V2_MAX_KV");
        return env ? std::atoi(env) : 131072;
    }();
    if (total_q < 64 || num_kv_heads != 2 || topk_indices.dim() != 2 || total_kv > max_kv_cap) {
        return qsa_prefill_nvfp4_w4a8(
            q, k_codes, k_scales, v_codes, v_scales,
            req_to_token, req_indices, topk_indices, cu_q, kv_lens,
            softmax_scale, host_kc_ptr, host_ks_ptr, host_vc_ptr, host_vs_ptr, n_gpu_slots,
            output_gate
        );
    }

    // 0: 100% Bit-Exact FP16 BQ=8 + fused gate | 1 (or 3): Zero-Transpose 1-Barrier 2-CTA/SM FP8 QMMA.16832 BQ=8 + fused gate
    static int v24_mode = []() {
        const char* env = std::getenv("SGLANG_QWEN4_SM89_QSA_PF_V24");
        return env ? std::atoi(env) : 1;
    }();

    const __nv_bfloat16* gate_ptr = nullptr;
    int64_t g_st_m = 0, g_st_h = 0;
    if (output_gate.has_value() && output_gate->defined() && output_gate->numel() > 0) {
        const auto& gt = *output_gate;
        if (gt.scalar_type() == torch::kBFloat16 && gt.stride(-1) == 1) {
            gate_ptr = reinterpret_cast<const __nv_bfloat16*>(gt.data_ptr());
            g_st_m = gt.stride(0);
            g_st_h = (gt.dim() == 3) ? gt.stride(1) : 256;
        }
    }

    auto out = torch::empty_like(q);
    auto hopt = q.options().dtype(torch::kFloat16);
    auto fopt = q.options().dtype(torch::kFloat32);
    auto iopt = q.options().dtype(torch::kInt32);
    auto u16  = q.options().dtype(torch::kInt16);
    auto u8   = q.options().dtype(torch::kUInt8);
    auto stream = at::cuda::getCurrentCUDAStream();
    float sl2 = static_cast<float>(softmax_scale * LOG2E);

    int num_g8 = (total_q + 7) >> 3;

    torch::Tensor sh_blks, sh_masks, n_sh, sub_blks, sub_masks, n_sub, g_status, g_work, g_order;
    if (num_g8 <= 2048) {
        if (num_g8 > g_pf2.cap_g8) {
            g_pf2.sh_blks   = torch::empty({(int64_t)num_g8 * PF2_MAX_SH_8}, iopt);
            g_pf2.sh_masks  = torch::empty({(int64_t)num_g8 * PF2_MAX_SH_8}, iopt);
            g_pf2.n_sh      = torch::empty({num_g8}, iopt);
            g_pf2.sub_blks  = torch::empty({(int64_t)num_g8 * 4 * PF2_MAX_SUB_8}, iopt);
            g_pf2.sub_masks = torch::empty({(int64_t)num_g8 * 4 * PF2_MAX_SUB_8}, u16);
            g_pf2.n_sub     = torch::empty({num_g8 * 4}, iopt);
            g_pf2.g_status  = torch::empty({num_g8}, iopt);
            g_pf2.g_work    = torch::empty({num_g8}, u8);
            g_pf2.g_order   = torch::empty({num_g8}, iopt);
            g_pf2.cap_g8 = num_g8;
        }
        sh_blks = g_pf2.sh_blks; sh_masks = g_pf2.sh_masks; n_sh = g_pf2.n_sh;
        sub_blks = g_pf2.sub_blks; sub_masks = g_pf2.sub_masks; n_sub = g_pf2.n_sub;
        g_status = g_pf2.g_status; g_work = g_pf2.g_work; g_order = g_pf2.g_order;
    } else {
        sh_blks   = torch::empty({(int64_t)num_g8 * PF2_MAX_SH_8}, iopt);
        sh_masks  = torch::empty({(int64_t)num_g8 * PF2_MAX_SH_8}, iopt);
        n_sh      = torch::empty({num_g8}, iopt);
        sub_blks  = torch::empty({(int64_t)num_g8 * 4 * PF2_MAX_SUB_8}, iopt);
        sub_masks = torch::empty({(int64_t)num_g8 * 4 * PF2_MAX_SUB_8}, u16);
        n_sub     = torch::empty({num_g8 * 4}, iopt);
        g_status  = torch::empty({num_g8}, iopt);
        g_work    = torch::empty({num_g8}, u8);
        g_order   = torch::empty({num_g8}, iopt);
    }

    static bool g_pf2_cfg = false;
    if (!g_pf2_cfg) {
        cudaFuncSetAttribute(qsa_sched_bq8_v2_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 4096 * 8);
        cudaFuncSetAttribute(sm89_qsa_prefill_nvfp4_bq8_steal2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(PF2Smem));
        cudaFuncSetAttribute(sm89_qsa_prefill_nvfp4_bq8_steal2_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(sm89_qsa_prefill_nvfp4_bq8_fp8_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(PF2Smem8FP8));
        cudaFuncSetAttribute(sm89_qsa_prefill_nvfp4_bq8_fp8_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        g_pf2_cfg = true;
    }

    if (v24_mode >= 1) {
        // Variant B-8: Zero-Transpose 1-Barrier 2-CTA/SM Dynamic Per-Token FP8 QMMA.16832 (BQ=8)
        torch::Tensor cu_kv4 = cu_kv;
        int total_kv4 = (total_kv + 3) & ~3;
        if (batch > 1) {
            auto kv_aligned = (kv_lens + 3).bitwise_and(~3);
            cu_kv4 = torch::empty({batch + 1}, iopt);
            cu_kv4[0] = 0;
            auto cu_tail = cu_kv4.slice(0, 1, batch + 1);
            torch::cumsum_out(cu_tail, kv_aligned, 0);
            total_kv4 = total_kv + batch * 4;
            total_kv4 = (total_kv4 + 3) & ~3;
        }
        int num_blks4 = total_kv4 >> 2;

        // 1. Schedule with 4-token aligned cu_kv4
        qsa_sched_bq8_v2_k<<<num_g8, 256, 4096 * 8, stream>>>(
            topk_indices.data_ptr<int32_t>(), cu_q.data_ptr<int32_t>(),
            cu_kv4.data_ptr<int32_t>(), kv_lens.data_ptr<int32_t>(),
            sh_blks.data_ptr<int32_t>(), reinterpret_cast<uint32_t*>(sh_masks.data_ptr()), n_sh.data_ptr<int32_t>(),
            sub_blks.data_ptr<int32_t>(), reinterpret_cast<uint16_t*>(sub_masks.data_ptr()), n_sub.data_ptr<int32_t>(),
            g_status.data_ptr<int32_t>(), g_work.data_ptr<uint8_t>(),
            total_q, batch, total_kv4, topk, topk_indices.stride(0)
        );
        qsa_sort_lpt64_v2_k<<<1, 256, 0, stream>>>(
            g_work.data_ptr<uint8_t>(), g_order.data_ptr<int32_t>(), num_g8
        );

        torch::Tensor K_fp8, V_fp8, K_s, V_s;
        if (total_kv4 <= 65536) {
            if (total_kv4 > g_pf2.cap_kv_fp8) {
                g_pf2.K_fp8 = torch::empty({num_kv_heads, total_kv4, 256}, u8);
                g_pf2.V_fp8 = torch::empty({num_kv_heads, total_kv4, 256}, u8);
                g_pf2.K_s   = torch::empty({num_kv_heads, total_kv4}, fopt);
                g_pf2.V_s   = torch::empty({num_kv_heads, total_kv4}, fopt);
                g_pf2.cap_kv_fp8 = total_kv4;
            }
            K_fp8 = g_pf2.K_fp8; V_fp8 = g_pf2.V_fp8;
            K_s   = g_pf2.K_s;   V_s   = g_pf2.V_s;
        } else {
            K_fp8 = torch::empty({num_kv_heads, total_kv4, 256}, u8);
            V_fp8 = torch::empty({num_kv_heads, total_kv4, 256}, u8);
            K_s   = torch::empty({num_kv_heads, total_kv4}, fopt);
            V_s   = torch::empty({num_kv_heads, total_kv4}, fopt);
        }
        int total_blks = num_blks4 * num_kv_heads;
        dequant_nvfp4_kv_fp8_t4_v2_k<<<(total_blks + 3) >> 2, 256, 0, stream>>>(
            k_codes.data_ptr<uint8_t>(), k_scales.data_ptr<uint8_t>(),
            v_codes.data_ptr<uint8_t>(), v_scales.data_ptr<uint8_t>(),
            reinterpret_cast<const uint8_t*>(host_kc_ptr), reinterpret_cast<const uint8_t*>(host_ks_ptr),
            reinterpret_cast<const uint8_t*>(host_vc_ptr), reinterpret_cast<const uint8_t*>(host_vs_ptr),
            n_gpu_slots,
            req_to_token.data_ptr<int32_t>(), req_indices.data_ptr<int32_t>(),
            cu_kv4.data_ptr<int32_t>(), kv_lens.data_ptr<int32_t>(),
            K_fp8.data_ptr<uint8_t>(), V_fp8.data_ptr<uint8_t>(),
            K_s.data_ptr<float>(), V_s.data_ptr<float>(),
            batch, num_blks4, num_kv_heads, static_cast<int>(req_to_token.stride(0))
        );
        dim3 attn_grid = (total_kv4 > 73728) ? dim3(num_g8, num_kv_heads) : dim3(num_g8 * num_kv_heads, 1);
        sm89_qsa_prefill_nvfp4_bq8_fp8_kernel<<<attn_grid, 128, sizeof(PF2Smem8FP8), stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
            K_fp8.data_ptr<uint8_t>(), V_fp8.data_ptr<uint8_t>(),
            K_s.data_ptr<float>(), V_s.data_ptr<float>(),
            sh_blks.data_ptr<int32_t>(), reinterpret_cast<const uint32_t*>(sh_masks.data_ptr()), n_sh.data_ptr<int32_t>(),
            sub_blks.data_ptr<int32_t>(), reinterpret_cast<const uint16_t*>(sub_masks.data_ptr()), n_sub.data_ptr<int32_t>(),
            g_status.data_ptr<int32_t>(), g_order.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            total_q, total_kv4, num_kv_heads, sl2, num_g8,
            gate_ptr, g_st_m, g_st_h
        );
    } else {
        // 1. Schedule FIRST
        qsa_sched_bq8_v2_k<<<num_g8, 256, 4096 * 8, stream>>>(
            topk_indices.data_ptr<int32_t>(), cu_q.data_ptr<int32_t>(),
            cu_kv.data_ptr<int32_t>(), kv_lens.data_ptr<int32_t>(),
            sh_blks.data_ptr<int32_t>(), reinterpret_cast<uint32_t*>(sh_masks.data_ptr()), n_sh.data_ptr<int32_t>(),
            sub_blks.data_ptr<int32_t>(), reinterpret_cast<uint16_t*>(sub_masks.data_ptr()), n_sub.data_ptr<int32_t>(),
            g_status.data_ptr<int32_t>(), g_work.data_ptr<uint8_t>(),
            total_q, batch, total_kv, topk, topk_indices.stride(0)
        );
        // 2. 64-Bucket Global-LPT Tile-Swizzle Sort
        qsa_sort_lpt64_v2_k<<<1, 256, 0, stream>>>(
            g_work.data_ptr<uint8_t>(), g_order.data_ptr<int32_t>(), num_g8
        );
        torch::Tensor K_f16, V_f16;
        if (total_kv <= 36864) {
            if (total_kv > g_pf2.cap_kv) {
                g_pf2.K_f16 = torch::empty({num_kv_heads, total_kv, 256}, hopt);
                g_pf2.V_f16 = torch::empty({num_kv_heads, total_kv, 256}, hopt);
                g_pf2.cap_kv = total_kv;
            }
            K_f16 = g_pf2.K_f16;
            V_f16 = g_pf2.V_f16;
        } else {
            K_f16 = torch::empty({num_kv_heads, total_kv, 256}, hopt);
            V_f16 = torch::empty({num_kv_heads, total_kv, 256}, hopt);
        }
        // 3. Bit-Exact LOP3+HMUL2 Dequant NVFP4 -> Contiguous FP16
        int tw = total_kv * num_kv_heads * 16;
        dequant_nvfp4_kv_f16_v2_k<<<(tw + 255) >> 8, 256, 0, stream>>>(
            k_codes.data_ptr<uint8_t>(), k_scales.data_ptr<uint8_t>(),
            v_codes.data_ptr<uint8_t>(), v_scales.data_ptr<uint8_t>(),
            reinterpret_cast<const uint8_t*>(host_kc_ptr), reinterpret_cast<const uint8_t*>(host_ks_ptr),
            reinterpret_cast<const uint8_t*>(host_vc_ptr), reinterpret_cast<const uint8_t*>(host_vs_ptr),
            n_gpu_slots,
            req_to_token.data_ptr<int32_t>(), req_indices.data_ptr<int32_t>(),
            cu_kv.data_ptr<int32_t>(),
            reinterpret_cast<__half*>(K_f16.data_ptr()), reinterpret_cast<__half*>(V_f16.data_ptr()),
            batch, total_kv, num_kv_heads, static_cast<int>(req_to_token.stride(0))
        );
        // 4. Zero-Spill BQ=8 FP16 + Fused output_gate
        dim3 attn_grid = (total_kv > 36864) ? dim3(num_g8, num_kv_heads) : dim3(num_g8 * num_kv_heads, 1);
        sm89_qsa_prefill_nvfp4_bq8_steal2_kernel<<<attn_grid, 128, sizeof(PF2Smem), stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
            reinterpret_cast<const __half*>(K_f16.data_ptr()), reinterpret_cast<const __half*>(V_f16.data_ptr()),
            sh_blks.data_ptr<int32_t>(), reinterpret_cast<const uint32_t*>(sh_masks.data_ptr()), n_sh.data_ptr<int32_t>(),
            sub_blks.data_ptr<int32_t>(), reinterpret_cast<const uint16_t*>(sub_masks.data_ptr()), n_sub.data_ptr<int32_t>(),
            g_status.data_ptr<int32_t>(), g_order.data_ptr<int32_t>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            total_q, total_kv, num_kv_heads, sl2, num_g8,
            gate_ptr, g_st_m, g_st_h
        );
    }
    // 5. Zero-Sync Per-Group Fallback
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
        topk_indices.stride(0), 0,
        sl2,
        g_status.data_ptr<int32_t>(),
        3,
        gate_ptr, g_st_m, g_st_h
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
    m.def("qsa_prefill_nvfp4_w4a8", &sm89_qwen4_p2::qsa_prefill_nvfp4_w4a8,
          py::arg("q"), py::arg("k_codes"), py::arg("k_scales"), py::arg("v_codes"), py::arg("v_scales"),
          py::arg("req_to_token"), py::arg("req_indices"), py::arg("topk_indices"),
          py::arg("cu_q"), py::arg("kv_lens"), py::arg("softmax_scale"),
          py::arg("host_kc_ptr"), py::arg("host_ks_ptr"), py::arg("host_vc_ptr"), py::arg("host_vs_ptr"),
          py::arg("n_gpu_slots"), py::arg("output_gate") = py::none());
    m.def("qsa_prefill_nvfp4_v2", &sm89_qwen4_p2::qsa_prefill_nvfp4_v2,
          py::arg("q"), py::arg("k_codes"), py::arg("k_scales"), py::arg("v_codes"), py::arg("v_scales"),
          py::arg("req_to_token"), py::arg("req_indices"), py::arg("topk_indices"),
          py::arg("cu_q"), py::arg("cu_kv"), py::arg("kv_lens"), py::arg("total_kv"),
          py::arg("softmax_scale"),
          py::arg("host_kc_ptr"), py::arg("host_ks_ptr"), py::arg("host_vc_ptr"), py::arg("host_vs_ptr"),
          py::arg("n_gpu_slots"), py::arg("output_gate") = py::none());

    py::class_<sm89_qwen4_p2::LazyHostNvfp4KvPool>(m, "LazyHostNvfp4KvPool")
        .def(py::init<int, int64_t, int, int, int64_t>())
        .def("ensure_pinned", &sm89_qwen4_p2::LazyHostNvfp4KvPool::ensure_pinned)
        .def("trim_to", &sm89_qwen4_p2::LazyHostNvfp4KvPool::trim_to)
        .def("get_layer_ptrs", &sm89_qwen4_p2::LazyHostNvfp4KvPool::get_layer_ptrs)
        .def("pinned_slots", &sm89_qwen4_p2::LazyHostNvfp4KvPool::pinned_slots)
        .def("max_host_slots", &sm89_qwen4_p2::LazyHostNvfp4KvPool::max_host_slots)
        .def("pinned_bytes", &sm89_qwen4_p2::LazyHostNvfp4KvPool::pinned_bytes);
}
