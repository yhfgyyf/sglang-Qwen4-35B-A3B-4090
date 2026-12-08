// SM89 (RTX 4090) P3 Fused HyperConnection + Warp-Resident GDN Recurrent Extension
// Target: Qwen4-35B-A3B-FP8 (hc=4, hs=2048, D=8192, lowrank=256; GDN H=16, HV=32, K=128, V=128)
//
// Kernels:
//   1. sm89_hc_mix:
//        - M <= 16: streaming warp-GEMV down (*0.25 + silu) + coalesced warp-GEMV up (sigmoid * x + mean)
//                   with ZERO software grid barriers and ZERO atomics.
//        - M > 16 : cuBLAS BF16 down + scale_silu + SM89 m16n8k16 BF16 Tensor Core fused up+sigmoid*x+mean
//                   (NEVER materializes [M, 8192] gate tensor -> saves ~20 GB DRAM per 8192-tok prefill chunk!).
//   2. sm89_hc_combine_and_norm:
//        - Single-pass fused inject-gate + residual-add (BF16 rounded) + GroupedGemmaRMSNorm (4 x 2048)
//          for ALL M (grid=(4, M) for M<=32; grid=(M, 1) for M>32). Eliminates 80 separate norm DRAM passes!
//   3. sm89_gdn_recurrent_update:
//        - Warp-resident GDN recurrent update (1 warp per (b, hv, v_col), 4 contiguous K elements/lane,
//          uint2 coalesced 256B/warp loads/stores, ~36 regs -> 100% Occupancy, 0 spill!).
//          Supports both decode and DFlash2 target_verify (T=1..8, intermediate_states_buffer,
//          round_state_to_bf16, round_beta_to_input_dtype, varlen cu_seqlens + padding clear).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublasLt.h>
#include <unordered_map>
#include <mutex>
#include <cstdint>
#include <cmath>
#include <cstdlib>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float dot8_bf16(const int4& a, const int4& b) {
    const __nv_bfloat162* a2 = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fa = __bfloat1622float2(a2[i]);
        float2 fb = __bfloat1622float2(b2[i]);
        sum = fmaf(fa.x, fb.x, sum);
        sum = fmaf(fa.y, fb.y, sum);
    }
    return sum;
}

__device__ __forceinline__ void unpack8_bf16(const int4& v, float out[8]) {
    const __nv_bfloat162* v2 = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(v2[i]);
        out[2 * i] = f.x;
        out[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ float dot8_f_bf16(const float w[8], const int4& x) {
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 fx = __bfloat1622float2(x2[i]);
        sum = fmaf(w[2 * i], fx.x, sum);
        sum = fmaf(w[2 * i + 1], fx.y, sum);
    }
    return sum;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float exact_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// ============================================================================
// 1A. HC MIX SMALL-M (M <= 16): Down GEMV + Coalesced Fused Up GEMV
// ============================================================================

template <int MAX_M>
__global__ void hc_mix_down_small_m_kernel(
    const __nv_bfloat16* __restrict__ x_normed, // [M, 8192]
    const __nv_bfloat16* __restrict__ w_down,   // [256, 8192]
    __nv_bfloat16* __restrict__ h_out,          // [M, 256]
    int M
) {
    constexpr int D = 8192;
    constexpr int R = 256;
    const int r = blockIdx.x; // 0..255
    const int tid = threadIdx.x; // 0..255 (8 warps)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int4* w_row = reinterpret_cast<const int4*>(w_down + static_cast<int64_t>(r) * D);
    // 8192 / 8 = 1024 int4s -> 4 iterations per thread across 256 threads
#pragma unroll
    for (int k4 = tid; k4 < (D / 8); k4 += 256) {
        int4 wv = w_row[k4];
        float wf[8];
        unpack8_bf16(wv, wf);
        for (int m = 0; m < M; ++m) {
            const int4* x_row = reinterpret_cast<const int4*>(x_normed + static_cast<int64_t>(m) * D);
            int4 xv = x_row[k4];
            acc[m] += dot8_f_bf16(wf, xv);
        }
    }

    __shared__ float smem[8][MAX_M];
    for (int m = 0; m < M; ++m) {
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) smem[warp_id][m] = s;
    }
    __syncthreads();

    if (tid < M) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) total += smem[w][tid];
        // Matches F.silu(F.linear(x, w_down) / hc) in BF16/FP32
        float v = total * 0.25f;
        float silu_v = v * exact_sigmoid(v);
        h_out[tid * R + r] = __float2bfloat16(silu_v);
    }
}

template <int MAX_M>
__global__ void hc_mix_up_fuse_small_m_kernel(
    const __nv_bfloat16* __restrict__ h_in,     // [M, 256]
    const __nv_bfloat16* __restrict__ w_up,     // [8192, 256]
    const __nv_bfloat16* __restrict__ x_normed, // [M, 8192]
    __nv_bfloat16* __restrict__ out,            // [M, 2048]
    int M
) {
    constexpr int HS = 2048;
    constexpr int D = 8192;
    constexpr int R = 256;
    const int tid = threadIdx.x; // 0..255 (8 warps)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int j = blockIdx.x * 8 + warp_id; // 0..2047

    __shared__ __nv_bfloat16 s_h[MAX_M][R];
    // Load h_in [M, 256] into SMEM using int4 (32 int4s per row)
    const int total_int4 = M * (R / 8);
    const int4* h_in4 = reinterpret_cast<const int4*>(h_in);
    int4* s_h4 = reinterpret_cast<int4*>(&s_h[0][0]);
    for (int idx = tid; idx < total_int4; idx += 256) {
        s_h4[idx] = h_in4[idx];
    }
    __syncthreads();

    float out_acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) out_acc[m] = 0.0f;

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int row_idx = c * HS + j;
        // 256 BF16s = 32 int4s -> 1 coalesced int4 per lane (512B/warp = 4 cache lines)
        int4 wv = reinterpret_cast<const int4*>(w_up + static_cast<int64_t>(row_idx) * R)[lane];
        float wf[8];
        unpack8_bf16(wv, wf);

        for (int m = 0; m < M; ++m) {
            int4 hv = reinterpret_cast<const int4*>(&s_h[m][0])[lane];
            float d = dot8_f_bf16(wf, hv);
            d = warp_reduce_sum(d);
            if (lane == 0) {
                float g = exact_sigmoid(d);
                float xv = __bfloat162float(x_normed[static_cast<int64_t>(m) * D + row_idx]);
                out_acc[m] = fmaf(g, xv, out_acc[m]);
            }
        }
    }

    if (lane == 0) {
        for (int m = 0; m < M; ++m) {
            out[static_cast<int64_t>(m) * HS + j] = __float2bfloat16(out_acc[m] * 0.25f);
        }
    }
}

// ============================================================================
// 1B. HC MIX LARGE-M (M > 16): Scale-SiLU + SM89 m16n8k16 BF16 MMA Fused Up
// ============================================================================

__global__ void scale_silu_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ h,
    int64_t numel
) {
    const int64_t idx4 = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x);
    const int64_t n4 = numel >> 3;
    if (idx4 < n4) {
        int4 v = reinterpret_cast<int4*>(h)[idx4];
        __nv_bfloat162* v2 = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(v2[i]);
            float x0 = f.x * 0.25f;
            float x1 = f.y * 0.25f;
            v2[i] = __floats2bfloat162_rn(x0 * exact_sigmoid(x0), x1 * exact_sigmoid(x1));
        }
        reinterpret_cast<int4*>(h)[idx4] = v;
    }
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_dst, const void* gmem_src, bool pred) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int sb = pred ? 16 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(smem_addr), "l"(gmem_src), "r"(sb)
    );
}

__device__ __forceinline__ void prefetch_l1(const void* p) {
    asm volatile("prefetch.global.L1 [%0];\n" :: "l"(p));
}

__device__ __forceinline__ __nv_bfloat162 ld_cs_bf162(const __nv_bfloat16* p) {
    uint32_t u;
    asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(u) : "l"(p));
    return *reinterpret_cast<const __nv_bfloat162*>(&u);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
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

__device__ __forceinline__ uint32_t smem_u32_p3(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

// SM89 BF16 Tensor Core fused Up + Sigmoid * x_normed + Mean(hc=4) — V2 Zero-Bank-Conflict ldmatrix.x4
// Tile: BM in {32, 64}, BN=64 (of HS=2048), K=256 (BK=64, 4 stages — halves barriers & doubles coalescing).
// 8 warps/CTA (256 threads):
//   - BM=64 (M > 512): 4x2 warp grid (each warp 16x32, 2x ldmatrix.x4 for B), 48 KB SMEM -> 2 CTAs/SM (33.3% Occ)
//   - BM=32 (M <= 512): 2x4 warp grid (each warp 16x16, 1x ldmatrix.x4 for B), 32 KB SMEM -> 256 CTAs @ M=256 (33.3% Occ, 4x vs old!)
// XOR swizzle on 8x16B (128B) rows gives 0.00% LD & ST SMEM bank conflicts, 4x fewer MIO ops, and 128B coalesced out stores!
template <int BM, int WARP_M, int WARP_N, bool STREAM_OUT = false>
__global__ void __launch_bounds__(256, 2) hc_mix_up_fuse_mma_v2_kernel(
    const __nv_bfloat16* __restrict__ h_in,     // [M, 256]
    const __nv_bfloat16* __restrict__ w_up,     // [8192, 256]
    const __nv_bfloat16* __restrict__ x_normed, // [M, 8192]
    __nv_bfloat16* __restrict__ out,            // [M, 2048]
    int M
) {
    static_assert(WARP_M * WARP_N == 8, "Requires 8 warps (256 threads)");
    constexpr int HS = 2048;
    constexpr int D = 8192;
    constexpr int R = 256;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int WN_COLS = BN / WARP_N;
    constexpr int NT = WN_COLS / 8;
    constexpr int NP = NT / 2;

    __shared__ __align__(128) __nv_bfloat16 s_h[BM][R];
    __shared__ __align__(128) __nv_bfloat16 s_w[2][BN][BK];

    const int j0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;
    const int tid = threadIdx.x;    // 0..255
    const int warp_id = tid >> 5;   // 0..7
    const int lane = tid & 31;      // 0..31
    const int gid = lane >> 2;      // 0..7
    const int tid_g = lane & 3;     // 0..3
    const int wm = warp_id / WARP_N;
    const int wn = warp_id % WARP_N;
    const int wn_col_base = wn * WN_COLS;

    // Load h_in[m0..m0+BM-1, 0..255] into s_h ONCE (BM*32 16B chunks -> BM/8 iters per thread)
    constexpr int H_ITERS = (BM * 32) / 256;
#pragma unroll
    for (int it = 0; it < H_ITERS; ++it) {
        const int lin = it * 256 + tid;
        const int r = lin >> 5;
        const int ch = lin & 31;
        const int phys_ch = ch ^ (r & 7);
        const int gm = m0 + r;
        cp_async_ca_16(&s_h[r][phys_ch * 8],
                       h_in + static_cast<int64_t>(gm) * R + ch * 8,
                       gm < M);
    }
    asm volatile("cp.async.commit_group;\n");

    float out_acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        out_acc[nt][0] = 0.0f;
        out_acc[nt][1] = 0.0f;
        out_acc[nt][2] = 0.0f;
        out_acc[nt][3] = 0.0f;
    }

    // Load BN x BK (64 x 64) tile of w_up into s_w[stage]: 512 16B chunks -> 2 per thread
    // 128B full-cacheline coalesced global loads + 0% SMEM ST & LD bank conflicts via ch ^ (r & 7)
    auto load_w_tile = [&](int stage, int c, int k_tile) {
        const int k_base = k_tile * BK;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int lin = it * 256 + tid;
            const int r = lin >> 3;  // 0..63
            const int ch = lin & 7;  // 0..7
            const int phys_ch = ch ^ (r & 7);
            const int w_row = c * HS + j0 + r;
            cp_async_ca_16(&s_w[stage][r][phys_ch * 8],
                           w_up + static_cast<int64_t>(w_row) * R + k_base + ch * 8,
                           true);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    const int wr0 = wm * 16 + gid;
    const int wr1 = wr0 + 8;
    const int a_ld_row = wm * 16 + (lane & 15);
    const int a_ld_c_off = lane >> 4;
    const int b_ld_r_off = ((lane >> 4) * 8) + (lane & 7);
    const int b_ld_c_off = (lane >> 3) & 1;

    load_w_tile(0, 0, 0);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    for (int c = 0; c < 4; ++c) {
        float gate_acc[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            gate_acc[nt][0] = 0.0f;
            gate_acc[nt][1] = 0.0f;
            gate_acc[nt][2] = 0.0f;
            gate_acc[nt][3] = 0.0f;
        }

        // 4 K-tiles of BK=64 (each has 4 m16n8k16 sub-steps)
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            if (kt + 1 < 4) {
                load_w_tile(nxt, c, kt + 1);
            } else if (c + 1 < 4) {
                load_w_tile(nxt, c + 1, 0);
            }

#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int h_ch0 = kt * 8 + kk * 2;
                const int w_ch0 = kk * 2;

                const int ac = h_ch0 + a_ld_c_off;
                uint32_t ap = smem_u32_p3(&s_h[a_ld_row][(ac ^ (a_ld_row & 7)) * 8]);
                uint32_t a0, a1, a2, a3;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                    : "r"(ap)
                );

#pragma unroll
                for (int np = 0; np < NP; ++np) {
                    const int br = wn_col_base + np * 16 + b_ld_r_off;
                    const int bc = w_ch0 + b_ld_c_off;
                    uint32_t bp = smem_u32_p3(&s_w[cur][br][(bc ^ (br & 7)) * 8]);
                    uint32_t b0_e, b1_e, b0_o, b1_o;
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(b0_e), "=r"(b1_e), "=r"(b0_o), "=r"(b1_o)
                        : "r"(bp)
                    );
                    mma_m16n8k16_bf16(
                        gate_acc[np * 2][0], gate_acc[np * 2][1],
                        gate_acc[np * 2][2], gate_acc[np * 2][3],
                        a0, a1, a2, a3, b0_e, b1_e
                    );
                    mma_m16n8k16_bf16(
                        gate_acc[np * 2 + 1][0], gate_acc[np * 2 + 1][1],
                        gate_acc[np * 2 + 1][2], gate_acc[np * 2 + 1][3],
                        a0, a1, a2, a3, b0_o, b1_o
                    );
                }
            }

            if (kt + 1 < 4) {
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
            }
        }

        // Fuse sigmoid(gate) * x_normed directly in registers (overlaps with next branch's s_w prefetch!)
        const int gm0 = m0 + wr0;
        const int gm1 = m0 + wr1;
        const bool v0 = (gm0 < M);
        const bool v1 = (gm1 < M);
        const int64_t x_base0 = static_cast<int64_t>(gm0) * D + c * HS + j0 + wn_col_base;
        const int64_t x_base1 = static_cast<int64_t>(gm1) * D + c * HS + j0 + wn_col_base;

#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int col = nt * 8 + tid_g * 2;
            if (v0) {
                __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(x_normed + x_base0 + col);
                float2 xf = __bfloat1622float2(x2);
                out_acc[nt][0] = fmaf(fast_sigmoid(gate_acc[nt][0]), xf.x, out_acc[nt][0]);
                out_acc[nt][1] = fmaf(fast_sigmoid(gate_acc[nt][1]), xf.y, out_acc[nt][1]);
            }
            if (v1) {
                __nv_bfloat162 x2 = *reinterpret_cast<const __nv_bfloat162*>(x_normed + x_base1 + col);
                float2 xf = __bfloat1622float2(x2);
                out_acc[nt][2] = fmaf(fast_sigmoid(gate_acc[nt][2]), xf.x, out_acc[nt][2]);
                out_acc[nt][3] = fmaf(fast_sigmoid(gate_acc[nt][3]), xf.y, out_acc[nt][3]);
            }
        }

        if (c + 1 < 4) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        }
    }

    // Zero-extra-SMEM 128B full-cacheline coalesced epilogue reusing s_w (stride 72 BF16 = 0% BC!)
    __syncthreads();
    constexpr int OUT_STRIDE = 72;
    __nv_bfloat16* s_out = &s_w[0][0][0];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int col = wn_col_base + nt * 8 + tid_g * 2;
        *reinterpret_cast<__nv_bfloat162*>(s_out + wr0 * OUT_STRIDE + col) =
            __floats2bfloat162_rn(out_acc[nt][0] * 0.25f, out_acc[nt][1] * 0.25f);
        *reinterpret_cast<__nv_bfloat162*>(s_out + wr1 * OUT_STRIDE + col) =
            __floats2bfloat162_rn(out_acc[nt][2] * 0.25f, out_acc[nt][3] * 0.25f);
    }
    __syncthreads();

    constexpr int OUT_ITERS = (BM * 8) / 256;
#pragma unroll
    for (int it = 0; it < OUT_ITERS; ++it) {
        const int lin = it * 256 + tid;
        const int r = lin >> 3;         // 0..BM-1
        const int c8 = (lin & 7) * 8;   // 0, 8, ..., 56 (8 threads x 16B = 128B/row!)
        const int gm = m0 + r;
        if (gm < M) {
            uint4 ov = *reinterpret_cast<const uint4*>(s_out + r * OUT_STRIDE + c8);
            if constexpr (STREAM_OUT) {
                asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                             :: "l"(out + static_cast<int64_t>(gm) * HS + j0 + c8),
                                "r"(ov.x), "r"(ov.y), "r"(ov.z), "r"(ov.w));
            } else {
                *reinterpret_cast<uint4*>(out + static_cast<int64_t>(gm) * HS + j0 + c8) = ov;
            }
        }
    }
}

// ============================================================================
// V24-4A: hc_mix_up_fuse_mma_v3a_kernel — Zero-Extra-Barrier Fused Scale+SiLU + Direct __ldg x_normed
//   - Eliminates separate scale_silu_bf16_inplace_kernel launch (overlapped behind w_up(0,0) load!)
//   - Preserves zero-wait overlap between x_normed * sigmoid(gate) and next branch w_up(c+1,0) cp.async.ca!
// ============================================================================
template <int BM, int WARP_M, int WARP_N, int MIN_BLKS, bool STREAM_OUT>
__global__ void __launch_bounds__(WARP_M * WARP_N * 32, MIN_BLKS) hc_mix_up_fuse_mma_v3a_kernel(
    const __nv_bfloat16* __restrict__ h_in,     // [M, 256]
    const __nv_bfloat16* __restrict__ w_up,     // [8192, 256]
    const __nv_bfloat16* __restrict__ x_normed, // [M, 8192]
    __nv_bfloat16* __restrict__ out,            // [M, 2048]
    int M
) {
    constexpr int NTHREADS = WARP_M * WARP_N * 32;
    constexpr int HS = 2048;
    constexpr int D = 8192;
    constexpr int R = 256;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int WN_COLS = BN / WARP_N;
    constexpr int NT = WN_COLS / 8;
    constexpr int NP = NT / 2;

    __shared__ __align__(128) __nv_bfloat16 s_h[BM][R];
    __shared__ __align__(128) __nv_bfloat16 s_w[2][BN][BK];

    const int j0 = blockIdx.x * BN;
    const int m0 = blockIdx.y * BM;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tid_g = lane & 3;
    const int wm = warp_id / WARP_N;
    const int wn = warp_id % WARP_N;
    const int wn_col_base = wn * WN_COLS;

    constexpr int W_ITERS = (BN * (BK / 8)) / NTHREADS;
    auto load_w_tile = [&](int stage, int c, int k_tile) {
        const int k_base = k_tile * BK;
#pragma unroll
        for (int it = 0; it < W_ITERS; ++it) {
            const int lin = it * NTHREADS + tid;
            const int r = lin >> 3;
            const int ch = lin & 7;
            const int phys_ch = ch ^ (r & 7);
            const int w_row = c * HS + j0 + r;
            cp_async_ca_16(&s_w[stage][r][phys_ch * 8],
                           w_up + static_cast<int64_t>(w_row) * R + k_base + ch * 8,
                           true);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    // Issue w_up(0, 0) FIRST so its L2/DRAM latency hides h_in load + fused scale*0.25 + silu!
    load_w_tile(0, 0, 0);

    constexpr int H_ITERS = (BM * 32) / NTHREADS;
#pragma unroll
    for (int it = 0; it < H_ITERS; ++it) {
        const int lin = it * NTHREADS + tid;
        const int r = lin >> 5;
        const int ch = lin & 31;
        const int phys_ch = ch ^ (r & 7);
        const int gm = m0 + r;
        int4 v = make_int4(0, 0, 0, 0);
        if (gm < M) {
            v = __ldg(reinterpret_cast<const int4*>(
                h_in + static_cast<int64_t>(gm) * R + ch * 8));
            __nv_bfloat162* v2 = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(v2[i]);
                float x0 = f.x * 0.25f;
                float x1 = f.y * 0.25f;
                v2[i] = __floats2bfloat162_rn(
                    x0 * fast_sigmoid(x0), x1 * fast_sigmoid(x1));
            }
        }
        *reinterpret_cast<int4*>(&s_h[r][phys_ch * 8]) = v;
    }

    float out_acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        out_acc[nt][0] = 0.0f; out_acc[nt][1] = 0.0f;
        out_acc[nt][2] = 0.0f; out_acc[nt][3] = 0.0f;
    }

    const int wr0 = wm * 16 + gid;
    const int wr1 = wr0 + 8;
    const int gm0 = m0 + wr0;
    const int gm1 = m0 + wr1;
    const bool v0 = (gm0 < M);
    const bool v1 = (gm1 < M);
    const int a_ld_row = wm * 16 + (lane & 15);
    const int a_ld_c_off = lane >> 4;
    const int a_swz = a_ld_row & 7;
    const int b_ld_r_off = ((lane >> 4) * 8) + (lane & 7);
    const int b_ld_c_off = (lane >> 3) & 1;

    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    for (int c = 0; c < 4; ++c) {
        float gate_acc[NT][4];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            gate_acc[nt][0] = 0.0f; gate_acc[nt][1] = 0.0f;
            gate_acc[nt][2] = 0.0f; gate_acc[nt][3] = 0.0f;
        }

#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            if (kt + 1 < 4) {
                load_w_tile(nxt, c, kt + 1);
            } else if (c + 1 < 4) {
                load_w_tile(nxt, c + 1, 0);
            }
            // Prefetch x_normed(c) 128B cachelines into L1 during kt=1 (zero regs, zero barriers!)
            if (kt == 1 && tid_g == 0 && (wn == 0 || (WARP_N == 4 && wn == 2))) {
                const int64_t xb0 = static_cast<int64_t>(gm0) * D + c * HS + j0 + wn_col_base;
                const int64_t xb1 = static_cast<int64_t>(gm1) * D + c * HS + j0 + wn_col_base;
                if (v0) prefetch_l1(x_normed + xb0);
                if (v1) prefetch_l1(x_normed + xb1);
            }

#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int h_ch = kt * 8 + ((kk * 2 + a_ld_c_off) ^ a_swz);
                uint32_t ap = smem_u32_p3(&s_h[a_ld_row][h_ch * 8]);
                uint32_t a0, a1, a2, a3;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                    : "r"(ap)
                );

#pragma unroll
                for (int np = 0; np < NP; ++np) {
                    const int br = wn_col_base + np * 16 + b_ld_r_off;
                    const int bc = kk * 2 + b_ld_c_off;
                    uint32_t bp = smem_u32_p3(&s_w[cur][br][(bc ^ (br & 7)) * 8]);
                    uint32_t b0_e, b1_e, b0_o, b1_o;
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(b0_e), "=r"(b1_e), "=r"(b0_o), "=r"(b1_o)
                        : "r"(bp)
                    );
                    mma_m16n8k16_bf16(
                        gate_acc[np * 2][0], gate_acc[np * 2][1],
                        gate_acc[np * 2][2], gate_acc[np * 2][3],
                        a0, a1, a2, a3, b0_e, b1_e
                    );
                    mma_m16n8k16_bf16(
                        gate_acc[np * 2 + 1][0], gate_acc[np * 2 + 1][1],
                        gate_acc[np * 2 + 1][2], gate_acc[np * 2 + 1][3],
                        a0, a1, a2, a3, b0_o, b1_o
                    );
                }
            }

            if (kt + 1 < 4) {
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
            }
        }

        // Prefetch ALL x_normed bfloat162s into registers FIRST so L2/DRAM latency hides behind sigmoid SFU!
        const int64_t x_base0 = static_cast<int64_t>(gm0) * D + c * HS + j0 + wn_col_base;
        const int64_t x_base1 = static_cast<int64_t>(gm1) * D + c * HS + j0 + wn_col_base;
        __nv_bfloat162 xv0[NT], xv1[NT];
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int col = nt * 8 + tid_g * 2;
            xv0[nt] = v0 ? __ldg(reinterpret_cast<const __nv_bfloat162*>(x_normed + x_base0 + col))
                         : __floats2bfloat162_rn(0.0f, 0.0f);
            xv1[nt] = v1 ? __ldg(reinterpret_cast<const __nv_bfloat162*>(x_normed + x_base1 + col))
                         : __floats2bfloat162_rn(0.0f, 0.0f);
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            float2 xf0 = __bfloat1622float2(xv0[nt]);
            float2 xf1 = __bfloat1622float2(xv1[nt]);
            out_acc[nt][0] = fmaf(fast_sigmoid(gate_acc[nt][0]), xf0.x, out_acc[nt][0]);
            out_acc[nt][1] = fmaf(fast_sigmoid(gate_acc[nt][1]), xf0.y, out_acc[nt][1]);
            out_acc[nt][2] = fmaf(fast_sigmoid(gate_acc[nt][2]), xf1.x, out_acc[nt][2]);
            out_acc[nt][3] = fmaf(fast_sigmoid(gate_acc[nt][3]), xf1.y, out_acc[nt][3]);
        }

        if (c + 1 < 4) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        }
    }

    __syncthreads();
    constexpr int OUT_STRIDE = 72;
    __nv_bfloat16* s_out = &s_w[0][0][0];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int col = wn_col_base + nt * 8 + tid_g * 2;
        *reinterpret_cast<__nv_bfloat162*>(s_out + wr0 * OUT_STRIDE + col) =
            __floats2bfloat162_rn(out_acc[nt][0] * 0.25f, out_acc[nt][1] * 0.25f);
        *reinterpret_cast<__nv_bfloat162*>(s_out + wr1 * OUT_STRIDE + col) =
            __floats2bfloat162_rn(out_acc[nt][2] * 0.25f, out_acc[nt][3] * 0.25f);
    }
    __syncthreads();

    constexpr int OUT_ITERS = (BM * 8) / NTHREADS;
#pragma unroll
    for (int it = 0; it < OUT_ITERS; ++it) {
        const int lin = it * NTHREADS + tid;
        const int r = lin >> 3;
        const int c8 = (lin & 7) * 8;
        const int gm = m0 + r;
        if (gm < M) {
            uint4 ov = *reinterpret_cast<const uint4*>(s_out + r * OUT_STRIDE + c8);
            if constexpr (STREAM_OUT) {
                asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                             :: "l"(out + static_cast<int64_t>(gm) * HS + j0 + c8),
                                "r"(ov.x), "r"(ov.y), "r"(ov.z), "r"(ov.w));
            } else {
                *reinterpret_cast<uint4*>(out + static_cast<int64_t>(gm) * HS + j0 + c8) = ov;
            }
        }
    }
}

// ============================================================================
// V24-4B: hc_mix_up_fuse_mma_v3b_kernel — BM=64, BN=128, BK=32 (2x4 Warps, 32x32 Warp Tile!)
//   - Cuts ldmatrix.x4 SMEM LD wavefronts by 33% (0.50 vs 0.75 ldmatrix/MMA -> slashes MIO throttle!)
//   - Halves h_in global reads & fused scale_silu SFU work (16 J-tiles instead of 32!)
//   - Same 48 KB SMEM (s_h[64][256]=32KB + s_w[2][128][32]=16KB) -> 2 CTAs/SM (33.3% Occ), 0.00% BC!
//   - Zero-extra-SMEM XOR-swizzled [64, 128] epilogue (0.00% BC STS.32 + LDS.128, 256B coalesced stores!)
// ============================================================================
template <bool STREAM_OUT, bool STREAM_X>
__global__ void __launch_bounds__(256, 2) hc_mix_up_fuse_mma_v3b_kernel(
    const __nv_bfloat16* __restrict__ h_in,     // [M, 256]
    const __nv_bfloat16* __restrict__ w_up,     // [8192, 256]
    const __nv_bfloat16* __restrict__ x_normed, // [M, 8192]
    __nv_bfloat16* __restrict__ out,            // [M, 2048]
    int M
) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 32;
    constexpr int HS = 2048;
    constexpr int D = 8192;
    constexpr int R = 256;

    __shared__ __align__(128) __nv_bfloat16 s_h[BM][R];      // 32 KB
    __shared__ __align__(128) __nv_bfloat16 s_w[2][BN][BK];  // 16 KB (total = 48 KB -> 2 CTAs/SM!)

    const int j0 = blockIdx.x * BN;  // 0, 128, ..., 1920 (16 tiles)
    const int m0 = blockIdx.y * BM;  // 0, 64, ..., M-64
    const int tid = threadIdx.x;     // 0..255 (8 warps = 2 x 4)
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;       // 0..7
    const int tid_g = lane & 3;      // 0..3
    const int wm = warp_id >> 2;     // 0..1 (each handles 32 M-rows = 2x16)
    const int wn = warp_id & 3;      // 0..3 (each handles 32 N-cols = 4x8)
    const int wn_col_base = wn * 32;

    auto load_w_tile = [&](int stage, int c, int k_tile) {
        const int k_base = k_tile * BK;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int lin = it * 256 + tid;
            const int r = lin >> 2;          // 0..127
            const int ch = lin & 3;          // 0..3 (4x16B = 64B/row)
            const int phys_ch = ch ^ ((r >> 1) & 3);
            const int w_row = c * HS + j0 + r;
            cp_async_ca_16(&s_w[stage][r][phys_ch * 8],
                           w_up + static_cast<int64_t>(w_row) * R + k_base + ch * 8,
                           true);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    load_w_tile(0, 0, 0);

    // Load h_in[m0..m0+63, 0..255] + fused scale*0.25 + silu into s_h (8 int4s/thread, 0% BC)
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int lin = it * 256 + tid;
        const int r = lin >> 5;
        const int ch = lin & 31;
        const int phys_ch = ch ^ (r & 7);
        const int gm = m0 + r;
        int4 v = make_int4(0, 0, 0, 0);
        if (gm < M) {
            v = __ldg(reinterpret_cast<const int4*>(
                h_in + static_cast<int64_t>(gm) * R + ch * 8));
            __nv_bfloat162* v2 = reinterpret_cast<__nv_bfloat162*>(&v);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f = __bfloat1622float2(v2[i]);
                float x0 = f.x * 0.25f;
                float x1 = f.y * 0.25f;
                v2[i] = __floats2bfloat162_rn(
                    x0 * fast_sigmoid(x0), x1 * fast_sigmoid(x1));
            }
        }
        *reinterpret_cast<int4*>(&s_h[r][phys_ch * 8]) = v;
    }

    float out_acc[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            out_acc[mi][nt][0] = 0.0f; out_acc[mi][nt][1] = 0.0f;
            out_acc[mi][nt][2] = 0.0f; out_acc[mi][nt][3] = 0.0f;
        }

    const int a_ld_row0 = wm * 32 + (lane & 15);
    const int a_ld_row1 = a_ld_row0 + 16;
    const int a_ld_c_off = lane >> 4;
    const int a_swz = a_ld_row0 & 7;
    const int b_ld_r_off = ((lane >> 4) * 8) + (lane & 7);
    const int b_ld_c_off = (lane >> 3) & 1;

    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    for (int c = 0; c < 4; ++c) {
        float gate_acc[2][4][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                gate_acc[mi][nt][0] = 0.0f; gate_acc[mi][nt][1] = 0.0f;
                gate_acc[mi][nt][2] = 0.0f; gate_acc[mi][nt][3] = 0.0f;
            }

        // 8 K-tiles of BK=32 (2 m16n8k16 sub-steps each -> 16 MMAs per stage, 8 ldmatrix vs 12!)
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int cur = kt & 1;
            const int nxt = cur ^ 1;
            if (kt + 1 < 8) {
                load_w_tile(nxt, c, kt + 1);
            } else if (c + 1 < 4) {
                load_w_tile(nxt, c + 1, 0);
            }

#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int h_ch = (kt * 4 + kk * 2 + a_ld_c_off) ^ a_swz;
                uint32_t a0[4], a1[4];
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a0[0]), "=r"(a0[1]), "=r"(a0[2]), "=r"(a0[3])
                    : "r"(smem_u32_p3(&s_h[a_ld_row0][h_ch * 8]))
                );
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(a1[0]), "=r"(a1[1]), "=r"(a1[2]), "=r"(a1[3])
                    : "r"(smem_u32_p3(&s_h[a_ld_row1][h_ch * 8]))
                );

#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    const int br = wn_col_base + np * 16 + b_ld_r_off;
                    const int bc = (kk * 2 + b_ld_c_off) ^ ((br >> 1) & 3);
                    uint32_t b0_e, b1_e, b0_o, b1_o;
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(b0_e), "=r"(b1_e), "=r"(b0_o), "=r"(b1_o)
                        : "r"(smem_u32_p3(&s_w[cur][br][bc * 8]))
                    );
                    mma_m16n8k16_bf16(gate_acc[0][np * 2][0],     gate_acc[0][np * 2][1],
                                      gate_acc[0][np * 2][2],     gate_acc[0][np * 2][3],
                                      a0[0], a0[1], a0[2], a0[3], b0_e, b1_e);
                    mma_m16n8k16_bf16(gate_acc[0][np * 2 + 1][0], gate_acc[0][np * 2 + 1][1],
                                      gate_acc[0][np * 2 + 1][2], gate_acc[0][np * 2 + 1][3],
                                      a0[0], a0[1], a0[2], a0[3], b0_o, b1_o);
                    mma_m16n8k16_bf16(gate_acc[1][np * 2][0],     gate_acc[1][np * 2][1],
                                      gate_acc[1][np * 2][2],     gate_acc[1][np * 2][3],
                                      a1[0], a1[1], a1[2], a1[3], b0_e, b1_e);
                    mma_m16n8k16_bf16(gate_acc[1][np * 2 + 1][0], gate_acc[1][np * 2 + 1][1],
                                      gate_acc[1][np * 2 + 1][2], gate_acc[1][np * 2 + 1][3],
                                      a1[0], a1[1], a1[2], a1[3], b0_o, b1_o);
                }
            }

            if (kt + 1 < 8) {
                asm volatile("cp.async.wait_group 0;\n");
                __syncthreads();
            }
        }

        // Fuse sigmoid(gate) * x_normed (STREAM_X uses ld.global.cs to avoid L1/L2 pollution!)
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            const int gm0 = m0 + wm * 32 + mi * 16 + gid;
            const int gm1 = gm0 + 8;
            const bool v0 = (gm0 < M);
            const bool v1 = (gm1 < M);
            const int64_t xb0 = static_cast<int64_t>(gm0) * D + c * HS + j0 + wn_col_base;
            const int64_t xb1 = static_cast<int64_t>(gm1) * D + c * HS + j0 + wn_col_base;
            __nv_bfloat162 xv0[4], xv1[4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int col = nt * 8 + tid_g * 2;
                if constexpr (STREAM_X) {
                    xv0[nt] = v0 ? ld_cs_bf162(x_normed + xb0 + col) : __floats2bfloat162_rn(0.0f, 0.0f);
                    xv1[nt] = v1 ? ld_cs_bf162(x_normed + xb1 + col) : __floats2bfloat162_rn(0.0f, 0.0f);
                } else {
                    xv0[nt] = v0 ? __ldg(reinterpret_cast<const __nv_bfloat162*>(x_normed + xb0 + col))
                                 : __floats2bfloat162_rn(0.0f, 0.0f);
                    xv1[nt] = v1 ? __ldg(reinterpret_cast<const __nv_bfloat162*>(x_normed + xb1 + col))
                                 : __floats2bfloat162_rn(0.0f, 0.0f);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                float2 xf0 = __bfloat1622float2(xv0[nt]);
                float2 xf1 = __bfloat1622float2(xv1[nt]);
                out_acc[mi][nt][0] = fmaf(fast_sigmoid(gate_acc[mi][nt][0]), xf0.x, out_acc[mi][nt][0]);
                out_acc[mi][nt][1] = fmaf(fast_sigmoid(gate_acc[mi][nt][1]), xf0.y, out_acc[mi][nt][1]);
                out_acc[mi][nt][2] = fmaf(fast_sigmoid(gate_acc[mi][nt][2]), xf1.x, out_acc[mi][nt][2]);
                out_acc[mi][nt][3] = fmaf(fast_sigmoid(gate_acc[mi][nt][3]), xf1.y, out_acc[mi][nt][3]);
            }
        }

        if (c + 1 < 4) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
        }
    }

    // Zero-extra-SMEM 0% BC XOR-swizzled [64, 128] epilogue reusing s_w (16 KB exact!)
    __syncthreads();
    __nv_bfloat16* s_out = &s_w[0][0][0];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        const int wr0 = wm * 32 + mi * 16 + gid;
        const int wr1 = wr0 + 8;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int ch = (wn_col_base >> 3) + nt;
            const int off = (ch ^ gid) * 8 + tid_g * 2;
            *reinterpret_cast<__nv_bfloat162*>(s_out + wr0 * BN + off) =
                __floats2bfloat162_rn(out_acc[mi][nt][0] * 0.25f, out_acc[mi][nt][1] * 0.25f);
            *reinterpret_cast<__nv_bfloat162*>(s_out + wr1 * BN + off) =
                __floats2bfloat162_rn(out_acc[mi][nt][2] * 0.25f, out_acc[mi][nt][3] * 0.25f);
        }
    }
    __syncthreads();

    // 64 * 16 = 1024 uint4s -> 4 iters/thread, 256B full-cacheline coalesced stores!
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int lin = it * 256 + tid;
        const int r = lin >> 4;           // 0..63
        const int ch = lin & 15;          // 0..15 (16 x 16B = 256B/row!)
        const int phys_ch = ch ^ (r & 7);
        const int gm = m0 + r;
        if (gm < M) {
            uint4 ov = *reinterpret_cast<const uint4*>(s_out + r * BN + phys_ch * 8);
            if constexpr (STREAM_OUT) {
                asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                             :: "l"(out + static_cast<int64_t>(gm) * HS + j0 + ch * 8),
                                "r"(ov.x), "r"(ov.y), "r"(ov.z), "r"(ov.w));
            } else {
                *reinterpret_cast<uint4*>(out + static_cast<int64_t>(gm) * HS + j0 + ch * 8) = ov;
            }
        }
    }
}

static inline int hc_v24_mode() {
    static int m = []() {
        const char* s = std::getenv("SGLANG_QWEN4_SM89_HC_V24");
        return s ? std::atoi(s) : 2; // 1=v3a(64x64), 2=v3b(ldg), 3=v3b(ld.cs)
    }();
    return m;
}

template <bool STREAM_OUT>
static inline void launch_hc_mix_up_fuse_v3(
    const __nv_bfloat16* hp,
    const __nv_bfloat16* wp,
    const __nv_bfloat16* xp,
    __nv_bfloat16* op,
    int M,
    cudaStream_t stream
) {
    const int mode = hc_v24_mode();
    if (M <= 512) {
        dim3 grid(2048 / 64, (M + 31) / 32);
        hc_mix_up_fuse_mma_v3a_kernel<32, 2, 4, 2, STREAM_OUT><<<grid, 256, 0, stream>>>(
            hp, wp, xp, op, M);
    } else if (mode == 3) {
        dim3 grid(2048 / 128, (M + 63) / 64);
        hc_mix_up_fuse_mma_v3b_kernel<STREAM_OUT, true><<<grid, 256, 0, stream>>>(
            hp, wp, xp, op, M);
    } else if (mode == 2) {
        dim3 grid(2048 / 128, (M + 63) / 64);
        hc_mix_up_fuse_mma_v3b_kernel<STREAM_OUT, false><<<grid, 256, 0, stream>>>(
            hp, wp, xp, op, M);
    } else {
        dim3 grid(2048 / 64, (M + 63) / 64);
        hc_mix_up_fuse_mma_v3a_kernel<64, 4, 2, 2, STREAM_OUT><<<grid, 256, 0, stream>>>(
            hp, wp, xp, op, M);
    }
}

// ============================================================================
// 2. FUSED HC COMBINE + GROUPED GEMMA RMSNORM (4 x 2048)
// ============================================================================

// Small-M kernel (M <= 32): grid=(4, M), block=256 (8 warps).
// CTA (c, m) computes gate g_c, combines branch c, writes res_out, and optionally normalizes!
template <bool DO_NORM>
__global__ void hc_combine_and_norm_small_m_kernel(
    const __nv_bfloat16* __restrict__ block_out,       // [M, 2048]
    const __nv_bfloat16* __restrict__ residual,        // [M, 8192]
    const __nv_bfloat16* __restrict__ normed_residual, // [M, 8192]
    const __nv_bfloat16* __restrict__ w_inject,        // [4, 8192]
    const __nv_bfloat16* __restrict__ next_norm_w,     // [8192] or nullptr
    __nv_bfloat16* __restrict__ res_out,               // [M, 8192]
    __nv_bfloat16* __restrict__ next_normed_out,       // [M, 8192] or nullptr
    float eps
) {
    constexpr int HS = 2048;
    constexpr int D = 8192;
    const int c = blockIdx.x;    // 0..3
    const int m = blockIdx.y;    // 0..M-1
    const int tid = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // Phase 1: gate_c = 2 * sigmoid(0.25 * dot(normed_residual[m], w_inject[c]))
    const int4* nr4 = reinterpret_cast<const int4*>(normed_residual + static_cast<int64_t>(m) * D);
    const int4* wi4 = reinterpret_cast<const int4*>(w_inject + static_cast<int64_t>(c) * D);
    float dot = 0.0f;
#pragma unroll
    for (int k4 = tid; k4 < (D / 8); k4 += 256) {
        dot += dot8_bf16(nr4[k4], wi4[k4]);
    }
    dot = warp_reduce_sum(dot);
    __shared__ float s_red[8];
    if (lane == 0) s_red[warp_id] = dot;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        s_red[0] = 2.0f * exact_sigmoid(tot * 0.25f);
    }
    __syncthreads();
    const float gate = s_red[0];

    // Phase 2: 2048 / 256 = 8 BF16s = 1 int4 per thread!
    const int64_t branch_off = static_cast<int64_t>(m) * D + c * HS;
    const int4 r_in = reinterpret_cast<const int4*>(residual + branch_off)[tid];
    const int4 b_in = reinterpret_cast<const int4*>(block_out + static_cast<int64_t>(m) * HS)[tid];

    const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_in);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b_in);
    int4 r_out_v;
    __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&r_out_v);
    float vals[8];
    float sq = 0.0f;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 rf = __bfloat1622float2(r2[i]);
        float2 bf = __bfloat1622float2(b2[i]);
        // Round combined residual to BF16 BEFORE norm (matches hyperconnection.py:348)
        __nv_bfloat162 comb = __floats2bfloat162_rn(fmaf(gate, bf.x, rf.x), fmaf(gate, bf.y, rf.y));
        o2[i] = comb;
        if constexpr (DO_NORM) {
            float2 cf = __bfloat1622float2(comb);
            vals[2 * i] = cf.x;
            vals[2 * i + 1] = cf.y;
            sq = fmaf(cf.x, cf.x, sq);
            sq = fmaf(cf.y, cf.y, sq);
        }
    }
    reinterpret_cast<int4*>(res_out + branch_off)[tid] = r_out_v;

    if constexpr (DO_NORM) {
        sq = warp_reduce_sum(sq);
        __shared__ float s_sq[8];
        if (lane == 0) s_sq[warp_id] = sq;
        __syncthreads();
        if (tid == 0) {
            float tot_sq = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot_sq += s_sq[w];
            s_sq[0] = rsqrtf(tot_sq * (1.0f / static_cast<float>(HS)) + eps);
        }
        __syncthreads();
        const float inv_rms = s_sq[0];

        const int4 nw_in = reinterpret_cast<const int4*>(next_norm_w + c * HS)[tid];
        const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nw_in);
        int4 n_out_v;
        __nv_bfloat162* no2 = reinterpret_cast<__nv_bfloat162*>(&n_out_v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 wf = __bfloat1622float2(nw2[i]);
            float n0 = vals[2 * i] * inv_rms * (1.0f + wf.x);
            float n1 = vals[2 * i + 1] * inv_rms * (1.0f + wf.y);
            no2[i] = __floats2bfloat162_rn(n0, n1);
        }
        reinterpret_cast<int4*>(next_normed_out + branch_off)[tid] = n_out_v;
    }
}

// Large-M kernel (M > 32): grid=(M, 1), block=256 (8 warps = 4 groups of 2 warps, 1 per branch).
// Reads normed_residual[m] ONCE from DRAM, computes all 4 gates, combines & optionally normalizes all 4 branches!
template <bool DO_NORM>
__global__ void hc_combine_and_norm_large_m_kernel(
    const __nv_bfloat16* __restrict__ block_out,       // [M, 2048]
    const __nv_bfloat16* __restrict__ residual,        // [M, 8192]
    const __nv_bfloat16* __restrict__ normed_residual, // [M, 8192]
    const __nv_bfloat16* __restrict__ w_inject,        // [4, 8192]
    const __nv_bfloat16* __restrict__ next_norm_w,     // [8192] or nullptr
    __nv_bfloat16* __restrict__ res_out,               // [M, 8192]
    __nv_bfloat16* __restrict__ next_normed_out,       // [M, 8192] or nullptr
    float eps
) {
    constexpr int HS = 2048;
    constexpr int D = 8192;
    const int m = blockIdx.x;    // 0..M-1
    const int tid = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    // Phase 1: Single DRAM read of normed_residual[m], dot with all 4 w_inject rows (L2-cached)
    const int4* nr4 = reinterpret_cast<const int4*>(normed_residual + static_cast<int64_t>(m) * D);
    const int4* wi0 = reinterpret_cast<const int4*>(w_inject + 0 * D);
    const int4* wi1 = reinterpret_cast<const int4*>(w_inject + 1 * D);
    const int4* wi2 = reinterpret_cast<const int4*>(w_inject + 2 * D);
    const int4* wi3 = reinterpret_cast<const int4*>(w_inject + 3 * D);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
    for (int k4 = tid; k4 < (D / 8); k4 += 256) {
        int4 xv = nr4[k4];
        float xf[8];
        unpack8_bf16(xv, xf);
        d0 += dot8_f_bf16(xf, wi0[k4]);
        d1 += dot8_f_bf16(xf, wi1[k4]);
        d2 += dot8_f_bf16(xf, wi2[k4]);
        d3 += dot8_f_bf16(xf, wi3[k4]);
    }
    d0 = warp_reduce_sum(d0);
    d1 = warp_reduce_sum(d1);
    d2 = warp_reduce_sum(d2);
    d3 = warp_reduce_sum(d3);

    __shared__ float s_dots[4][8];
    if (lane == 0) {
        s_dots[0][warp_id] = d0;
        s_dots[1][warp_id] = d1;
        s_dots[2][warp_id] = d2;
        s_dots[3][warp_id] = d3;
    }
    __syncthreads();

    __shared__ float s_gates[4];
    if (tid < 4) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_dots[tid][w];
        s_gates[tid] = 2.0f * exact_sigmoid(tot * 0.25f);
    }
    __syncthreads();

    // Phase 2: 4 branch groups of 64 threads (2 warps per branch)
    // Each thread handles 2048 / 64 = 32 BF16s = 4 int4s
    const int c = tid >> 6;         // 0..3 (branch)
    const int sub_tid = tid & 63;   // 0..63
    const int sub_warp = sub_tid >> 5; // 0..1
    const float gate = s_gates[c];

    const int64_t branch_off = static_cast<int64_t>(m) * D + c * HS;
    const int4* res_b = reinterpret_cast<const int4*>(residual + branch_off);
    const int4* blk_b = reinterpret_cast<const int4*>(block_out + static_cast<int64_t>(m) * HS);
    int4* out_b = reinterpret_cast<int4*>(res_out + branch_off);

    // Keep combined BF16 in 4 int4 registers (16 regs) instead of 32 floats!
    int4 comb_vecs[4];
    float sq = 0.0f;

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx4 = it * 64 + sub_tid;
        const int4 r_in = res_b[idx4];
        const int4 b_in = blk_b[idx4];
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_in);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b_in);
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&comb_vecs[it]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 rf = __bfloat1622float2(r2[i]);
            float2 bf = __bfloat1622float2(b2[i]);
            __nv_bfloat162 cv = __floats2bfloat162_rn(fmaf(gate, bf.x, rf.x), fmaf(gate, bf.y, rf.y));
            o2[i] = cv;
            if constexpr (DO_NORM) {
                float2 cf = __bfloat1622float2(cv);
                sq = fmaf(cf.x, cf.x, sq);
                sq = fmaf(cf.y, cf.y, sq);
            }
        }
        out_b[idx4] = comb_vecs[it];
    }

    if constexpr (DO_NORM) {
        sq = warp_reduce_sum(sq);
        __shared__ float s_sq[4][2];
        if (lane == 0) s_sq[c][sub_warp] = sq;
        __syncthreads();
        const float inv_rms = rsqrtf((s_sq[c][0] + s_sq[c][1]) * (1.0f / static_cast<float>(HS)) + eps);

        const int4* nw_b = reinterpret_cast<const int4*>(next_norm_w + c * HS);
        int4* norm_out_b = reinterpret_cast<int4*>(next_normed_out + branch_off);

#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx4 = it * 64 + sub_tid;
            const int4 nw_in = nw_b[idx4];
            const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nw_in);
            const __nv_bfloat162* cv2 = reinterpret_cast<const __nv_bfloat162*>(&comb_vecs[it]);
            int4 n_out_v;
            __nv_bfloat162* no2 = reinterpret_cast<__nv_bfloat162*>(&n_out_v);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 cf = __bfloat1622float2(cv2[i]);
                float2 wf = __bfloat1622float2(nw2[i]);
                no2[i] = __floats2bfloat162_rn(
                    cf.x * inv_rms * (1.0f + wf.x),
                    cf.y * inv_rms * (1.0f + wf.y)
                );
            }
            norm_out_b[idx4] = n_out_v;
        }
    }
}

// ============================================================================
// 3. WARP-RESIDENT SM89 GDN RECURRENT UPDATE (K=128, V=128, HV=32, H=16)
// ============================================================================
// 1 warp (32 lanes) owns (b, hv, v_col); lane l holds 4 contiguous K elements [4*l .. 4*l+3].
// Block = 256 threads (8 warps = 8 consecutive v columns); Grid = (V/8=16, HV=32, B).
// Warp 0 loads & L2-norms q, k once per step into SMEM (shared by all 8 warps -> 8x fewer q/k loads!).
// Zero extra PyTorch cast kernels (accepts int32 or int64 indices directly) + streaming stores (.cs)
// for write-only intermediate_states_buffer to avoid L2 pollution!

__device__ __forceinline__ int64_t load_idx_any(const void* ptr, int i, bool is_i32) {
    return is_i32 ? static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[i])
                  : reinterpret_cast<const int64_t*>(ptr)[i];
}

__device__ __forceinline__ void st_global_cs_u64(void* addr, uint2 val) {
    asm volatile(
        "st.global.cs.v2.u32 [%0], {%1, %2};\n"
        :
        : "l"(addr), "r"(val.x), "r"(val.y)
    );
}

template <typename StateT, bool IS_VARLEN, bool DISABLE_UPDATE, bool CACHE_INTER,
          bool ROUND_STATE_BF16, bool ROUND_BETA_BF16, bool USE_L2NORM>
__global__ void __launch_bounds__(256) sm89_gdn_recurrent_kernel(
    const float* __restrict__ A_log,          // [HV] (fp32)
    const __nv_bfloat16* __restrict__ a_ptr,  // [total_T, HV] (strided)
    const float* __restrict__ dt_bias,        // [HV] (fp32)
    const __nv_bfloat16* __restrict__ q_ptr,  // [total_T, H, 128] (strided)
    const __nv_bfloat16* __restrict__ k_ptr,  // [total_T, H, 128] (strided)
    const __nv_bfloat16* __restrict__ v_ptr,  // [total_T, HV, 128] (strided)
    const __nv_bfloat16* __restrict__ b_ptr,  // [total_T, HV] (strided)
    __nv_bfloat16* __restrict__ o_ptr,        // [total_T, HV, 128] (contiguous)
    StateT* __restrict__ h0_source,           // [pool, HV, V, K]
    const void* __restrict__ h0_indices,      // [B] (int32 or int64)
    bool h0_idx_i32,
    int64_t stride_h0_source,                 // element stride of slot 0
    const void* __restrict__ cu_seqlens,      // [B+1] (int32 or int64) if IS_VARLEN
    bool cu_i32,
    StateT* __restrict__ inter_buf,           // [pool, cache_steps, HV, V, K] or nullptr
    const void* __restrict__ inter_indices,   // [B] (int32 or int64) or nullptr
    bool inter_idx_i32,
    int64_t cache_stride_steps,
    float scale,
    int T_fixed,
    int total_T,
    int64_t stride_a,
    int64_t stride_q,
    int64_t stride_k,
    int64_t stride_v,
    int64_t stride_b,
    int B,
    int H,
    int HV
) {
    constexpr int K = 128;
    constexpr int V = 128;

    const int warp_id = threadIdx.x >> 5;       // 0..7
    const int lane = threadIdx.x & 31;          // 0..31
    const int v_col = blockIdx.x * 8 + warp_id; // 0..127
    const int i_hv = blockIdx.y;                // 0..HV-1
    const int i_n = blockIdx.z;                 // 0..B-1
    const int i_h = i_hv / (HV / H);

    int64_t bos, eos;
    if constexpr (IS_VARLEN) {
        bos = load_idx_any(cu_seqlens, i_n, cu_i32);
        eos = load_idx_any(cu_seqlens, i_n + 1, cu_i32);
        if (i_n == B - 1 && lane == 0) {
            for (int64_t pad = eos; pad < total_T; ++pad) {
                o_ptr[(pad * HV + i_hv) * V + v_col] = __float2bfloat16(0.0f);
            }
        }
    } else {
        bos = static_cast<int64_t>(i_n) * T_fixed;
        eos = bos + T_fixed;
    }
    const int64_t T = eos - bos;

    // Load initial state h[v_col, 4*lane..4*lane+3]
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
    const int64_t idx = load_idx_any(h0_indices, i_n, h0_idx_i32);
    StateT* state_row = nullptr;
    if (idx >= 0) {
        state_row = h0_source + idx * stride_h0_source
                    + (static_cast<int64_t>(i_hv) * V + v_col) * K;
        if constexpr (std::is_same_v<StateT, __nv_bfloat16>) {
            uint2 raw = reinterpret_cast<const uint2*>(state_row)[lane];
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float2 f0 = __bfloat1622float2(p2[0]);
            float2 f1 = __bfloat1622float2(p2[1]);
            h0 = f0.x; h1 = f0.y; h2 = f1.x; h3 = f1.y;
        } else {
            float4 raw = reinterpret_cast<const float4*>(state_row)[lane];
            h0 = raw.x; h1 = raw.y; h2 = raw.z; h3 = raw.w;
        }
    }

    int64_t cache_idx = -1;
    if constexpr (CACHE_INTER) {
        cache_idx = load_idx_any(inter_indices, i_n, inter_idx_i32);
    }

    const float neg_exp_A = -expf(A_log[i_hv]);
    const float dt_b = dt_bias[i_hv];

    // Shared normalized q, k, decay, beta across all 8 warps in CTA (1 KB SMEM)
    __shared__ float4 s_q[32];
    __shared__ float4 s_k[32];
    __shared__ float s_decay_beta[2];

    for (int64_t step = 0; step < T; ++step) {
        const int64_t tok = bos + step;

        // Warp 0 loads & normalizes q, k and computes decay, beta ONCE for all 8 warps!
        if (warp_id == 0) {
            const uint2 q_raw = reinterpret_cast<const uint2*>(q_ptr + tok * stride_q + i_h * K)[lane];
            const uint2 k_raw = reinterpret_cast<const uint2*>(k_ptr + tok * stride_k + i_h * K)[lane];
            const __nv_bfloat162* q2 = reinterpret_cast<const __nv_bfloat162*>(&q_raw);
            const __nv_bfloat162* k2 = reinterpret_cast<const __nv_bfloat162*>(&k_raw);
            float2 qf0 = __bfloat1622float2(q2[0]);
            float2 qf1 = __bfloat1622float2(q2[1]);
            float2 kf0 = __bfloat1622float2(k2[0]);
            float2 kf1 = __bfloat1622float2(k2[1]);
            float q0 = qf0.x, q1 = qf0.y, q2v = qf1.x, q3 = qf1.y;
            float k0 = kf0.x, k1 = kf0.y, k2v = kf1.x, k3 = kf1.y;

            if constexpr (USE_L2NORM) {
                float q_sq = warp_reduce_sum(q0 * q0 + q1 * q1 + q2v * q2v + q3 * q3);
                float k_sq = warp_reduce_sum(k0 * k0 + k1 * k1 + k2v * k2v + k3 * k3);
                float q_inv = (1.0f / sqrtf(q_sq + 1e-6f)) * scale;
                float k_inv = 1.0f / sqrtf(k_sq + 1e-6f);
                q0 *= q_inv; q1 *= q_inv; q2v *= q_inv; q3 *= q_inv;
                k0 *= k_inv; k1 *= k_inv; k2v *= k_inv; k3 *= k_inv;
            } else {
                q0 *= scale; q1 *= scale; q2v *= scale; q3 *= scale;
            }
            s_q[lane] = make_float4(q0, q1, q2v, q3);
            s_k[lane] = make_float4(k0, k1, k2v, k3);

            if (lane == 0) {
                const float a_val = __bfloat162float(a_ptr[tok * stride_a + i_hv]);
                const float b_val = __bfloat162float(b_ptr[tok * stride_b + i_hv]);
                const float x = a_val + dt_b;
                const float sp = (x <= 20.0f) ? logf(1.0f + expf(x)) : x;
                s_decay_beta[0] = expf(neg_exp_A * sp);
                float beta = 1.0f / (1.0f + expf(-b_val));
                if constexpr (ROUND_BETA_BF16) {
                    beta = __bfloat162float(__float2bfloat16(beta));
                }
                s_decay_beta[1] = beta;
            }
        }
        __syncthreads();

        const float4 qv = s_q[lane];
        const float4 kv = s_k[lane];
        const float decay = s_decay_beta[0];
        const float beta = s_decay_beta[1];
        const float v_val = __bfloat162float(v_ptr[tok * stride_v + i_hv * V + v_col]);

        // Decay state
        h0 *= decay; h1 *= decay; h2 *= decay; h3 *= decay;

        // Delta rule
        const float hk = warp_reduce_sum(h0 * kv.x + h1 * kv.y + h2 * kv.z + h3 * kv.w);
        const float v_delta = (v_val - hk) * beta;
        h0 = fmaf(kv.x, v_delta, h0);
        h1 = fmaf(kv.y, v_delta, h1);
        h2 = fmaf(kv.z, v_delta, h2);
        h3 = fmaf(kv.w, v_delta, h3);

        // Output
        const float out_val = warp_reduce_sum(h0 * qv.x + h1 * qv.y + h2 * qv.z + h3 * qv.w);
        if (lane == 0) {
            o_ptr[(tok * HV + i_hv) * V + v_col] = __float2bfloat16(out_val);
        }

        // Optional intermediate state store (streaming .cs store avoids L2 pollution!)
        if constexpr (CACHE_INTER) {
            if (cache_idx >= 0) {
                StateT* c_row = inter_buf
                    + ((cache_idx * cache_stride_steps + step) * HV + i_hv) * V * K
                    + static_cast<int64_t>(v_col) * K;
                if constexpr (std::is_same_v<StateT, __nv_bfloat16>) {
                    uint2 packed;
                    __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&packed);
                    p2[0] = __floats2bfloat162_rn(h0, h1);
                    p2[1] = __floats2bfloat162_rn(h2, h3);
                    st_global_cs_u64(reinterpret_cast<uint2*>(c_row) + lane, packed);
                    if constexpr (ROUND_STATE_BF16) {
                        float2 f0 = __bfloat1622float2(p2[0]);
                        float2 f1 = __bfloat1622float2(p2[1]);
                        h0 = f0.x; h1 = f0.y; h2 = f1.x; h3 = f1.y;
                    }
                } else {
                    reinterpret_cast<float4*>(c_row)[lane] = make_float4(h0, h1, h2, h3);
                }
            } else if constexpr (ROUND_STATE_BF16) {
                h0 = __bfloat162float(__float2bfloat16(h0));
                h1 = __bfloat162float(__float2bfloat16(h1));
                h2 = __bfloat162float(__float2bfloat16(h2));
                h3 = __bfloat162float(__float2bfloat16(h3));
            }
        } else if constexpr (ROUND_STATE_BF16) {
            h0 = __bfloat162float(__float2bfloat16(h0));
            h1 = __bfloat162float(__float2bfloat16(h1));
            h2 = __bfloat162float(__float2bfloat16(h2));
            h3 = __bfloat162float(__float2bfloat16(h3));
        }
        // Sync before warp 0 overwrites s_q/s_k on next step
        if (step + 1 < T) __syncthreads();
    }

    if constexpr (!DISABLE_UPDATE) {
        if (idx >= 0) {
            if constexpr (std::is_same_v<StateT, __nv_bfloat16>) {
                uint2 packed;
                __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&packed);
                p2[0] = __floats2bfloat162_rn(h0, h1);
                p2[1] = __floats2bfloat162_rn(h2, h3);
                reinterpret_cast<uint2*>(state_row)[lane] = packed;
            } else {
                reinterpret_cast<float4*>(state_row)[lane] = make_float4(h0, h1, h2, h3);
            }
        }
    }
}

} // anonymous namespace

// ============================================================================
// C++ Entry Points
// ============================================================================

namespace sm89_hc_sliced_lt {
static void ensure_init();
static __nv_bfloat16* run_down_scratch(
    const __nv_bfloat16* x_p, const __nv_bfloat16* wd_p, int M, cudaStream_t stream);
} // namespace sm89_hc_sliced_lt

torch::Tensor sm89_hc_mix(
    torch::Tensor x_normed, // [M, 8192] bf16
    torch::Tensor w_down,   // [256, 8192] bf16
    torch::Tensor w_up      // [8192, 256] bf16
) {
    TORCH_CHECK(x_normed.is_cuda() && x_normed.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(x_normed.dim() == 2 && x_normed.size(1) == 8192);
    TORCH_CHECK(w_down.size(0) == 256 && w_down.size(1) == 8192);
    TORCH_CHECK(w_up.size(0) == 8192 && w_up.size(1) == 256);

    x_normed = x_normed.contiguous();
    w_down = w_down.contiguous();
    w_up = w_up.contiguous();

    const int M = static_cast<int>(x_normed.size(0));
    auto out = torch::empty({M, 2048}, x_normed.options());
    if (M == 0) return out;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (M <= 16) {
        auto h = torch::empty({M, 256}, x_normed.options());
        const auto* x_p = reinterpret_cast<const __nv_bfloat16*>(x_normed.data_ptr<at::BFloat16>());
        const auto* wd_p = reinterpret_cast<const __nv_bfloat16*>(w_down.data_ptr<at::BFloat16>());
        const auto* wu_p = reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr<at::BFloat16>());
        auto* h_p = reinterpret_cast<__nv_bfloat16*>(h.data_ptr<at::BFloat16>());
        auto* o_p = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());

        if (M <= 8) {
            hc_mix_down_small_m_kernel<8><<<256, 256, 0, stream>>>(x_p, wd_p, h_p, M);
            hc_mix_up_fuse_small_m_kernel<8><<<256, 256, 0, stream>>>(h_p, wu_p, x_p, o_p, M);
        } else {
            hc_mix_down_small_m_kernel<16><<<256, 256, 0, stream>>>(x_p, wd_p, h_p, M);
            hc_mix_up_fuse_small_m_kernel<16><<<256, 256, 0, stream>>>(h_p, wu_p, x_p, o_p, M);
        }
    } else {
        if (hc_v24_mode() != 0) {
            const auto* x_p = reinterpret_cast<const __nv_bfloat16*>(x_normed.data_ptr<at::BFloat16>());
            const auto* wd_p = reinterpret_cast<const __nv_bfloat16*>(w_down.data_ptr<at::BFloat16>());
            const auto* wu_p = reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr<at::BFloat16>());
            auto* o_p = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
            if (M <= 2048) {
                const __nv_bfloat16* h_p = sm89_hc_sliced_lt::run_down_scratch(x_p, wd_p, M, stream);
                launch_hc_mix_up_fuse_v3<false>(h_p, wu_p, x_p, o_p, M, stream);
            } else {
                auto h = at::mm(x_normed, w_down.t());
                const auto* h_p = reinterpret_cast<const __nv_bfloat16*>(h.data_ptr<at::BFloat16>());
                launch_hc_mix_up_fuse_v3<false>(h_p, wu_p, x_p, o_p, M, stream);
            }
        } else {
            // cuBLAS BF16 Tensor Core down GEMM: [M, 8192] @ [8192, 256] -> [M, 256]
            auto h = at::mm(x_normed, w_down.t());
            const int64_t numel = static_cast<int64_t>(M) * 256;
            const int64_t n4 = numel >> 3;
            const int blocks = static_cast<int>((n4 + 255) / 256);
            scale_silu_bf16_inplace_kernel<<<blocks, 256, 0, stream>>>(
                reinterpret_cast<__nv_bfloat16*>(h.data_ptr<at::BFloat16>()), numel
            );
            if (M <= 512) {
                dim3 grid(2048 / 64, (M + 31) / 32);
                hc_mix_up_fuse_mma_v2_kernel<32, 2, 4><<<grid, 256, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(h.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(x_normed.data_ptr<at::BFloat16>()),
                    reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
                    M
                );
            } else {
                dim3 grid(2048 / 64, (M + 63) / 64);
                hc_mix_up_fuse_mma_v2_kernel<64, 4, 2><<<grid, 256, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(h.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(x_normed.data_ptr<at::BFloat16>()),
                    reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
                    M
                );
            }
        }
    }
    return out;
}

// Standalone Up+Fuse entrypoint so caller can supply P8LT-computed h (saves ~29us/call at M=8192!)
torch::Tensor sm89_hc_mix_up_fuse(
    torch::Tensor h,        // [M, 256] bf16 (raw down projection output; scaled*0.25 + silu in-place)
    torch::Tensor w_up,     // [8192, 256] bf16
    torch::Tensor x_normed  // [M, 8192] bf16
) {
    TORCH_CHECK(h.is_cuda() && h.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(h.dim() == 2 && h.size(1) == 256);
    h = h.contiguous();
    w_up = w_up.contiguous();
    x_normed = x_normed.contiguous();
    const int M = static_cast<int>(h.size(0));
    auto out = torch::empty({M, 2048}, h.options());
    if (M == 0) return out;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    if (hc_v24_mode() != 0) {
        launch_hc_mix_up_fuse_v3<false>(
            reinterpret_cast<const __nv_bfloat16*>(h.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(x_normed.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            M, stream
        );
        return out;
    }
    const int64_t numel = static_cast<int64_t>(M) * 256;
    const int64_t n4 = numel >> 3;
    const int blocks = static_cast<int>((n4 + 255) / 256);
    scale_silu_bf16_inplace_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(h.data_ptr<at::BFloat16>()), numel
    );
    if (M <= 512) {
        dim3 grid(2048 / 64, (M + 31) / 32);
        hc_mix_up_fuse_mma_v2_kernel<32, 2, 4><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(h.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(x_normed.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            M
        );
    } else {
        dim3 grid(2048 / 64, (M + 63) / 64);
        hc_mix_up_fuse_mma_v2_kernel<64, 4, 2><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(h.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(x_normed.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            M
        );
    }
    return out;
}

void sm89_hc_mix_up_fuse_into(
    torch::Tensor h,        // [M, 256] bf16 (in-place scale*0.25 + silu!)
    torch::Tensor w_up,     // [8192, 256] bf16
    torch::Tensor x_normed, // [M, 8192] bf16
    torch::Tensor out,      // [M, 2048] bf16 preallocated slice!
    bool stream_out
) {
    const int M = static_cast<int>(h.size(0));
    if (M == 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto hp = reinterpret_cast<const __nv_bfloat16*>(h.data_ptr<at::BFloat16>());
    auto wp = reinterpret_cast<const __nv_bfloat16*>(w_up.data_ptr<at::BFloat16>());
    auto xp = reinterpret_cast<const __nv_bfloat16*>(x_normed.data_ptr<at::BFloat16>());
    auto op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    if (hc_v24_mode() != 0) {
        if (stream_out) launch_hc_mix_up_fuse_v3<true>(hp, wp, xp, op, M, stream);
        else            launch_hc_mix_up_fuse_v3<false>(hp, wp, xp, op, M, stream);
        return;
    }
    const int64_t numel = static_cast<int64_t>(M) * 256;
    const int64_t n4 = numel >> 3;
    const int blocks = static_cast<int>((n4 + 255) / 256);
    scale_silu_bf16_inplace_kernel<<<blocks, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16*>(h.data_ptr<at::BFloat16>()), numel
    );
    if (M <= 512) {
        dim3 grid(2048 / 64, (M + 31) / 32);
        if (stream_out) hc_mix_up_fuse_mma_v2_kernel<32, 2, 4, true><<<grid, 256, 0, stream>>>(hp, wp, xp, op, M);
        else            hc_mix_up_fuse_mma_v2_kernel<32, 2, 4, false><<<grid, 256, 0, stream>>>(hp, wp, xp, op, M);
    } else {
        dim3 grid(2048 / 64, (M + 63) / 64);
        if (stream_out) hc_mix_up_fuse_mma_v2_kernel<64, 4, 2, true><<<grid, 256, 0, stream>>>(hp, wp, xp, op, M);
        else            hc_mix_up_fuse_mma_v2_kernel<64, 4, 2, false><<<grid, 256, 0, stream>>>(hp, wp, xp, op, M);
    }
}

__device__ __forceinline__ int4 ld_cs_i4_p3(const void* p) {
    int4 v;
    asm volatile("ld.global.cs.v4.s32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ void st_cs_i4_p3(void* p, int4 v) {
    asm volatile("st.global.cs.v4.s32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

template <bool DO_NORM, bool HAS_CUR_GATES, bool HAS_NEXT_WI, bool STREAM_RES>
__global__ void hc_combine_norm_v2_k(
    const __nv_bfloat16* __restrict__ block_out,       // [M, 2048]
    const __nv_bfloat16* __restrict__ residual,        // [M, 8192]
    const __nv_bfloat16* __restrict__ normed_residual, // [M, 8192] or nullptr
    const __nv_bfloat16* __restrict__ cur_wi,          // [4, 8192] or nullptr
    const float* __restrict__ cur_gates,               // [M, 4] or nullptr
    const __nv_bfloat16* __restrict__ next_wi,         // [4, 8192] or nullptr
    const __nv_bfloat16* __restrict__ next_norm_w,     // [8192] or nullptr
    __nv_bfloat16* __restrict__ res_out,               // [M, 8192]
    __nv_bfloat16* __restrict__ next_normed_out,       // [M, 8192] or nullptr
    float* __restrict__ next_gates,                    // [M, 4] or nullptr
    float eps
) {
    constexpr int HS = 2048;
    constexpr int D = 8192;
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_gates[4];
    if constexpr (!HAS_CUR_GATES) {
        const int4* nr4 = reinterpret_cast<const int4*>(normed_residual + static_cast<int64_t>(m) * D);
        const int4* wi0 = reinterpret_cast<const int4*>(cur_wi + 0 * D);
        const int4* wi1 = reinterpret_cast<const int4*>(cur_wi + 1 * D);
        const int4* wi2 = reinterpret_cast<const int4*>(cur_wi + 2 * D);
        const int4* wi3 = reinterpret_cast<const int4*>(cur_wi + 3 * D);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
        for (int k4 = tid; k4 < (D / 8); k4 += 256) {
            int4 xv = STREAM_RES ? ld_cs_i4_p3(nr4 + k4) : nr4[k4];
            float xf[8];
            unpack8_bf16(xv, xf);
            d0 += dot8_f_bf16(xf, wi0[k4]);
            d1 += dot8_f_bf16(xf, wi1[k4]);
            d2 += dot8_f_bf16(xf, wi2[k4]);
            d3 += dot8_f_bf16(xf, wi3[k4]);
        }
        d0 = warp_reduce_sum(d0); d1 = warp_reduce_sum(d1);
        d2 = warp_reduce_sum(d2); d3 = warp_reduce_sum(d3);
        __shared__ float s_dots[4][8];
        if (lane == 0) {
            s_dots[0][warp_id] = d0; s_dots[1][warp_id] = d1;
            s_dots[2][warp_id] = d2; s_dots[3][warp_id] = d3;
        }
        __syncthreads();
        if (tid < 4) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_dots[tid][w];
            s_gates[tid] = 2.0f * exact_sigmoid(tot * 0.25f);
        }
        __syncthreads();
    }

    const int c = tid >> 6;
    const int sub_tid = tid & 63;
    const int sub_warp = sub_tid >> 5;
    const float gate = HAS_CUR_GATES ? cur_gates[static_cast<int64_t>(m) * 4 + c] : s_gates[c];

    const int64_t branch_off = static_cast<int64_t>(m) * D + c * HS;
    const int4* res_b = reinterpret_cast<const int4*>(residual + branch_off);
    const int4* blk_b = reinterpret_cast<const int4*>(block_out + static_cast<int64_t>(m) * HS);
    int4* out_b = reinterpret_cast<int4*>(res_out + branch_off);

    int4 comb_vecs[4];
    float sq = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx4 = it * 64 + sub_tid;
        const int4 r_in = STREAM_RES ? ld_cs_i4_p3(res_b + idx4) : res_b[idx4];
        const int4 b_in = blk_b[idx4];
        const __nv_bfloat162* r2 = reinterpret_cast<const __nv_bfloat162*>(&r_in);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&b_in);
        __nv_bfloat162* o2 = reinterpret_cast<__nv_bfloat162*>(&comb_vecs[it]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 rf = __bfloat1622float2(r2[i]);
            float2 bf = __bfloat1622float2(b2[i]);
            __nv_bfloat162 cv = __floats2bfloat162_rn(fmaf(gate, bf.x, rf.x), fmaf(gate, bf.y, rf.y));
            o2[i] = cv;
            if constexpr (DO_NORM) {
                float2 cf = __bfloat1622float2(cv);
                sq = fmaf(cf.x, cf.x, sq);
                sq = fmaf(cf.y, cf.y, sq);
            }
        }
        if constexpr (STREAM_RES) st_cs_i4_p3(out_b + idx4, comb_vecs[it]);
        else                      out_b[idx4] = comb_vecs[it];
    }

    if constexpr (DO_NORM) {
        sq = warp_reduce_sum(sq);
        __shared__ float s_sq[4][2];
        if (lane == 0) s_sq[c][sub_warp] = sq;
        __syncthreads();
        const float inv_rms = rsqrtf((s_sq[c][0] + s_sq[c][1]) * (1.0f / static_cast<float>(HS)) + eps);

        const int4* nw_b = reinterpret_cast<const int4*>(next_norm_w + c * HS);
        int4* norm_out_b = reinterpret_cast<int4*>(next_normed_out + branch_off);
        const int4* nwi0 = HAS_NEXT_WI ? reinterpret_cast<const int4*>(next_wi + 0 * D + c * HS) : nullptr;
        const int4* nwi1 = HAS_NEXT_WI ? reinterpret_cast<const int4*>(next_wi + 1 * D + c * HS) : nullptr;
        const int4* nwi2 = HAS_NEXT_WI ? reinterpret_cast<const int4*>(next_wi + 2 * D + c * HS) : nullptr;
        const int4* nwi3 = HAS_NEXT_WI ? reinterpret_cast<const int4*>(next_wi + 3 * D + c * HS) : nullptr;
        float nd0 = 0.0f, nd1 = 0.0f, nd2 = 0.0f, nd3 = 0.0f;

#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx4 = it * 64 + sub_tid;
            const int4 nw_in = nw_b[idx4];
            const __nv_bfloat162* nw2 = reinterpret_cast<const __nv_bfloat162*>(&nw_in);
            const __nv_bfloat162* cv2 = reinterpret_cast<const __nv_bfloat162*>(&comb_vecs[it]);
            int4 n_out_v;
            __nv_bfloat162* no2 = reinterpret_cast<__nv_bfloat162*>(&n_out_v);
            float nf[8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 cf = __bfloat1622float2(cv2[i]);
                float2 wf = __bfloat1622float2(nw2[i]);
                __nv_bfloat162 nv = __floats2bfloat162_rn(
                    cf.x * inv_rms * (1.0f + wf.x),
                    cf.y * inv_rms * (1.0f + wf.y)
                );
                no2[i] = nv;
                if constexpr (HAS_NEXT_WI) {
                    float2 nvf = __bfloat1622float2(nv);
                    nf[2 * i] = nvf.x;
                    nf[2 * i + 1] = nvf.y;
                }
            }
            norm_out_b[idx4] = n_out_v;
            if constexpr (HAS_NEXT_WI) {
                nd0 += dot8_f_bf16(nf, nwi0[idx4]);
                nd1 += dot8_f_bf16(nf, nwi1[idx4]);
                nd2 += dot8_f_bf16(nf, nwi2[idx4]);
                nd3 += dot8_f_bf16(nf, nwi3[idx4]);
            }
        }
        if constexpr (HAS_NEXT_WI) {
            nd0 = warp_reduce_sum(nd0); nd1 = warp_reduce_sum(nd1);
            nd2 = warp_reduce_sum(nd2); nd3 = warp_reduce_sum(nd3);
            __shared__ float s_nd[4][8];
            if (lane == 0) {
                s_nd[0][warp_id] = nd0; s_nd[1][warp_id] = nd1;
                s_nd[2][warp_id] = nd2; s_nd[3][warp_id] = nd3;
            }
            __syncthreads();
            if (tid < 4) {
                float tot = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) tot += s_nd[tid][w];
                next_gates[static_cast<int64_t>(m) * 4 + tid] = 2.0f * exact_sigmoid(tot * 0.25f);
            }
        }
    }
}

std::tuple<torch::Tensor, c10::optional<torch::Tensor>, c10::optional<torch::Tensor>>
sm89_hc_combine_and_norm_v2(
    torch::Tensor block_output,
    torch::Tensor residual,
    c10::optional<torch::Tensor> normed_residual,
    c10::optional<torch::Tensor> cur_wi,
    c10::optional<torch::Tensor> cur_gates,
    c10::optional<torch::Tensor> next_wi,
    c10::optional<torch::Tensor> next_norm_weight,
    double eps,
    c10::optional<torch::Tensor> res_out_opt,
    c10::optional<torch::Tensor> norm_out_opt,
    c10::optional<torch::Tensor> next_gates_opt,
    bool stream_res
) {
    const int M = static_cast<int>(block_output.size(0));
    bool do_norm = next_norm_weight.has_value();
    bool has_cg = cur_gates.has_value();
    bool has_nwi = do_norm && next_wi.has_value();

    torch::Tensor res_out = res_out_opt.has_value() ? res_out_opt.value() : torch::empty_like(residual);
    c10::optional<torch::Tensor> norm_out = c10::nullopt;
    if (do_norm) {
        norm_out = norm_out_opt.has_value() ? norm_out_opt.value() : torch::empty_like(residual);
    }
    c10::optional<torch::Tensor> next_gates = c10::nullopt;
    if (has_nwi) {
        next_gates = next_gates_opt.has_value()
            ? next_gates_opt.value()
            : torch::empty({M, 4}, block_output.options().dtype(torch::kFloat32));
    }
    if (M == 0) return {res_out, norm_out, next_gates};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto bo_p  = reinterpret_cast<const __nv_bfloat16*>(block_output.data_ptr<at::BFloat16>());
    auto r_p   = reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr<at::BFloat16>());
    auto nr_p  = normed_residual.has_value() ? reinterpret_cast<const __nv_bfloat16*>(normed_residual->data_ptr<at::BFloat16>()) : nullptr;
    auto cwi_p = cur_wi.has_value() ? reinterpret_cast<const __nv_bfloat16*>(cur_wi->data_ptr<at::BFloat16>()) : nullptr;
    auto cg_p  = has_cg ? cur_gates->data_ptr<float>() : nullptr;
    auto nwi_p = has_nwi ? reinterpret_cast<const __nv_bfloat16*>(next_wi->data_ptr<at::BFloat16>()) : nullptr;
    auto nw_p  = do_norm ? reinterpret_cast<const __nv_bfloat16*>(next_norm_weight->data_ptr<at::BFloat16>()) : nullptr;
    auto ro_p  = reinterpret_cast<__nv_bfloat16*>(res_out.data_ptr<at::BFloat16>());
    auto no_p  = do_norm ? reinterpret_cast<__nv_bfloat16*>(norm_out->data_ptr<at::BFloat16>()) : nullptr;
    auto ng_p  = has_nwi ? next_gates->data_ptr<float>() : nullptr;
    float eps_f = static_cast<float>(eps);

    auto launch = [&](auto dn, auto hcg, auto hnw, auto sr) {
        hc_combine_norm_v2_k<decltype(dn)::value, decltype(hcg)::value, decltype(hnw)::value, decltype(sr)::value>
            <<<M, 256, 0, stream>>>(bo_p, r_p, nr_p, cwi_p, cg_p, nwi_p, nw_p, ro_p, no_p, ng_p, eps_f);
    };
    if (do_norm) {
        if (has_cg) {
            if (has_nwi) {
                if (stream_res) launch(std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{});
                else            launch(std::true_type{}, std::true_type{}, std::true_type{}, std::false_type{});
            } else {
                if (stream_res) launch(std::true_type{}, std::true_type{}, std::false_type{}, std::true_type{});
                else            launch(std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{});
            }
        } else {
            if (has_nwi) {
                if (stream_res) launch(std::true_type{}, std::false_type{}, std::true_type{}, std::true_type{});
                else            launch(std::true_type{}, std::false_type{}, std::true_type{}, std::false_type{});
            } else {
                if (stream_res) launch(std::true_type{}, std::false_type{}, std::false_type{}, std::true_type{});
                else            launch(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{});
            }
        }
    } else {
        if (has_cg) launch(std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{});
        else        launch(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
    }
    return {res_out, norm_out, next_gates};
}


// ============================================================================
// C++ Single-Call L2-Resident S=2048 Fused Combine + Norm + NextGates + NextMix
// Eliminates ~3,600 Python/ATen ops per 35K prefill (-15ms CPU gap!)
// ============================================================================
namespace sm89_hc_sliced_lt {
static cublasLtHandle_t g_lt = nullptr;
static void* g_ws = nullptr;
static constexpr size_t g_ws_bytes = 32 * 1024 * 1024;
static cublasLtMatmulDesc_t g_desc = nullptr;
static __nv_bfloat16* g_s_norm = nullptr; // [2048, 8192] = 33.55 MB L2-resident scratch
static __nv_bfloat16* g_s_h = nullptr;    // [2048, 256]  = 1.05 MB
static std::once_flag g_init;

struct LtPlan {
    bool valid = false;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr;
    cublasLtMatmulAlgo_t algo{};
};
static std::unordered_map<int, LtPlan> g_plans;
static std::mutex g_mu;

static void ensure_init() {
    std::call_once(g_init, []() {
        cublasLtCreate(&g_lt);
        cudaMalloc(&g_ws, g_ws_bytes);
        cudaMalloc(&g_s_norm, static_cast<size_t>(2048) * 8192 * sizeof(__nv_bfloat16));
        cudaMalloc(&g_s_h, static_cast<size_t>(2048) * 256 * sizeof(__nv_bfloat16));
        cublasLtMatmulDescCreate(&g_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(g_desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(g_desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    });
}

static const LtPlan& get_plan(int M_sl) {
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_plans.find(M_sl);
        if (it != g_plans.end()) return it->second;
    }
    LtPlan p;
    constexpr int N = 256, K = 8192;
    cublasLtMatrixLayoutCreate(&p.layA, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&p.layB, CUDA_R_16BF, K, M_sl, K);
    cublasLtMatrixLayoutCreate(&p.layC, CUDA_R_16BF, N, M_sl, N);

    static int down_red_env = []() {
        const char* s = std::getenv("SGLANG_QWEN4_SM89_HC_DOWN_RED");
        return s ? std::atoi(s) : 4; // 4 = OUTPUT_TYPE (BF16 splitK), 2 = COMPUTE_TYPE (FP32 splitK)
    }();
    const uint32_t pref_red = (down_red_env == 2)
        ? CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE
        : CUBLASLT_REDUCTION_SCHEME_OUTPUT_TYPE;

    struct Cand { int id, tile, stg, swiz, sk; uint32_t red; };
    std::vector<Cand> cands;
    if (hc_v24_mode() != 0) {
        // Empirically swept optimal SM89 s16816 plans for [M_sl, 8192] @ [256, 8192]^T
        if (M_sl >= 1536) {
            cands = {
                {6,  20, 15, 1,  4, pref_red},
                {21, 20, 15, 0,  4, pref_red},
                {6,  20, 15, 0,  4, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE},
                {21, 20, 15, 0,  4, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE},
            };
        } else if (M_sl >= 768) {
            cands = {
                {6,  20, 15, 0,  8, pref_red},
                {21, 20, 15, 0,  8, pref_red},
                {6,  20, 15, 0,  8, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE},
            };
        } else if (M_sl >= 384) {
            cands = {
                {6,  20, 15, 0, 16, pref_red},
                {21, 20, 15, 0, 16, pref_red},
                {6,  18, 12, 1,  8, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE},
            };
        } else if (M_sl >= 160) {
            cands = {
                {23, 18, 15, 0, 16, pref_red},
                {6,  18, 15, 1, 16, pref_red},
                {21, 17, 12, 0, 16, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE},
            };
        } else {
            cands = {
                {23, 17, 15, 1, 32, pref_red},
                {21, 17, 12, 1, 32, pref_red},
                {21, 15, 12, 0, 16, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE},
            };
        }
    } else {
        cands = {
            {5, 20, 7, 0, (M_sl <= 1536) ? 8 : 4, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE},
            {5, 20, 0, 0, (M_sl <= 1536) ? 8 : 4, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE},
            {6, 20, 15, 0, 2, CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE},
        };
    }

    for (auto& c : cands) {
        cublasLtMatmulAlgo_t algo{};
        if (cublasLtMatmulAlgoInit(g_lt, CUBLAS_COMPUTE_32F, CUDA_R_32F,
                                   CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                                   c.id, &algo) != CUBLAS_STATUS_SUCCESS) continue;
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &c.tile, sizeof(c.tile));
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &c.stg, sizeof(c.stg));
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &c.swiz, sizeof(c.swiz));
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &c.sk, sizeof(c.sk));
        cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &c.red, sizeof(c.red));
        cublasLtMatmulHeuristicResult_t chk{};
        if (cublasLtMatmulAlgoCheck(g_lt, g_desc, p.layA, p.layB, p.layC, p.layC, &algo, &chk) == CUBLAS_STATUS_SUCCESS &&
            chk.state == CUBLAS_STATUS_SUCCESS && chk.workspaceSize <= g_ws_bytes) {
            p.algo = algo;
            p.valid = true;
            break;
        }
    }
    if (!p.valid) {
        cublasLtMatmulPreference_t pref;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &g_ws_bytes, sizeof(g_ws_bytes));
        cublasLtMatmulHeuristicResult_t hr{};
        int ret = 0;
        if (cublasLtMatmulAlgoGetHeuristic(g_lt, g_desc, p.layA, p.layB, p.layC, p.layC, pref, 1, &hr, &ret) == CUBLAS_STATUS_SUCCESS && ret > 0) {
            p.algo = hr.algo;
            p.valid = true;
        }
        cublasLtMatmulPreferenceDestroy(pref);
    }
    std::lock_guard<std::mutex> lk(g_mu);
    auto [it, _] = g_plans.emplace(M_sl, p);
    return it->second;
}

static __nv_bfloat16* run_down_scratch(
    const __nv_bfloat16* x_p, const __nv_bfloat16* wd_p, int M, cudaStream_t stream
) {
    ensure_init();
    const auto& plan = get_plan(M);
    const float alpha = 1.0f, beta = 0.0f;
    cublasLtMatmul(
        g_lt, g_desc,
        &alpha, wd_p, plan.layA, x_p, plan.layB,
        &beta, g_s_h, plan.layC, g_s_h, plan.layC,
        &plan.algo, g_ws, g_ws_bytes, stream);
    return g_s_h;
}
} // namespace sm89_hc_sliced_lt

std::tuple<torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>>
sm89_hc_combine_norm_mix_sliced(
    torch::Tensor block_output,                    // [M, 2048]
    torch::Tensor residual,                        // [M, 8192]
    c10::optional<torch::Tensor> normed_residual,  // [M, 8192] or None
    c10::optional<torch::Tensor> cur_wi,           // [4, 8192] or None
    c10::optional<torch::Tensor> cur_gates,        // [M, 4] f32 or None
    c10::optional<torch::Tensor> next_wi,          // [4, 8192] or None
    torch::Tensor next_norm_weight,                // [8192]
    torch::Tensor next_w_down,                     // [256, 8192]
    torch::Tensor next_w_up,                       // [8192, 256]
    double eps
) {
    sm89_hc_sliced_lt::ensure_init();
    auto bo_c = block_output.is_contiguous() ? block_output : block_output.contiguous();
    auto hi_c = residual.is_contiguous() ? residual : residual.contiguous();
    auto nw_c = next_norm_weight.is_contiguous() ? next_norm_weight : next_norm_weight.contiguous();
    auto wd_c = next_w_down.is_contiguous() ? next_w_down : next_w_down.contiguous();
    auto wu_c = next_w_up.is_contiguous() ? next_w_up : next_w_up.contiguous();

    bool has_cg = cur_gates.has_value();
    bool has_nwi = next_wi.has_value();
    torch::Tensor nr_c, cwi_c, cg_c, nwi_c;
    if (!has_cg) {
        nr_c = normed_residual->is_contiguous() ? *normed_residual : normed_residual->contiguous();
        cwi_c = cur_wi->is_contiguous() ? *cur_wi : cur_wi->contiguous();
    } else {
        cg_c = cur_gates->is_contiguous() ? *cur_gates : cur_gates->contiguous();
    }
    if (has_nwi) {
        nwi_c = next_wi->is_contiguous() ? *next_wi : next_wi->contiguous();
    }

    const int M = static_cast<int>(bo_c.size(0));
    auto res_out = torch::empty_like(hi_c);
    auto mix_out = torch::empty({M, 2048}, bo_c.options());
    c10::optional<torch::Tensor> next_gates = c10::nullopt;
    if (has_nwi) {
        next_gates = torch::empty({M, 4}, bo_c.options().dtype(torch::kFloat32));
    }
    if (M == 0) return {res_out, mix_out, next_gates};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const auto* bo_p  = reinterpret_cast<const __nv_bfloat16*>(bo_c.data_ptr<at::BFloat16>());
    const auto* hi_p  = reinterpret_cast<const __nv_bfloat16*>(hi_c.data_ptr<at::BFloat16>());
    const auto* nr_p  = has_cg ? nullptr : reinterpret_cast<const __nv_bfloat16*>(nr_c.data_ptr<at::BFloat16>());
    const auto* cwi_p = has_cg ? nullptr : reinterpret_cast<const __nv_bfloat16*>(cwi_c.data_ptr<at::BFloat16>());
    const float* cg_p = has_cg ? cg_c.data_ptr<float>() : nullptr;
    const auto* nwi_p = has_nwi ? reinterpret_cast<const __nv_bfloat16*>(nwi_c.data_ptr<at::BFloat16>()) : nullptr;
    const auto* nw_p  = reinterpret_cast<const __nv_bfloat16*>(nw_c.data_ptr<at::BFloat16>());
    const auto* wd_p  = reinterpret_cast<const __nv_bfloat16*>(wd_c.data_ptr<at::BFloat16>());
    const auto* wu_p  = reinterpret_cast<const __nv_bfloat16*>(wu_c.data_ptr<at::BFloat16>());
    auto* ro_p        = reinterpret_cast<__nv_bfloat16*>(res_out.data_ptr<at::BFloat16>());
    auto* mx_p        = reinterpret_cast<__nv_bfloat16*>(mix_out.data_ptr<at::BFloat16>());
    float* ng_p       = has_nwi ? next_gates->data_ptr<float>() : nullptr;
    auto* nb_p        = sm89_hc_sliced_lt::g_s_norm;
    auto* hb_p        = sm89_hc_sliced_lt::g_s_h;
    const float eps_f = static_cast<float>(eps);
    const float alpha = 1.0f, beta = 0.0f;

    constexpr int S = 2048;
    for (int s0 = 0; s0 < M; s0 += S) {
        int ln = (M - s0 < S) ? (M - s0) : S;
        const int64_t off_2k = static_cast<int64_t>(s0) * 2048;
        const int64_t off_8k = static_cast<int64_t>(s0) * 8192;
        const int64_t off_4  = static_cast<int64_t>(s0) * 4;

        // 1) Combine + Norm + NextGates into L2-resident nb_p!
        if (has_cg) {
            if (has_nwi)
                hc_combine_norm_v2_k<true, true, true, true><<<ln, 256, 0, stream>>>(
                    bo_p + off_2k, hi_p + off_8k, nullptr, nullptr, cg_p + off_4,
                    nwi_p, nw_p, ro_p + off_8k, nb_p, ng_p + off_4, eps_f);
            else
                hc_combine_norm_v2_k<true, true, false, true><<<ln, 256, 0, stream>>>(
                    bo_p + off_2k, hi_p + off_8k, nullptr, nullptr, cg_p + off_4,
                    nullptr, nw_p, ro_p + off_8k, nb_p, nullptr, eps_f);
        } else {
            if (has_nwi)
                hc_combine_norm_v2_k<true, false, true, true><<<ln, 256, 0, stream>>>(
                    bo_p + off_2k, hi_p + off_8k, nr_p + off_8k, cwi_p, nullptr,
                    nwi_p, nw_p, ro_p + off_8k, nb_p, ng_p + off_4, eps_f);
            else
                hc_combine_norm_v2_k<true, false, false, true><<<ln, 256, 0, stream>>>(
                    bo_p + off_2k, hi_p + off_8k, nr_p + off_8k, cwi_p, nullptr,
                    nullptr, nw_p, ro_p + off_8k, nb_p, nullptr, eps_f);
        }

        // 2) HC Down GEMM [ln, 8192] @ [256, 8192]^T -> hb_p (reads L2-hot nb_p!)
        const auto& plan = sm89_hc_sliced_lt::get_plan(ln);
        cublasLtMatmul(
            sm89_hc_sliced_lt::g_lt, sm89_hc_sliced_lt::g_desc,
            &alpha, wd_p, plan.layA, nb_p, plan.layB,
            &beta, hb_p, plan.layC, hb_p, plan.layC,
            &plan.algo, sm89_hc_sliced_lt::g_ws, sm89_hc_sliced_lt::g_ws_bytes, stream);

        // 3) Scale+SiLU + HC Up Fuse directly into mix_out[s0:s1] (reads L2-hot nb_p!)
        if (hc_v24_mode() != 0) {
            launch_hc_mix_up_fuse_v3<true>(hb_p, wu_p, nb_p, mx_p + off_2k, ln, stream);
        } else {
            const int64_t numel = static_cast<int64_t>(ln) * 256;
            const int blocks = static_cast<int>(((numel >> 3) + 255) / 256);
            scale_silu_bf16_inplace_kernel<<<blocks, 256, 0, stream>>>(hb_p, numel);
            if (ln <= 512) {
                dim3 grid(2048 / 64, (ln + 31) / 32);
                hc_mix_up_fuse_mma_v2_kernel<32, 2, 4, true><<<grid, 256, 0, stream>>>(hb_p, wu_p, nb_p, mx_p + off_2k, ln);
            } else {
                dim3 grid(2048 / 64, (ln + 63) / 64);
                hc_mix_up_fuse_mma_v2_kernel<64, 4, 2, true><<<grid, 256, 0, stream>>>(hb_p, wu_p, nb_p, mx_p + off_2k, ln);
            }
        }
    }
    return {res_out, mix_out, next_gates};
}

std::tuple<torch::Tensor, c10::optional<torch::Tensor>> sm89_hc_combine_and_norm(
    torch::Tensor block_output,    // [M, 2048] bf16
    torch::Tensor residual,        // [M, 8192] bf16
    torch::Tensor normed_residual, // [M, 8192] bf16
    torch::Tensor w_inject,        // [4, 8192] bf16
    c10::optional<torch::Tensor> next_norm_weight, // [8192] bf16 or None
    double eps
) {
    TORCH_CHECK(block_output.is_cuda() && block_output.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(block_output.dim() == 2 && block_output.size(1) == 2048);
    TORCH_CHECK(residual.size(1) == 8192 && normed_residual.size(1) == 8192);
    TORCH_CHECK(w_inject.size(0) == 4 && w_inject.size(1) == 8192);

    block_output = block_output.contiguous();
    residual = residual.contiguous();
    normed_residual = normed_residual.contiguous();
    w_inject = w_inject.contiguous();

    const int M = static_cast<int>(block_output.size(0));
    auto res_out = torch::empty_like(residual);
    c10::optional<torch::Tensor> norm_out = c10::nullopt;
    const __nv_bfloat16* nw_ptr = nullptr;
    __nv_bfloat16* no_ptr = nullptr;
    bool do_norm = next_norm_weight.has_value();

    if (do_norm) {
        auto nw = next_norm_weight.value().contiguous();
        TORCH_CHECK(nw.scalar_type() == torch::kBFloat16 && nw.numel() == 8192);
        norm_out = torch::empty_like(residual);
        nw_ptr = reinterpret_cast<const __nv_bfloat16*>(nw.data_ptr<at::BFloat16>());
        no_ptr = reinterpret_cast<__nv_bfloat16*>(norm_out.value().data_ptr<at::BFloat16>());
    }
    if (M == 0) return {res_out, norm_out};

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    const auto* bo_p = reinterpret_cast<const __nv_bfloat16*>(block_output.data_ptr<at::BFloat16>());
    const auto* r_p = reinterpret_cast<const __nv_bfloat16*>(residual.data_ptr<at::BFloat16>());
    const auto* nr_p = reinterpret_cast<const __nv_bfloat16*>(normed_residual.data_ptr<at::BFloat16>());
    const auto* wi_p = reinterpret_cast<const __nv_bfloat16*>(w_inject.data_ptr<at::BFloat16>());
    auto* ro_p = reinterpret_cast<__nv_bfloat16*>(res_out.data_ptr<at::BFloat16>());

    if (M <= 128) {
        dim3 grid(4, M);
        if (do_norm) {
            hc_combine_and_norm_small_m_kernel<true><<<grid, 256, 0, stream>>>(
                bo_p, r_p, nr_p, wi_p, nw_ptr, ro_p, no_ptr, static_cast<float>(eps)
            );
        } else {
            hc_combine_and_norm_small_m_kernel<false><<<grid, 256, 0, stream>>>(
                bo_p, r_p, nr_p, wi_p, nullptr, ro_p, nullptr, static_cast<float>(eps)
            );
        }
    } else {
        if (do_norm) {
            hc_combine_and_norm_large_m_kernel<true><<<M, 256, 0, stream>>>(
                bo_p, r_p, nr_p, wi_p, nw_ptr, ro_p, no_ptr, static_cast<float>(eps)
            );
        } else {
            hc_combine_and_norm_large_m_kernel<false><<<M, 256, 0, stream>>>(
                bo_p, r_p, nr_p, wi_p, nullptr, ro_p, nullptr, static_cast<float>(eps)
            );
        }
    }
    return {res_out, norm_out};
}

torch::Tensor sm89_gdn_recurrent_update(
    torch::Tensor A_log,
    torch::Tensor a,
    torch::Tensor dt_bias,
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor b,
    torch::Tensor initial_state_source,
    torch::Tensor initial_state_indices,
    c10::optional<torch::Tensor> cu_seqlens,
    c10::optional<torch::Tensor> intermediate_states_buffer,
    c10::optional<torch::Tensor> intermediate_state_indices,
    int64_t cache_steps,
    double scale,
    bool use_qk_l2norm,
    bool disable_state_update,
    bool round_state_to_bf16,
    bool round_beta_to_input_dtype
) {
    // Shapes match fused_sigmoid_gating_delta_rule_update:
    //   varlen: q [1, total_T, H, K] or [total_T, H, K]; fixed: [B, T, H, K]
    //   a, b: [1, total_T, HV] or [total_T, HV] or [B, T, HV]
    const bool is_varlen = cu_seqlens.has_value();
    int B, T_fixed, total_T, H, HV, K, V;

    if (q.dim() == 4) {
        if (is_varlen) {
            B = static_cast<int>(cu_seqlens.value().numel()) - 1;
            total_T = static_cast<int>(q.size(1));
            T_fixed = 0;
        } else {
            B = static_cast<int>(q.size(0));
            T_fixed = static_cast<int>(q.size(1));
            total_T = B * T_fixed;
        }
        H = static_cast<int>(q.size(2));
        K = static_cast<int>(q.size(3));
        HV = static_cast<int>(v.size(2));
        V = static_cast<int>(v.size(3));
    } else {
        TORCH_CHECK(q.dim() == 3);
        total_T = static_cast<int>(q.size(0));
        H = static_cast<int>(q.size(1));
        K = static_cast<int>(q.size(2));
        HV = static_cast<int>(v.size(1));
        V = static_cast<int>(v.size(2));
        B = is_varlen ? (static_cast<int>(cu_seqlens.value().numel()) - 1) : 1;
        T_fixed = is_varlen ? 0 : total_T;
    }

    TORCH_CHECK(K == 128 && V == 128, "sm89_gdn_recurrent_update requires K=128, V=128");
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && k.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(v.scalar_type() == torch::kBFloat16 && a.scalar_type() == torch::kBFloat16 && b.scalar_type() == torch::kBFloat16);

    // Ensure innermost dims are contiguous; preserve token-dim stride!
    auto q_flat = (q.dim() == 4) ? q.reshape({total_T, H, K}) : q;
    auto k_flat = (k.dim() == 4) ? k.reshape({total_T, H, K}) : k;
    auto v_flat = (v.dim() == 4) ? v.reshape({total_T, HV, V}) : v;
    auto a_flat = (a.dim() == 3) ? a.reshape({total_T, HV}) : a;
    auto b_flat = (b.dim() == 3) ? b.reshape({total_T, HV}) : b;

    // Make sure trailing head+dim are contiguous (if not, make contiguous copy)
    if (q_flat.stride(2) != 1 || q_flat.stride(1) != K) q_flat = q_flat.contiguous();
    if (k_flat.stride(2) != 1 || k_flat.stride(1) != K) k_flat = k_flat.contiguous();
    if (v_flat.stride(2) != 1 || v_flat.stride(1) != V) v_flat = v_flat.contiguous();
    if (a_flat.stride(1) != 1) a_flat = a_flat.contiguous();
    if (b_flat.stride(1) != 1) b_flat = b_flat.contiguous();

    const int64_t stride_q = q_flat.stride(0);
    const int64_t stride_k = k_flat.stride(0);
    const int64_t stride_v = v_flat.stride(0);
    const int64_t stride_a = a_flat.stride(0);
    const int64_t stride_b = b_flat.stride(0);

    auto A_log_f = (A_log.scalar_type() == torch::kFloat32) ? A_log.contiguous() : A_log.to(torch::kFloat32).contiguous();
    auto dt_bias_f = (dt_bias.scalar_type() == torch::kFloat32) ? dt_bias.contiguous() : dt_bias.to(torch::kFloat32).contiguous();
    auto h0_idx_c = initial_state_indices.contiguous();
    const bool h0_idx_i32 = (h0_idx_c.scalar_type() == torch::kInt32);
    TORCH_CHECK(h0_idx_i32 || h0_idx_c.scalar_type() == torch::kInt64);
    const void* h0_idx_ptr = h0_idx_c.data_ptr();

    const void* cu_ptr = nullptr;
    bool cu_i32 = false;
    torch::Tensor cu_c;
    if (is_varlen) {
        cu_c = cu_seqlens.value().contiguous();
        cu_i32 = (cu_c.scalar_type() == torch::kInt32);
        TORCH_CHECK(cu_i32 || cu_c.scalar_type() == torch::kInt64);
        cu_ptr = cu_c.data_ptr();
    }

    const bool cache_inter = intermediate_states_buffer.has_value();
    const void* inter_idx_ptr = nullptr;
    bool inter_idx_i32 = false;
    torch::Tensor inter_idx_c;
    int64_t cache_stride_steps = cache_steps;
    if (cache_inter) {
        auto& ib = intermediate_states_buffer.value();
        cache_stride_steps = ib.stride(0) / (static_cast<int64_t>(HV) * K * V);
        TORCH_CHECK(intermediate_state_indices.has_value());
        inter_idx_c = intermediate_state_indices.value().contiguous();
        inter_idx_i32 = (inter_idx_c.scalar_type() == torch::kInt32);
        TORCH_CHECK(inter_idx_i32 || inter_idx_c.scalar_type() == torch::kInt64);
        inter_idx_ptr = inter_idx_c.data_ptr();
    }

    // Output shape matches fused_sigmoid_gating_delta_rule_update (returns [total_T, HV, V] for varlen, [B, T, HV, V] for fixed)
    torch::Tensor out = is_varlen
        ? torch::empty({total_T, HV, V}, q.options())
        : torch::empty({B, T_fixed, HV, V}, q.options());

    if (B == 0 || total_T == 0) return out;

    const int64_t stride_h0 = initial_state_source.stride(0);
    const float scale_f = (scale > 0.0) ? static_cast<float>(scale) : (1.0f / sqrtf(static_cast<float>(K)));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(V / 8, HV, B);

    auto launch = [&](auto state_tag) {
        using StateT = decltype(state_tag);
        StateT* h0_p = nullptr;
        StateT* inter_p = nullptr;
        if constexpr (std::is_same_v<StateT, __nv_bfloat16>) {
            h0_p = reinterpret_cast<__nv_bfloat16*>(initial_state_source.data_ptr<at::BFloat16>());
            if (cache_inter) inter_p = reinterpret_cast<__nv_bfloat16*>(intermediate_states_buffer.value().data_ptr<at::BFloat16>());
        } else {
            h0_p = initial_state_source.data_ptr<float>();
            if (cache_inter) inter_p = intermediate_states_buffer.value().data_ptr<float>();
        }

        auto dispatch_flags = [&](auto varlen_c, auto disable_c, auto cache_c, auto rs_c, auto rb_c) {
            constexpr bool VL = decltype(varlen_c)::value;
            constexpr bool DU = decltype(disable_c)::value;
            constexpr bool CI = decltype(cache_c)::value;
            constexpr bool RS = decltype(rs_c)::value;
            constexpr bool RB = decltype(rb_c)::value;
            if (use_qk_l2norm) {
                sm89_gdn_recurrent_kernel<StateT, VL, DU, CI, RS, RB, true><<<grid, 256, 0, stream>>>(
                    A_log_f.data_ptr<float>(),
                    reinterpret_cast<const __nv_bfloat16*>(a_flat.data_ptr<at::BFloat16>()),
                    dt_bias_f.data_ptr<float>(),
                    reinterpret_cast<const __nv_bfloat16*>(q_flat.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(k_flat.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(v_flat.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(b_flat.data_ptr<at::BFloat16>()),
                    reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
                    h0_p, h0_idx_ptr, h0_idx_i32, stride_h0,
                    cu_ptr, cu_i32, inter_p, inter_idx_ptr, inter_idx_i32, cache_stride_steps,
                    scale_f, T_fixed, total_T,
                    stride_a, stride_q, stride_k, stride_v, stride_b, B, H, HV
                );
            } else {
                sm89_gdn_recurrent_kernel<StateT, VL, DU, CI, RS, RB, false><<<grid, 256, 0, stream>>>(
                    A_log_f.data_ptr<float>(),
                    reinterpret_cast<const __nv_bfloat16*>(a_flat.data_ptr<at::BFloat16>()),
                    dt_bias_f.data_ptr<float>(),
                    reinterpret_cast<const __nv_bfloat16*>(q_flat.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(k_flat.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(v_flat.data_ptr<at::BFloat16>()),
                    reinterpret_cast<const __nv_bfloat16*>(b_flat.data_ptr<at::BFloat16>()),
                    reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
                    h0_p, h0_idx_ptr, h0_idx_i32, stride_h0,
                    cu_ptr, cu_i32, inter_p, inter_idx_ptr, inter_idx_i32, cache_stride_steps,
                    scale_f, T_fixed, total_T,
                    stride_a, stride_q, stride_k, stride_v, stride_b, B, H, HV
                );
            }
        };

        // Fast-path exact instantiations for Qwen4 decode & DFlash2 target_verify
        if (is_varlen && disable_state_update && cache_inter && round_state_to_bf16 && round_beta_to_input_dtype) {
            dispatch_flags(std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{});
        } else if (is_varlen && disable_state_update && cache_inter && !round_state_to_bf16 && !round_beta_to_input_dtype) {
            dispatch_flags(std::true_type{}, std::true_type{}, std::true_type{}, std::false_type{}, std::false_type{});
        } else if (is_varlen && disable_state_update && cache_inter && !round_state_to_bf16 && round_beta_to_input_dtype) {
            dispatch_flags(std::true_type{}, std::true_type{}, std::true_type{}, std::false_type{}, std::true_type{});
        } else if (is_varlen && !disable_state_update && !cache_inter && !round_state_to_bf16 && !round_beta_to_input_dtype) {
            dispatch_flags(std::true_type{}, std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
        } else if (is_varlen && !disable_state_update && !cache_inter && round_state_to_bf16 && round_beta_to_input_dtype) {
            dispatch_flags(std::true_type{}, std::false_type{}, std::false_type{}, std::true_type{}, std::true_type{});
        } else if (!is_varlen && !disable_state_update && !cache_inter && !round_state_to_bf16 && !round_beta_to_input_dtype) {
            dispatch_flags(std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{}, std::false_type{});
        } else if (!is_varlen && disable_state_update && cache_inter && round_state_to_bf16 && round_beta_to_input_dtype) {
            dispatch_flags(std::false_type{}, std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{});
        } else {
            TORCH_CHECK(false, "Unsupported flag combination in sm89_gdn_recurrent_update");
        }
    };

    if (initial_state_source.scalar_type() == torch::kBFloat16) {
        launch(__nv_bfloat16{});
    } else if (initial_state_source.scalar_type() == torch::kFloat32) {
        launch(float{});
    } else {
        TORCH_CHECK(false, "Unsupported state dtype in sm89_gdn_recurrent_update");
    }
    return out;
}


// ============================================================================
// 4. OPT-2B: FUSED CAUSAL CONV1D (K=4) + QKV SPLIT + QK L2NORM + GDN GATING
//    - 128-bit uint4 streaming loads/stores, 0 bytes SMEM, 0 barriers, 0 spill!
//    - Eliminates 134.2 MB mixed_qkv round-trip & 123K Triton spill sectors!
// ============================================================================
namespace sm89_gdn_conv_split_v2 {

__device__ __forceinline__ float halfwarp_sum_f32(float v) {
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}
__device__ __forceinline__ int64_t ld_idx(const void* p, int64_t i, bool is_i64) {
    return is_i64 ? reinterpret_cast<const int64_t*>(p)[i]
                  : static_cast<int64_t>(reinterpret_cast<const int32_t*>(p)[i]);
}
__device__ __forceinline__ float ld_f_or_bf16(const void* p, int64_t i, bool is_f32) {
    return is_f32 ? reinterpret_cast<const float*>(p)[i]
                  : __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p)[i]);
}
__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ void st_cs_u4(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
__device__ __forceinline__ uint4 pack8(const float in[8]) {
    __nv_bfloat162 b2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) b2[i] = __floats2bfloat162_rn(in[2*i], in[2*i+1]);
    return *reinterpret_cast<const uint4*>(b2);
}

template <bool HAS_BIAS, bool DO_SILU, bool NORMALIZE_QK, bool FUSE_GATING>
__global__ void __launch_bounds__(128, 4)
sm89_conv1d_qkv_split_prefill_v2_k(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ conv_b,
    const __nv_bfloat16* __restrict__ conv_states,
    const bool* __restrict__ has_init_state,
    const void* __restrict__ cache_indices,
    const void* __restrict__ query_start_loc,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    const void* __restrict__ A_log,
    const void* __restrict__ a_in,
    const void* __restrict__ b_in,
    const void* __restrict__ dt_bias,
    int T, int num_seqs,
    int64_t st_mq_t, int64_t st_cw_d, int64_t st_cs_slot, int64_t st_cs_d, int64_t st_cs_w,
    int64_t st_a_t, int64_t st_b_t,
    bool cidx_i64, bool qsl_i64, bool alog_f32, bool a_f32, bool b_f32, bool dtb_f32
) {
    constexpr int BT = 32;
    const int tid = threadIdx.x;
    const int hw_id = tid >> 4;
    const int hlane = tid & 15;
    const int head_id = blockIdx.x * 8 + hw_id;
    if (head_id >= 64) return;
    const int t0 = blockIdx.y * BT;
    const int t1 = min(T, t0 + BT);
    if (t0 >= t1) return;

    const int d_base = head_id * 128 + hlane * 8;

    __nv_bfloat162 w0_2[4], w1_2[4], w2_2[4], w3_2[4], bs_2[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __nv_bfloat16* wp0 = conv_w + static_cast<int64_t>(d_base + 2*i) * st_cw_d;
        const __nv_bfloat16* wp1 = conv_w + static_cast<int64_t>(d_base + 2*i + 1) * st_cw_d;
        w0_2[i] = __halves2bfloat162(wp0[0], wp1[0]);
        w1_2[i] = __halves2bfloat162(wp0[1], wp1[1]);
        w2_2[i] = __halves2bfloat162(wp0[2], wp1[2]);
        w3_2[i] = __halves2bfloat162(wp0[3], wp1[3]);
        if constexpr (HAS_BIAS) {
            bs_2[i] = __halves2bfloat162(conv_b[d_base + 2*i], conv_b[d_base + 2*i + 1]);
        }
    }

    float my_neg_exp_alog = 0.0f, my_dt_bias = 0.0f;
    const bool do_gate_lane = FUSE_GATING && (blockIdx.x == 0) && (tid < 32);
    if (do_gate_lane) {
        my_neg_exp_alog = -expf(ld_f_or_bf16(A_log, tid, alog_f32));
        my_dt_bias = ld_f_or_bf16(dt_bias, tid, dtb_f32);
    }

    int lo = 0, hi = num_seqs - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (ld_idx(query_start_loc, mid, qsl_i64) <= t0) lo = mid;
        else hi = mid - 1;
    }
    int seq_id = lo;
    int seq_start = static_cast<int>(ld_idx(query_start_loc, seq_id, qsl_i64));
    int seq_end   = static_cast<int>(ld_idx(query_start_loc, seq_id + 1, qsl_i64));

    auto load_init = [&](int s_id, uint4& xm3, uint4& xm2, uint4& xm1, int rel) {
        if (rel >= 3) {
            xm3 = ld_cs_u4(mixed_qkv + static_cast<int64_t>(seq_start + rel - 3) * st_mq_t + d_base);
            xm2 = ld_cs_u4(mixed_qkv + static_cast<int64_t>(seq_start + rel - 2) * st_mq_t + d_base);
            xm1 = ld_cs_u4(mixed_qkv + static_cast<int64_t>(seq_start + rel - 1) * st_mq_t + d_base);
            return;
        }
        uint4 z4 = make_uint4(0, 0, 0, 0);
        uint4 st0 = z4, st1 = z4, st2 = z4;
        if (has_init_state[s_id]) {
            int64_t slot = ld_idx(cache_indices, s_id, cidx_i64);
            if (slot >= 0) {
                __nv_bfloat16* p0 = reinterpret_cast<__nv_bfloat16*>(&st0);
                __nv_bfloat16* p1 = reinterpret_cast<__nv_bfloat16*>(&st1);
                __nv_bfloat16* p2 = reinterpret_cast<__nv_bfloat16*>(&st2);
                const __nv_bfloat16* sp = conv_states + slot * st_cs_slot + static_cast<int64_t>(d_base) * st_cs_d;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const __nv_bfloat16* p = sp + i * st_cs_d;
                    p0[i] = p[0 * st_cs_w]; p1[i] = p[1 * st_cs_w]; p2[i] = p[2 * st_cs_w];
                }
            }
        }
        if (rel == 0) { xm3 = st0; xm2 = st1; xm1 = st2; }
        else if (rel == 1) {
            xm3 = st1; xm2 = st2;
            xm1 = ld_cs_u4(mixed_qkv + static_cast<int64_t>(seq_start) * st_mq_t + d_base);
        } else {
            xm3 = st2;
            xm2 = ld_cs_u4(mixed_qkv + static_cast<int64_t>(seq_start) * st_mq_t + d_base);
            xm1 = ld_cs_u4(mixed_qkv + static_cast<int64_t>(seq_start + 1) * st_mq_t + d_base);
        }
    };

    uint4 xm3, xm2, xm1;
    load_init(seq_id, xm3, xm2, xm1, t0 - seq_start);

    __nv_bfloat16* out_base;
    int64_t out_stride_t;
    if (head_id < 16) {
        out_base = q_out + head_id * 128 + hlane * 8;
        out_stride_t = 2048;
    } else if (head_id < 32) {
        out_base = k_out + (head_id - 16) * 128 + hlane * 8;
        out_stride_t = 2048;
    } else {
        out_base = v_out + (head_id - 32) * 128 + hlane * 8;
        out_stride_t = 4096;
    }

    for (int t = t0; t < t1; ++t) {
        while (t >= seq_end && seq_id + 1 < num_seqs) {
            seq_id++;
            seq_start = static_cast<int>(ld_idx(query_start_loc, seq_id, qsl_i64));
            seq_end   = static_cast<int>(ld_idx(query_start_loc, seq_id + 1, qsl_i64));
            if (t < seq_end) load_init(seq_id, xm3, xm2, xm1, 0);
        }

        uint4 x0 = ld_cs_u4(mixed_qkv + static_cast<int64_t>(t) * st_mq_t + d_base);
        const __nv_bfloat162* b_m3 = reinterpret_cast<const __nv_bfloat162*>(&xm3);
        const __nv_bfloat162* b_m2 = reinterpret_cast<const __nv_bfloat162*>(&xm2);
        const __nv_bfloat162* b_m1 = reinterpret_cast<const __nv_bfloat162*>(&xm1);
        const __nv_bfloat162* b_0  = reinterpret_cast<const __nv_bfloat162*>(&x0);

        float y[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 a0 = HAS_BIAS ? __bfloat1622float2(bs_2[i]) : make_float2(0.f, 0.f);
            float2 fm3 = __bfloat1622float2(b_m3[i]), fw0 = __bfloat1622float2(w0_2[i]);
            float2 fm2 = __bfloat1622float2(b_m2[i]), fw1 = __bfloat1622float2(w1_2[i]);
            float2 fm1 = __bfloat1622float2(b_m1[i]), fw2 = __bfloat1622float2(w2_2[i]);
            float2 f0  = __bfloat1622float2(b_0[i]),  fw3 = __bfloat1622float2(w3_2[i]);
            a0.x = fmaf(fw0.x, fm3.x, a0.x); a0.y = fmaf(fw0.y, fm3.y, a0.y);
            a0.x = fmaf(fw1.x, fm2.x, a0.x); a0.y = fmaf(fw1.y, fm2.y, a0.y);
            a0.x = fmaf(fw2.x, fm1.x, a0.x); a0.y = fmaf(fw2.y, fm1.y, a0.y);
            a0.x = fmaf(fw3.x, f0.x,  a0.x); a0.y = fmaf(fw3.y, f0.y,  a0.y);
            if constexpr (DO_SILU) {
                a0.x = silu_f32(a0.x);
                a0.y = silu_f32(a0.y);
            }
            y[2*i] = a0.x; y[2*i+1] = a0.y;
        }
        xm3 = xm2; xm2 = xm1; xm1 = x0;

        if constexpr (NORMALIZE_QK) {
            if (head_id < 32) {
                float sq = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float yb = __bfloat162float(__float2bfloat16_rn(y[i]));
                    y[i] = yb;
                    sq = fmaf(yb, yb, sq);
                }
                sq = halfwarp_sum_f32(sq);
                float inv = rsqrtf(sq + 1e-6f);
#pragma unroll
                for (int i = 0; i < 8; ++i) y[i] *= inv;
            }
        }

        st_cs_u4(out_base + static_cast<int64_t>(t) * out_stride_t, pack8(y));

        if (do_gate_lane) {
            float av = ld_f_or_bf16(a_in, static_cast<int64_t>(t) * st_a_t + tid, a_f32);
            float bv = ld_f_or_bf16(b_in, static_cast<int64_t>(t) * st_b_t + tid, b_f32);
            float x = av + my_dt_bias;
            float sp = (x <= 20.0f) ? log1pf(expf(x)) : x;
            g_out[static_cast<int64_t>(t) * 32 + tid] = my_neg_exp_alog * sp;
            float sig = 1.0f / (1.0f + expf(-bv));
            if (!b_f32) sig = __bfloat162float(__float2bfloat16_rn(sig));
            beta_out[static_cast<int64_t>(t) * 32 + tid] = sig;
        }
    }
}

__global__ void sm89_update_conv_states_prefill_v2_k(
    const __nv_bfloat16* __restrict__ mixed_qkv,
    __nv_bfloat16* __restrict__ conv_states,
    const bool* __restrict__ has_init_state,
    const void* __restrict__ cache_indices,
    const void* __restrict__ query_start_loc,
    int64_t st_mq_t, int64_t st_cs_slot, int64_t st_cs_d, int64_t st_cs_w,
    bool cidx_i64, bool qsl_i64
) {
    const int d = blockIdx.x * 128 + threadIdx.x;
    const int s = blockIdx.y;
    if (d >= 8192) return;
    int64_t slot = ld_idx(cache_indices, s, cidx_i64);
    if (slot < 0) return;
    int seq_start = static_cast<int>(ld_idx(query_start_loc, s, qsl_i64));
    int seq_end   = static_cast<int>(ld_idx(query_start_loc, s + 1, qsl_i64));
    int seq_len   = seq_end - seq_start;
    if (seq_len <= 0) return;

    __nv_bfloat16* sp = conv_states + slot * st_cs_slot + static_cast<int64_t>(d) * st_cs_d;
    __nv_bfloat16 z = __float2bfloat16_rn(0.0f);
    __nv_bfloat16 o0, o1, o2;
    if (seq_len >= 3) {
        o0 = mixed_qkv[static_cast<int64_t>(seq_end - 3) * st_mq_t + d];
        o1 = mixed_qkv[static_cast<int64_t>(seq_end - 2) * st_mq_t + d];
        o2 = mixed_qkv[static_cast<int64_t>(seq_end - 1) * st_mq_t + d];
    } else {
        __nv_bfloat16 s1 = has_init_state[s] ? sp[1 * st_cs_w] : z;
        __nv_bfloat16 s2 = has_init_state[s] ? sp[2 * st_cs_w] : z;
        if (seq_len == 2) {
            o0 = s2;
            o1 = mixed_qkv[static_cast<int64_t>(seq_end - 2) * st_mq_t + d];
            o2 = mixed_qkv[static_cast<int64_t>(seq_end - 1) * st_mq_t + d];
        } else {
            o0 = s1; o1 = s2;
            o2 = mixed_qkv[static_cast<int64_t>(seq_end - 1) * st_mq_t + d];
        }
    }
    sp[0 * st_cs_w] = o0; sp[1 * st_cs_w] = o1; sp[2 * st_cs_w] = o2;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, c10::optional<torch::Tensor>, c10::optional<torch::Tensor>>
sm89_conv1d_qkv_split_prefill(
    torch::Tensor mixed_qkv,
    torch::Tensor conv_w,
    c10::optional<torch::Tensor> conv_b,
    torch::Tensor conv_states,
    torch::Tensor has_init_state,
    torch::Tensor cache_indices,
    torch::Tensor query_start_loc,
    bool do_silu,
    bool normalize_qk,
    c10::optional<torch::Tensor> A_log,
    c10::optional<torch::Tensor> a_in,
    c10::optional<torch::Tensor> b_in,
    c10::optional<torch::Tensor> dt_bias
) {
    const int T = static_cast<int>(mixed_qkv.size(0));
    const int num_seqs = static_cast<int>(query_start_loc.size(0)) - 1;
    auto opts = mixed_qkv.options();
    auto q_out = torch::empty({1, T, 16, 128}, opts);
    auto k_out = torch::empty({1, T, 16, 128}, opts);
    auto v_out = torch::empty({1, T, 32, 128}, opts);

    bool fg = A_log.has_value() && a_in.has_value() && b_in.has_value() && dt_bias.has_value();
    c10::optional<torch::Tensor> g_out = c10::nullopt;
    c10::optional<torch::Tensor> beta_out = c10::nullopt;
    if (fg) {
        g_out = torch::empty({1, T, 32}, opts.dtype(torch::kFloat32));
        beta_out = torch::empty({1, T, 32}, opts.dtype(torch::kFloat32));
    }
    if (T == 0 || num_seqs <= 0) return {q_out, k_out, v_out, g_out, beta_out};

    bool mq_ok = (mixed_qkv.stride(1) == 1) && ((mixed_qkv.stride(0) & 7) == 0)
                 && ((reinterpret_cast<uintptr_t>(mixed_qkv.data_ptr()) & 15) == 0);
    auto mq = mq_ok ? mixed_qkv : mixed_qkv.contiguous();
    auto cw = conv_w.is_contiguous() ? conv_w : conv_w.contiguous();
    auto his = has_init_state.to(torch::kBool).contiguous();
    bool hb = conv_b.has_value();
    torch::Tensor cb_c;
    if (hb) cb_c = conv_b->contiguous();

    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(8, (T + 31) / 32);

    auto launch = [&](auto hb_t, auto ds_t, auto nqk_t, auto fg_t) {
        sm89_conv1d_qkv_split_prefill_v2_k<decltype(hb_t)::value, decltype(ds_t)::value, decltype(nqk_t)::value, decltype(fg_t)::value>
            <<<grid, 128, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(mq.data_ptr()),
                reinterpret_cast<const __nv_bfloat16*>(cw.data_ptr()),
                hb ? reinterpret_cast<const __nv_bfloat16*>(cb_c.data_ptr()) : nullptr,
                reinterpret_cast<const __nv_bfloat16*>(conv_states.data_ptr()),
                his.data_ptr<bool>(), cache_indices.data_ptr(), query_start_loc.data_ptr(),
                reinterpret_cast<__nv_bfloat16*>(q_out.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(k_out.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(v_out.data_ptr()),
                fg ? g_out->data_ptr<float>() : nullptr,
                fg ? beta_out->data_ptr<float>() : nullptr,
                fg ? A_log->data_ptr() : nullptr,
                fg ? a_in->data_ptr() : nullptr,
                fg ? b_in->data_ptr() : nullptr,
                fg ? dt_bias->data_ptr() : nullptr,
                T, num_seqs, mq.stride(0), cw.stride(0),
                conv_states.stride(0), conv_states.stride(1), conv_states.stride(2),
                fg ? a_in->stride(0) : 0, fg ? b_in->stride(0) : 0,
                cache_indices.scalar_type() == torch::kInt64,
                query_start_loc.scalar_type() == torch::kInt64,
                fg && A_log->scalar_type() == torch::kFloat32,
                fg && a_in->scalar_type() == torch::kFloat32,
                fg && b_in->scalar_type() == torch::kFloat32,
                fg && dt_bias->scalar_type() == torch::kFloat32
            );
    };
    auto d_fg = [&](auto hb_t, auto ds_t, auto nqk_t) {
        if (fg) launch(hb_t, ds_t, nqk_t, std::true_type{});
        else    launch(hb_t, ds_t, nqk_t, std::false_type{});
    };
    auto d_nqk = [&](auto hb_t, auto ds_t) {
        if (normalize_qk) d_fg(hb_t, ds_t, std::true_type{});
        else              d_fg(hb_t, ds_t, std::false_type{});
    };
    if (hb) {
        if (do_silu) d_nqk(std::true_type{}, std::true_type{});
        else         d_nqk(std::true_type{}, std::false_type{});
    } else {
        if (do_silu) d_nqk(std::false_type{}, std::true_type{});
        else         d_nqk(std::false_type{}, std::false_type{});
    }

    sm89_update_conv_states_prefill_v2_k<<<dim3(64, num_seqs), 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(mq.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(conv_states.data_ptr()),
        his.data_ptr<bool>(), cache_indices.data_ptr(), query_start_loc.data_ptr(),
        mq.stride(0), conv_states.stride(0), conv_states.stride(1), conv_states.stride(2),
        cache_indices.scalar_type() == torch::kInt64,
        query_start_loc.scalar_type() == torch::kInt64
    );
    return {q_out, k_out, v_out, g_out, beta_out};
}

} // namespace sm89_gdn_conv_split_v2

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    cudaFuncSetAttribute(hc_mix_up_fuse_mma_v2_kernel<64, 4, 2, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(hc_mix_up_fuse_mma_v2_kernel<32, 2, 4, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(hc_mix_up_fuse_mma_v2_kernel<64, 4, 2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(hc_mix_up_fuse_mma_v2_kernel<32, 2, 4, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(hc_mix_up_fuse_mma_v3a_kernel<64, 4, 2, 2, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(hc_mix_up_fuse_mma_v3a_kernel<32, 2, 4, 2, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(hc_mix_up_fuse_mma_v3a_kernel<64, 4, 2, 2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(hc_mix_up_fuse_mma_v3a_kernel<32, 2, 4, 2, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(hc_mix_up_fuse_mma_v3b_kernel<false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(hc_mix_up_fuse_mma_v3b_kernel<true, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(hc_mix_up_fuse_mma_v3b_kernel<false, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(hc_mix_up_fuse_mma_v3b_kernel<true, true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    m.def("sm89_hc_mix", &sm89_hc_mix, "SM89 fused HyperConnection mix (hc=4, hs=2048, R=256)");
    m.def("sm89_hc_mix_up_fuse", &sm89_hc_mix_up_fuse, "SM89 fused HyperConnection scale+silu+up+fuse");
    m.def("sm89_hc_mix_up_fuse_into", &sm89_hc_mix_up_fuse_into, "SM89 fused HyperConnection scale+silu+up+fuse into prealloc slice");
    m.def("sm89_hc_combine_and_norm", &sm89_hc_combine_and_norm, "SM89 fused HyperConnection combine + GroupedGemmaRMSNorm");
    m.def("sm89_hc_combine_and_norm_v2", &sm89_hc_combine_and_norm_v2, "SM89 Opt-2A pregated & L2-sliceable HC combine + norm");
    m.def("sm89_hc_combine_norm_mix_sliced", &sm89_hc_combine_norm_mix_sliced, "SM89 single-call C++ L2-resident S=2048 fused combine+norm+next_gates+mix");
    m.def("sm89_gdn_recurrent_update", &sm89_gdn_recurrent_update, "SM89 warp-resident GDN recurrent update (K=128, V=128)");
    m.def("sm89_conv1d_qkv_split_prefill", &sm89_gdn_conv_split_v2::sm89_conv1d_qkv_split_prefill, "SM89 Opt-2B fused causal_conv1d + qkv split + qk l2norm + gating");
}
