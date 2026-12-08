#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include <type_traits>

namespace sm89_replayssm_v8 {

static constexpr int MAX_S = 8;
static constexpr int MAX_L = 32;
static constexpr int K = 128;
static constexpr int V = 128;

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ int swz128_bf16(int row, int col8) {
    return (row << 7) | ((col8 ^ (row & 7)) << 3);
}

__device__ __forceinline__ uint4 ldcs_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void stcs_u4(void* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_scan_incl(float v, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        float n = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += n;
    }
    return v;
}

__device__ __forceinline__ int64_t read_idx(const void* ptr, int64_t off, bool is_i64) {
    return is_i64 ? reinterpret_cast<const int64_t*>(ptr)[off]
                  : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[off]);
}

__device__ __forceinline__ float read_bf16_or_f32(const void* ptr, int64_t off, bool is_f32) {
    return is_f32 ? __ldg(reinterpret_cast<const float*>(ptr) + off)
                  : __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(ptr) + off));
}

// ============================================================================
// ReplaySSM v8: ZERO-SMEM-H0 Register-Direct ld.global.cs.v4.u32 Streaming!
//   - Eliminates sH0 from SMEM completely (~10.5 KB total SMEM -> up to 8 CTAs/SM!)
//   - Exact K-bijection (bits [4:3] <-> [2:1]) on sQ/sK/sKhist allows direct 128-bit
//     ld.global.cs.v4.u32 of H0 straight into mma.sync.m16n8k16 A-fragments with
//     ZERO shuffles, ZERO SMEM staging, ZERO cross-warp K-reduction!
//   - Double-buffered 128-bit ld.global.cs.v4.u32 (non-polluting L2 streaming!)
//   - Coalesced 128-bit uint4 loads for d_cache & st.global.cs.v4.u32 for o/d/rv!
//   - Stride-9 padded reductions -> 0% SMEM LD bank conflicts!
// ============================================================================
template <int BV, bool IS_FLUSH, bool STORE_EXACT_RAW, bool STORE_RESIDUAL>
__global__ void __launch_bounds__(128, (BV == 64) ? 6 : 8)
sm89_gdn_replayssm_v8_k(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const void* __restrict__ a,
    const void* __restrict__ b,
    const void* __restrict__ A_log,
    const void* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ o,
    const __nv_bfloat16* __restrict__ h0,
    __nv_bfloat16* __restrict__ d_cache,
    __nv_bfloat16* __restrict__ k_cache,
    float* __restrict__ g_cache,
    __nv_bfloat16* __restrict__ rawv_cache,
    __nv_bfloat16* __restrict__ rawk_cache,
    float* __restrict__ beta_cache,
    const void* __restrict__ query_start_loc,
    const void* __restrict__ ssm_state_indices,
    const void* __restrict__ replay_indices,
    const int32_t* __restrict__ write_pos,
    const int32_t* __restrict__ cache_base,
    const int8_t* __restrict__ is_flush_flags,
    float scale,
    int64_t stride_q_t, int64_t stride_k_t, int64_t stride_v_t,
    int64_t stride_a_t, int64_t stride_b_t, int64_t stride_o_t,
    int64_t stride_state_slot,
    int64_t stride_d_slot, int64_t stride_k_slot, int64_t stride_g_slot,
    int64_t stride_rawv_slot, int64_t stride_rawk_slot, int64_t stride_beta_slot,
    int64_t stride_qsl, int64_t stride_state_indices, int64_t stride_replay_indices,
    int64_t stride_wp, int64_t stride_cb, int64_t stride_fl,
    int H, int HV, int MAX_CACHE_LEN, int null_block_id,
    bool use_qk_l2norm, bool a_f32, bool b_f32, bool alog_f32, bool dtb_f32,
    bool qsl_i64, bool idx_i64, bool ridx_i64
) {
    static_assert(BV == 32 || BV == 64, "BV must be 32 or 64");
    const int i_v  = blockIdx.x;
    const int i_n  = blockIdx.y;
    const int i_hv = blockIdx.z;
    const int i_h  = i_hv / (HV / H);
    const int v0   = i_v * BV;
    const int tid  = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;

    const int64_t bos = read_idx(query_start_loc, i_n * stride_qsl, qsl_i64);
    const int64_t eos = read_idx(query_start_loc, (i_n + 1) * stride_qsl, qsl_i64);
    const int spec_len = static_cast<int>(eos - bos);
    if (spec_len <= 0) return;

    const int64_t state_idx  = read_idx(ssm_state_indices, i_n * stride_state_indices, idx_i64);
    const int64_t replay_idx = read_idx(replay_indices, i_n * stride_replay_indices, ridx_i64);

    if constexpr (IS_FLUSH) {
        if (state_idx <= null_block_id) return;
        if (is_flush_flags[replay_idx * stride_fl] == 0) return;
    } else {
        if (state_idx <= null_block_id) {
            for (int idx = tid; idx < spec_len * BV; idx += 128) {
                int s = idx / BV, vl = idx % BV;
                o[(bos + s) * stride_o_t + i_hv * V + v0 + vl] = __float2bfloat16(0.0f);
            }
            return;
        }
        if (is_flush_flags[replay_idx * stride_fl] != 0) return;
    }

    // V24-7: Separate sKhist & red (only +2 KB SMEM -> still 6 CTAs/SM BV=64, 8 CTAs/SM BV=32!)
    // Eliminates 2 redundant __syncthreads() per Phase-3 iteration (4 -> 2 barriers/iter)!
    __shared__ union {
        struct {
            __align__(128) __nv_bfloat16 sQ[MAX_S * K];      // 2,048 B
            __align__(128) __nv_bfloat16 sK_hi[MAX_S * K];   // 2,048 B
            __align__(128) __nv_bfloat16 sK_res[MAX_S * K];  // 2,048 B
            __align__(128) __nv_bfloat16 sKhist[8 * K];      // 2,048 B
            struct {
                __align__(128) float q[4][8][9];             // 1,152 B
                __align__(128) float k[4][8][9];             // 1,152 B
            } red;
        } pre; // 10,496 B
        struct {
            __align__(128) float s_HQ[BV][9];                // 1,152 B or 2,304 B
            __align__(128) float s_HK[BV][9];                // 1,152 B or 2,304 B
            __align__(128) __nv_bfloat16 s_Dhist[MAX_L][BV]; // 2,048 B or 4,096 B
        } post; // 4,352 B or 8,704 B
        struct {
            __align__(128) __nv_bfloat16 sO[MAX_S][BV];      // 512 B or 1,024 B
            __align__(128) __nv_bfloat16 sD[MAX_S][BV];      // 512 B or 1,024 B
            __align__(128) __nv_bfloat16 sRV[MAX_S][BV];     // 512 B or 1,024 B
        } out_stage; // 1,536 B or 3,072 B
    } u;

    __shared__ float s_beta[MAX_S], s_G[MAX_S], s_expG[MAX_S];            //  96 B
    __shared__ float s_A[MAX_S][9], s_T[MAX_S][9], s_F[MAX_S][9];         // 864 B
    __shared__ __nv_bfloat16 s_scQ[MAX_L][MAX_S];                         // 512 B
    __shared__ __nv_bfloat16 s_scK[MAX_L][MAX_S];                         // 512 B
    __shared__ float s_rdec[MAX_L];                                       // 128 B
    __shared__ float s_tdec;                                              //   4 B

    const int b_write_pos  = write_pos[replay_idx * stride_wp];
    const int b_cache_base = cache_base[replay_idx * stride_cb];
    const int L_mask = MAX_CACHE_LEN - 1;
    const bool has_history = (!IS_FLUSH) && (b_write_pos > 0);
    const bool write_k = (i_v == 0) && (i_hv == i_h * (HV / H));

    const int gid = lane >> 2, tid_g = lane & 3;
    const int a_r = lane & 15, a_c8 = lane >> 4;
    const int b_r = lane & 7,  b_c8 = (lane >> 3) & 1;
    const int a_r_safe = a_r & 7;

    // Issue FIRST k32 block of H0 into flight EARLY (overlaps behind Phase 1-3!)
    // For BV=64: 4 warps = 4 V-tiles of 16 rows each (warp_id * 16). Each warp handles ALL K=128!
    // For BV=32: 2 V-tiles (v_half = warp_id>>1) x 2 K-halves (k_half = warp_id&1, k32 = k_half*2 + {0,1})!
    const __nv_bfloat16* h_warp_r0;
    const __nv_bfloat16* h_warp_r8;
    if constexpr (BV == 64) {
        h_warp_r0 = h0 + state_idx * stride_state_slot + (i_hv * V + v0 + warp_id * 16 + gid) * K + tid_g * 8;
        h_warp_r8 = h_warp_r0 + 8 * K;
    } else {
        const int v_half = warp_id >> 1, k_half = warp_id & 1;
        h_warp_r0 = h0 + state_idx * stride_state_slot + (i_hv * V + v0 + v_half * 16 + gid) * K + k_half * 64 + tid_g * 8;
        h_warp_r8 = h_warp_r0 + 8 * K;
    }
    // Kick off first 256-bit of H0 per thread RIGHT NOW (hardware hides DRAM latency behind Phase 1-3!)
    uint4 h0_0 = ldcs_u4(h_warp_r0 + 0);
    uint4 h8_0 = ldcs_u4(h_warp_r8 + 0);
    uint4 h0_1 = ldcs_u4(h_warp_r0 + 32);
    uint4 h8_1 = ldcs_u4(h_warp_r8 + 32);

    if (warp_id == 0) {
        float g_v = 0.0f;
        if (lane < spec_len) {
            float A_log_val   = read_bf16_or_f32(A_log, i_hv, alog_f32);
            float dt_bias_val = read_bf16_or_f32(dt_bias, i_hv, dtb_f32);
            float a_s = read_bf16_or_f32(a, (bos + lane) * stride_a_t + i_hv, a_f32);
            float b_s = read_bf16_or_f32(b, (bos + lane) * stride_b_t + i_hv, b_f32);
            float x = a_s + dt_bias_val;
            float sp = (x <= 20.0f) ? logf(1.0f + expf(x)) : x;
            g_v = -expf(A_log_val) * sp;
            s_beta[lane] = 1.0f / (1.0f + expf(-b_s));
        } else if (lane < MAX_S) {
            s_beta[lane] = 0.0f;
        }
        float G_v = warp_scan_incl(g_v, lane);
        if (lane < MAX_S) {
            s_G[lane] = G_v;
            s_expG[lane] = (lane < spec_len) ? expf(G_v) : 0.0f;
        }
    }
    if constexpr (!IS_FLUSH) {
        if (warp_id == 1 && has_history) {
            float gv = (lane < b_write_pos)
                ? __ldg(g_cache + replay_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + ((b_cache_base + lane) & L_mask))
                : 0.0f;
            float pref = warp_scan_incl(gv, lane);
            float g_tot = __shfl_sync(0xffffffffu, pref, 31);
            if (lane < b_write_pos) s_rdec[lane] = expf(g_tot - pref);
            if (lane == 0) s_tdec = expf(g_tot);
        }
    }

    // Phase 1: Q/K L2 norm with EXACT K-bijection (bits [4:3] <-> [2:1]) into sQ/sK_hi/sK_res!
    // V24-7: lane>=16 writes odd c8 first, even c8 second -> ALL 32 threads hit 32 distinct banks (0% BC_ST)!
    {
        const int k4 = lane * 4;
        const int k32 = lane >> 3;           // 0..3
        const int blk8 = (lane >> 1) & 3;    // 0..3
        const int pair_lo = (lane & 1) * 2;  // 0 or 2
        const int c8_p0 = (k32 << 2) | pair_lo;
        const int c8_p1 = c8_p0 | 1;
        const int sub_off = blk8 << 1;       // 0, 2, 4, 6
        const bool hi_half = (lane >= 16);
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int s = warp_id + pass * 4;
            int off0 = swz128_bf16(s, c8_p0) + sub_off;
            int off1 = swz128_bf16(s, c8_p1) + sub_off;
            int offA = hi_half ? off1 : off0;
            int offB = hi_half ? off0 : off1;
            if (s < spec_len) {
                uint2 qr = __ldg(reinterpret_cast<const uint2*>(q + (bos + s) * stride_q_t + i_h * K + k4));
                uint2 kr = __ldg(reinterpret_cast<const uint2*>(k + (bos + s) * stride_k_t + i_h * K + k4));
                const __nv_bfloat162* qbp = reinterpret_cast<const __nv_bfloat162*>(&qr);
                const __nv_bfloat162* kbp = reinterpret_cast<const __nv_bfloat162*>(&kr);
                float2 q0 = __bfloat1622float2(qbp[0]), q1 = __bfloat1622float2(qbp[1]);
                float2 k0 = __bfloat1622float2(kbp[0]), k1 = __bfloat1622float2(kbp[1]);
                float q_rn = 1.0f, k_rn = 1.0f;
                if (use_qk_l2norm) {
                    q_rn = 1.0f / sqrtf(warp_sum_f32(q0.x*q0.x + q0.y*q0.y + q1.x*q1.x + q1.y*q1.y) + 1e-6f);
                    k_rn = 1.0f / sqrtf(warp_sum_f32(k0.x*k0.x + k0.y*k0.y + k1.x*k1.x + k1.y*k1.y) + 1e-6f);
                }
                float qs = q_rn * scale;
                __nv_bfloat162 qbf0 = __floats2bfloat162_rn(q0.x*qs, q0.y*qs);
                __nv_bfloat162 qbf1 = __floats2bfloat162_rn(q1.x*qs, q1.y*qs);
                float kp0x = k0.x*k_rn, kp0y = k0.y*k_rn, kp1x = k1.x*k_rn, kp1y = k1.y*k_rn;
                __nv_bfloat162 khi0 = __floats2bfloat162_rn(kp0x, kp0y);
                __nv_bfloat162 khi1 = __floats2bfloat162_rn(kp1x, kp1y);
                *reinterpret_cast<__nv_bfloat162*>(&u.pre.sQ[offA])    = hi_half ? qbf1 : qbf0;
                *reinterpret_cast<__nv_bfloat162*>(&u.pre.sQ[offB])    = hi_half ? qbf0 : qbf1;
                *reinterpret_cast<__nv_bfloat162*>(&u.pre.sK_hi[offA]) = hi_half ? khi1 : khi0;
                *reinterpret_cast<__nv_bfloat162*>(&u.pre.sK_hi[offB]) = hi_half ? khi0 : khi1;

                __nv_bfloat162 kres0, kres1;
                if constexpr (STORE_RESIDUAL) {
                    float2 h0f = __bfloat1622float2(khi0), h1f = __bfloat1622float2(khi1);
                    kres0 = __floats2bfloat162_rn(kp0x - h0f.x, kp0y - h0f.y);
                    kres1 = __floats2bfloat162_rn(kp1x - h1f.x, kp1y - h1f.y);
                    *reinterpret_cast<__nv_bfloat162*>(&u.pre.sK_res[offA]) = hi_half ? kres1 : kres0;
                    *reinterpret_cast<__nv_bfloat162*>(&u.pre.sK_res[offB]) = hi_half ? kres0 : kres1;
                }
                if (write_k && (b_write_pos + s < MAX_CACHE_LEN)) {
                    int phys = (b_cache_base + b_write_pos + s) & L_mask;
                    __nv_bfloat162 khi_arr[2] = {khi0, khi1};
                    *reinterpret_cast<uint2*>(k_cache + replay_idx * stride_k_slot + (i_h * MAX_CACHE_LEN + phys) * K + k4) =
                        *reinterpret_cast<const uint2*>(khi_arr);
                    if constexpr (STORE_EXACT_RAW) {
                        *reinterpret_cast<uint2*>(rawk_cache + replay_idx * stride_rawk_slot + (i_h * MAX_CACHE_LEN + phys) * K + k4) = kr;
                    } else if constexpr (STORE_RESIDUAL) {
                        __nv_bfloat162 kres_arr[2] = {kres0, kres1};
                        *reinterpret_cast<uint2*>(rawk_cache + replay_idx * stride_rawk_slot + (i_h * MAX_CACHE_LEN + phys) * K + k4) =
                            *reinterpret_cast<const uint2*>(kres_arr);
                    }
                }
            } else {
                uint32_t z = 0u;
                *reinterpret_cast<uint32_t*>(&u.pre.sQ[offA])    = z;
                *reinterpret_cast<uint32_t*>(&u.pre.sQ[offB])    = z;
                *reinterpret_cast<uint32_t*>(&u.pre.sK_hi[offA]) = z;
                *reinterpret_cast<uint32_t*>(&u.pre.sK_hi[offB]) = z;
                if constexpr (STORE_RESIDUAL) {
                    *reinterpret_cast<uint32_t*>(&u.pre.sK_res[offA]) = z;
                    *reinterpret_cast<uint32_t*>(&u.pre.sK_res[offB]) = z;
                }
            }
        }
    }
    __syncthreads();

    // Phase 2: ALL-TC kk_mat & kq_mat + A_inv (exact under K-bijection!)
    {
        float dkk0=0.f, dkk1=0.f, dkk2=0.f, dkk3=0.f;
        float dkq0=0.f, dkq1=0.f, dkq2=0.f, dkq3=0.f;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int kc8 = warp_id * 4 + ks * 2;
            uint32_t a0, a1, a2, a3, bk0, bk1, bq0, bq1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32(&u.pre.sK_hi[swz128_bf16(a_r_safe, kc8 + a_c8)])));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(bk0), "=r"(bk1) : "r"(smem_u32(&u.pre.sK_hi[swz128_bf16(b_r, kc8 + b_c8)])));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(bq0), "=r"(bq1) : "r"(smem_u32(&u.pre.sQ[swz128_bf16(b_r, kc8 + b_c8)])));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(dkk0), "+f"(dkk1), "+f"(dkk2), "+f"(dkk3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bk0), "r"(bk1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(dkq0), "+f"(dkq1), "+f"(dkq2), "+f"(dkq3)
                         : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bq0), "r"(bq1));
            if constexpr (STORE_RESIDUAL) {
                uint32_t ar0, ar1, ar2, ar3, br0, br1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(ar0), "=r"(ar1), "=r"(ar2), "=r"(ar3)
                             : "r"(smem_u32(&u.pre.sK_res[swz128_bf16(a_r_safe, kc8 + a_c8)])));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(br0), "=r"(br1) : "r"(smem_u32(&u.pre.sK_res[swz128_bf16(b_r, kc8 + b_c8)])));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(dkk0), "+f"(dkk1), "+f"(dkk2), "+f"(dkk3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(br0), "r"(br1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(dkk0), "+f"(dkk1), "+f"(dkk2), "+f"(dkk3) : "r"(ar0), "r"(ar1), "r"(ar2), "r"(ar3), "r"(bk0), "r"(bk1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(dkk0), "+f"(dkk1), "+f"(dkk2), "+f"(dkk3) : "r"(ar0), "r"(ar1), "r"(ar2), "r"(ar3), "r"(br0), "r"(br1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(dkq0), "+f"(dkq1), "+f"(dkq2), "+f"(dkq3) : "r"(ar0), "r"(ar1), "r"(ar2), "r"(ar3), "r"(bq0), "r"(bq1));
            }
        }
        u.pre.red.k[warp_id][gid][tid_g * 2 + 0] = dkk0;
        u.pre.red.k[warp_id][gid][tid_g * 2 + 1] = dkk1;
        u.pre.red.q[warp_id][gid][tid_g * 2 + 0] = dkq0;
        u.pre.red.q[warp_id][gid][tid_g * 2 + 1] = dkq1;
    }
    __syncthreads();

    if (tid < 64) {
        int i = tid >> 3, j = tid & 7;
        float kk = u.pre.red.k[0][i][j] + u.pre.red.k[1][i][j]
                 + u.pre.red.k[2][i][j] + u.pre.red.k[3][i][j];
        float kq = u.pre.red.q[0][i][j] + u.pre.red.q[1][i][j]
                 + u.pre.red.q[2][i][j] + u.pre.red.q[3][i][j];
        bool vld = (i < spec_len) && (j < spec_len);
        float aij = (vld && i > j) ? (s_beta[i] * expf(s_G[i] - s_G[j]) * kk) : 0.0f;
        s_A[i][j] = aij;
        s_T[i][j] = -aij;
        s_F[i][j] = (vld && i <= j) ? (expf(s_G[j] - s_G[i]) * kq) : 0.0f;
    }
    __syncthreads();

    if (warp_id == 0) {
        for (int ii = 2; ii < spec_len; ++ii) {
            if (lane < ii) {
                float r = -s_A[ii][lane];
                for (int m = lane + 1; m < ii; ++m) r = fmaf(-s_A[ii][m], s_T[m][lane], r);
                s_T[ii][lane] = r;
            }
            __syncwarp();
        }
        if (lane < MAX_S) s_T[lane][lane] += 1.0f;
    }

    // Phase 3: History scores_q & scores_k (with SAME K-bijection!)
    // V24-7: 0% BC_ST + only 2 barriers/iter (down from 4!) since sKhist & red no longer alias!
    if constexpr (!IS_FLUSH) {
        if (has_history) {
            const int k4 = lane * 4;
            const int k32 = lane >> 3, blk8 = (lane >> 1) & 3, pair_lo = (lane & 1) * 2;
            const int c8_p0 = (k32 << 2) | pair_lo, c8_p1 = c8_p0 | 1, sub_off = blk8 << 1;
            const bool hi_half = (lane >= 16);
            for (int c_base = 0; c_base < b_write_pos; c_base += 8) {
#pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    int lr = warp_id + pass * 4;
                    int gc_load = c_base + lr;
                    uint2 val = {0u, 0u};
                    if (gc_load < b_write_pos) {
                        int phys = (b_cache_base + gc_load) & L_mask;
                        val = __ldg(reinterpret_cast<const uint2*>(
                            k_cache + replay_idx * stride_k_slot + (i_h * MAX_CACHE_LEN + phys) * K + k4));
                    }
                    int off0 = swz128_bf16(lr, c8_p0) + sub_off;
                    int off1 = swz128_bf16(lr, c8_p1) + sub_off;
                    *reinterpret_cast<uint32_t*>(&u.pre.sKhist[hi_half ? off1 : off0]) = hi_half ? val.y : val.x;
                    *reinterpret_cast<uint32_t*>(&u.pre.sKhist[hi_half ? off0 : off1]) = hi_half ? val.x : val.y;
                }
                __syncthreads();

                float sq0=0.f, sq1=0.f, sq2=0.f, sq3=0.f;
                float sk0=0.f, sk1=0.f, sk2=0.f, sk3=0.f;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int kc8 = warp_id * 4 + ks * 2;
                    uint32_t a0, a1, a2, a3, bq0, bq1, bk0, bk1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                                 : "r"(smem_u32(&u.pre.sKhist[swz128_bf16(a_r_safe, kc8 + a_c8)])));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(bq0), "=r"(bq1) : "r"(smem_u32(&u.pre.sQ[swz128_bf16(b_r, kc8 + b_c8)])));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(bk0), "=r"(bk1) : "r"(smem_u32(&u.pre.sK_hi[swz128_bf16(b_r, kc8 + b_c8)])));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                 : "+f"(sq0), "+f"(sq1), "+f"(sq2), "+f"(sq3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bq0), "r"(bq1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                 : "+f"(sk0), "+f"(sk1), "+f"(sk2), "+f"(sk3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bk0), "r"(bk1));
                }
                u.pre.red.q[warp_id][gid][tid_g * 2 + 0] = sq0;
                u.pre.red.q[warp_id][gid][tid_g * 2 + 1] = sq1;
                u.pre.red.k[warp_id][gid][tid_g * 2 + 0] = sk0;
                u.pre.red.k[warp_id][gid][tid_g * 2 + 1] = sk1;
                __syncthreads();
                if (tid < 64) {
                    int lr = tid >> 3, ls = tid & 7, gc = c_base + lr;
                    if (gc < b_write_pos) {
                        float qv = u.pre.red.q[0][lr][ls] + u.pre.red.q[1][lr][ls]
                                 + u.pre.red.q[2][lr][ls] + u.pre.red.q[3][lr][ls];
                        float kv = u.pre.red.k[0][lr][ls] + u.pre.red.k[1][lr][ls]
                                 + u.pre.red.k[2][lr][ls] + u.pre.red.k[3][lr][ls];
                        s_scQ[gc][ls] = __float2bfloat16_rn(qv);
                        s_scK[gc][ls] = __float2bfloat16_rn(kv);
                    }
                }
            }
        }
    }

    // Phase 4: ZERO-SMEM REGISTER-DIRECT H0 @ Q^T & K^T!
    // h0_0, h8_0, h0_1, h8_1 were ALREADY issued at kernel entry!
    float dq0=0.f, dq1=0.f, dq2=0.f, dq3=0.f;
    float dk0=0.f, dk1=0.f, dk2=0.f, dk3=0.f;

    auto mma_k32 = [&](int kc8_base, const uint4& r0v, const uint4& r8v) {
        // Pass 0: r0v.x/r8v.x/r0v.y/r8v.y
        {
            uint32_t bq0, bq1, bk0, bk1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(bq0), "=r"(bq1) : "r"(smem_u32(&u.pre.sQ[swz128_bf16(b_r, kc8_base + b_c8)])));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(bk0), "=r"(bk1) : "r"(smem_u32(&u.pre.sK_hi[swz128_bf16(b_r, kc8_base + b_c8)])));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(dq0), "+f"(dq1), "+f"(dq2), "+f"(dq3)
                         : "r"(r0v.x), "r"(r8v.x), "r"(r0v.y), "r"(r8v.y), "r"(bq0), "r"(bq1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(dk0), "+f"(dk1), "+f"(dk2), "+f"(dk3)
                         : "r"(r0v.x), "r"(r8v.x), "r"(r0v.y), "r"(r8v.y), "r"(bk0), "r"(bk1));
            if constexpr (STORE_RESIDUAL) {
                uint32_t br0, br1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(br0), "=r"(br1) : "r"(smem_u32(&u.pre.sK_res[swz128_bf16(b_r, kc8_base + b_c8)])));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(dk0), "+f"(dk1), "+f"(dk2), "+f"(dk3)
                             : "r"(r0v.x), "r"(r8v.x), "r"(r0v.y), "r"(r8v.y), "r"(br0), "r"(br1));
            }
        }
        // Pass 1: r0v.z/r8v.z/r0v.w/r8v.w
        {
            uint32_t bq0, bq1, bk0, bk1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(bq0), "=r"(bq1) : "r"(smem_u32(&u.pre.sQ[swz128_bf16(b_r, kc8_base + 2 + b_c8)])));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(bk0), "=r"(bk1) : "r"(smem_u32(&u.pre.sK_hi[swz128_bf16(b_r, kc8_base + 2 + b_c8)])));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(dq0), "+f"(dq1), "+f"(dq2), "+f"(dq3)
                         : "r"(r0v.z), "r"(r8v.z), "r"(r0v.w), "r"(r8v.w), "r"(bq0), "r"(bq1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(dk0), "+f"(dk1), "+f"(dk2), "+f"(dk3)
                         : "r"(r0v.z), "r"(r8v.z), "r"(r0v.w), "r"(r8v.w), "r"(bk0), "r"(bk1));
            if constexpr (STORE_RESIDUAL) {
                uint32_t br0, br1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(br0), "=r"(br1) : "r"(smem_u32(&u.pre.sK_res[swz128_bf16(b_r, kc8_base + 2 + b_c8)])));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(dk0), "+f"(dk1), "+f"(dk2), "+f"(dk3)
                             : "r"(r0v.z), "r"(r8v.z), "r"(r0v.w), "r"(r8v.w), "r"(br0), "r"(br1));
            }
        }
    };

    if constexpr (BV == 64) {
        // Issue remaining half of H0 BEFORE running MMA on first half!
        uint4 h0_2 = ldcs_u4(h_warp_r0 + 64);
        uint4 h8_2 = ldcs_u4(h_warp_r8 + 64);
        uint4 h0_3 = ldcs_u4(h_warp_r0 + 96);
        uint4 h8_3 = ldcs_u4(h_warp_r8 + 96);
        mma_k32(0,  h0_0, h8_0);
        mma_k32(4,  h0_1, h8_1);
        mma_k32(8,  h0_2, h8_2);
        mma_k32(12, h0_3, h8_3);
    } else {
        const int k_half = warp_id & 1;
        mma_k32(k_half * 8 + 0, h0_0, h8_0);
        mma_k32(k_half * 8 + 4, h0_1, h8_1);
    }

    // u.pre is now DEAD! Reuse u.post for s_HQ, s_HK, s_Dhist!
    __syncthreads();

    if constexpr (BV == 64) {
        // ZERO cross-warp K-reduction needed! Every warp writes its COMPLETE 16 V-rows!
        const int rb = warp_id * 16 + gid;
        u.post.s_HQ[rb][tid_g * 2 + 0]     = dq0;
        u.post.s_HQ[rb][tid_g * 2 + 1]     = dq1;
        u.post.s_HQ[rb + 8][tid_g * 2 + 0] = dq2;
        u.post.s_HQ[rb + 8][tid_g * 2 + 1] = dq3;
        u.post.s_HK[rb][tid_g * 2 + 0]     = dk0;
        u.post.s_HK[rb][tid_g * 2 + 1]     = dk1;
        u.post.s_HK[rb + 8][tid_g * 2 + 0] = dk2;
        u.post.s_HK[rb + 8][tid_g * 2 + 1] = dk3;
    } else {
        const int v_half = warp_id >> 1, k_half = warp_id & 1;
        const int rb = v_half * 16 + gid;
        if (k_half == 0) {
            u.post.s_HQ[rb][tid_g * 2 + 0]     = dq0;
            u.post.s_HQ[rb][tid_g * 2 + 1]     = dq1;
            u.post.s_HQ[rb + 8][tid_g * 2 + 0] = dq2;
            u.post.s_HQ[rb + 8][tid_g * 2 + 1] = dq3;
            u.post.s_HK[rb][tid_g * 2 + 0]     = dk0;
            u.post.s_HK[rb][tid_g * 2 + 1]     = dk1;
            u.post.s_HK[rb + 8][tid_g * 2 + 0] = dk2;
            u.post.s_HK[rb + 8][tid_g * 2 + 1] = dk3;
        }
        __syncthreads();
        if (k_half == 1) {
            u.post.s_HQ[rb][tid_g * 2 + 0]     += dq0;
            u.post.s_HQ[rb][tid_g * 2 + 1]     += dq1;
            u.post.s_HQ[rb + 8][tid_g * 2 + 0] += dq2;
            u.post.s_HQ[rb + 8][tid_g * 2 + 1] += dq3;
            u.post.s_HK[rb][tid_g * 2 + 0]     += dk0;
            u.post.s_HK[rb][tid_g * 2 + 1]     += dk1;
            u.post.s_HK[rb + 8][tid_g * 2 + 0] += dk2;
            u.post.s_HK[rb + 8][tid_g * 2 + 1] += dk3;
        }
    }

    // Coalesced 128-bit uint4 (8 BF16s) load of d_cache history!
    if constexpr (!IS_FLUSH) {
        if (has_history) {
            constexpr int VEC8 = BV / 8; // 4 for BV=32, 8 for BV=64
            for (int idx = tid; idx < b_write_pos * VEC8; idx += 128) {
                int c = idx / VEC8, v8 = (idx & (VEC8 - 1)) * 8;
                int phys = (b_cache_base + c) & L_mask;
                uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                    d_cache + replay_idx * stride_d_slot + (i_hv * MAX_CACHE_LEN + phys) * V + v0 + v8));
                float rdec = s_rdec[c];
                const __nv_bfloat162* src2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                uint4 out4;
                __nv_bfloat162* dst2 = reinterpret_cast<__nv_bfloat162*>(&out4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 f = __bfloat1622float2(src2[j]);
                    dst2[j] = __floats2bfloat162_rn(f.x * rdec, f.y * rdec);
                }
                *reinterpret_cast<uint4*>(&u.post.s_Dhist[c][v8]) = out4;
            }
        }
    }
    __syncthreads();

    // Phase 5a: 4-warp parallel history accumulation
    if constexpr (!IS_FLUSH) {
        if (has_history) {
            const float tdec = s_tdec;
            if constexpr (BV == 32) {
                const int vl = lane, s0 = warp_id * 2;
                float aq0 = 0.f, ak0 = 0.f, aq1 = 0.f, ak1 = 0.f;
                for (int c = 0; c < b_write_pos; ++c) {
                    float dh = __bfloat162float(u.post.s_Dhist[c][vl]);
                    aq0 = fmaf(dh, __bfloat162float(s_scQ[c][s0]), aq0);
                    ak0 = fmaf(dh, __bfloat162float(s_scK[c][s0]), ak0);
                    if (s0 + 1 < spec_len) {
                        aq1 = fmaf(dh, __bfloat162float(s_scQ[c][s0 + 1]), aq1);
                        ak1 = fmaf(dh, __bfloat162float(s_scK[c][s0 + 1]), ak1);
                    }
                }
                if (s0 < spec_len) {
                    u.post.s_HQ[vl][s0] = fmaf(tdec, u.post.s_HQ[vl][s0], aq0);
                    u.post.s_HK[vl][s0] = fmaf(tdec, u.post.s_HK[vl][s0], ak0);
                }
                if (s0 + 1 < spec_len) {
                    u.post.s_HQ[vl][s0 + 1] = fmaf(tdec, u.post.s_HQ[vl][s0 + 1], aq1);
                    u.post.s_HK[vl][s0 + 1] = fmaf(tdec, u.post.s_HK[vl][s0 + 1], ak1);
                }
            } else {
                const int v_half = warp_id >> 1, k_half = warp_id & 1;
                const int vl = v_half * 32 + lane, sb = k_half * 4;
                float aq[4] = {0.f, 0.f, 0.f, 0.f};
                float ak[4] = {0.f, 0.f, 0.f, 0.f};
                for (int c = 0; c < b_write_pos; ++c) {
                    float dh = __bfloat162float(u.post.s_Dhist[c][vl]);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        aq[i] = fmaf(dh, __bfloat162float(s_scQ[c][sb + i]), aq[i]);
                        ak[i] = fmaf(dh, __bfloat162float(s_scK[c][sb + i]), ak[i]);
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (sb + i < spec_len) {
                        u.post.s_HQ[vl][sb + i] = fmaf(tdec, u.post.s_HQ[vl][sb + i], aq[i]);
                        u.post.s_HK[vl][sb + i] = fmaf(tdec, u.post.s_HK[vl][sb + i], ak[i]);
                    }
                }
            }
            __syncthreads();
        }
    }

    // Phase 5b: Register-only UT-transform -> stage to SMEM -> 128-bit coalesced st.global.cs.v4.u32!
    __nv_bfloat16 o_reg[8], d_reg[8], rv_reg[8];
    if (tid < BV) {
        const int vl = tid;
        float hq[8], R[8], Dsp[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            hq[s] = u.post.s_HQ[vl][s];
            float kv = u.post.s_HK[vl][s];
            float vv = (s < spec_len) ? __bfloat162float(__ldg(v + (bos + s) * stride_v_t + i_hv * V + v0 + vl)) : 0.f;
            R[s] = s_beta[s] * (vv - s_expG[s] * kv);
            if constexpr (STORE_EXACT_RAW) rv_reg[s] = __float2bfloat16_rn(vv);
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            float acc = 0.f;
#pragma unroll
            for (int j = 0; j <= s; ++j) acc = fmaf(R[j], s_T[s][j], acc);
            Dsp[s] = acc;
            __nv_bfloat16 d_hi = __float2bfloat16_rn(acc);
            d_reg[s] = d_hi;
            if constexpr (STORE_RESIDUAL) rv_reg[s] = __float2bfloat16_rn(acc - __bfloat162float(d_hi));
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            float df = 0.f;
#pragma unroll
            for (int j = 0; j <= s; ++j) df = fmaf(Dsp[j], s_F[j][s], df);
            o_reg[s] = __float2bfloat16_rn(fmaf(s_expG[s], hq[s], df));
        }
    }
    __syncthreads(); // u.post is now DEAD -> reuse as u.out_stage!
    if (tid < BV) {
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            u.out_stage.sO[s][tid] = o_reg[s];
            u.out_stage.sD[s][tid] = d_reg[s];
            if constexpr (STORE_EXACT_RAW || STORE_RESIDUAL) u.out_stage.sRV[s][tid] = rv_reg[s];
        }
    }
    __syncthreads();

    // 100% coalesced 128-bit (8 BF16) streaming stores -> ZERO L2 RFO!
    constexpr int VEC8 = BV / 8; // 8 for BV=64 (128B full line!), 4 for BV=32 (64B)
    for (int idx = tid; idx < spec_len * VEC8; idx += 128) {
        int s = idx / VEC8, v8 = (idx & (VEC8 - 1)) * 8;
        stcs_u4(o + (bos + s) * stride_o_t + i_hv * V + v0 + v8,
                *reinterpret_cast<const uint4*>(&u.out_stage.sO[s][v8]));
        if (b_write_pos + s < MAX_CACHE_LEN) {
            int phys = (b_cache_base + b_write_pos + s) & L_mask;
            stcs_u4(d_cache + replay_idx * stride_d_slot + (i_hv * MAX_CACHE_LEN + phys) * V + v0 + v8,
                    *reinterpret_cast<const uint4*>(&u.out_stage.sD[s][v8]));
            if constexpr (STORE_EXACT_RAW || STORE_RESIDUAL) {
                stcs_u4(rawv_cache + replay_idx * stride_rawv_slot + (i_hv * MAX_CACHE_LEN + phys) * V + v0 + v8,
                        *reinterpret_cast<const uint4*>(&u.out_stage.sRV[s][v8]));
            }
        }
    }

    if (i_v == 0 && tid < spec_len && (b_write_pos + tid < MAX_CACHE_LEN)) {
        int phys = (b_cache_base + b_write_pos + tid) & L_mask;
        g_cache[replay_idx * stride_g_slot + i_hv * MAX_CACHE_LEN + phys] = s_G[tid] - (tid > 0 ? s_G[tid - 1] : 0.0f);
        if constexpr (STORE_EXACT_RAW) {
            beta_cache[replay_idx * stride_beta_slot + i_hv * MAX_CACHE_LEN + phys] = s_beta[tid];
        }
    }
}

void gdn_replayssm_spec_circular_bf16(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor a, torch::Tensor b,
    torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor out, torch::Tensor h0,
    torch::Tensor d_cache, torch::Tensor k_cache, torch::Tensor g_cache,
    torch::Tensor rawv_buf, torch::Tensor rawk_buf, torch::Tensor beta_buf,
    torch::Tensor query_start_loc, torch::Tensor ssm_state_indices, torch::Tensor replay_indices,
    torch::Tensor write_pos, torch::Tensor cache_base, torch::Tensor is_flush,
    double scale, int max_cache_len,
    bool use_qk_l2norm, bool is_flush_kernel,
    bool store_exact_raw, bool store_residual, int null_block_id, int force_bv
) {
    const int HV = h0.size(1), H = k.size(1), B = query_start_loc.size(0) - 1;
    if (B == 0) return;

    const bool a_f32 = (a.scalar_type() == torch::kFloat32);
    const bool b_f32 = (b.scalar_type() == torch::kFloat32);
    const bool alog_f32 = (A_log.scalar_type() == torch::kFloat32);
    const bool dtb_f32  = (dt_bias.scalar_type() == torch::kFloat32);
    const bool qsl_i64  = (query_start_loc.scalar_type() == torch::kInt64);
    const bool idx_i64  = (ssm_state_indices.scalar_type() == torch::kInt64);
    const bool ridx_i64 = (replay_indices.scalar_type() == torch::kInt64);

    auto stream = at::cuda::getCurrentCUDAStream();
    int bv = (force_bv == 32 || force_bv == 64) ? force_bv : 64;

    auto launch = [&](auto bv_tag, auto flush_tag, auto raw_tag, auto res_tag) {
        constexpr int BV_C   = decltype(bv_tag)::value;
        constexpr bool FLUSH = decltype(flush_tag)::value;
        constexpr bool RAW   = decltype(raw_tag)::value;
        constexpr bool RES   = decltype(res_tag)::value;
        dim3 grid(V / BV_C, B, HV);
        sm89_gdn_replayssm_v8_k<BV_C, FLUSH, RAW, RES><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(v.data_ptr()),
            a.data_ptr(), b.data_ptr(),
            A_log.data_ptr(), dt_bias.data_ptr(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(h0.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(d_cache.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(k_cache.data_ptr()),
            g_cache.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(rawv_buf.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(rawk_buf.data_ptr()),
            beta_buf.data_ptr<float>(),
            query_start_loc.data_ptr(), ssm_state_indices.data_ptr(), replay_indices.data_ptr(),
            write_pos.data_ptr<int32_t>(), cache_base.data_ptr<int32_t>(), is_flush.data_ptr<int8_t>(),
            static_cast<float>(scale),
            q.stride(0), k.stride(0), v.stride(0),
            a.stride(0), b.stride(0), out.stride(0),
            h0.stride(0), d_cache.stride(0), k_cache.stride(0), g_cache.stride(0),
            rawv_buf.stride(0), rawk_buf.stride(0), beta_buf.stride(0),
            query_start_loc.stride(0), ssm_state_indices.stride(0), replay_indices.stride(0),
            write_pos.stride(0), cache_base.stride(0), is_flush.stride(0),
            H, HV, max_cache_len, null_block_id,
            use_qk_l2norm, a_f32, b_f32, alog_f32, dtb_f32, qsl_i64, idx_i64, ridx_i64
        );
    };
    auto dm = [&](auto bv_tag, auto ft) {
        if (store_exact_raw)     launch(bv_tag, ft, std::true_type{},  std::false_type{});
        else if (store_residual) launch(bv_tag, ft, std::false_type{}, std::true_type{});
        else                     launch(bv_tag, ft, std::false_type{}, std::false_type{});
    };
    if (bv == 32) {
        if (is_flush_kernel) dm(std::integral_constant<int, 32>{}, std::true_type{});
        else                 dm(std::integral_constant<int, 32>{}, std::false_type{});
    } else {
        if (is_flush_kernel) dm(std::integral_constant<int, 64>{}, std::true_type{});
        else                 dm(std::integral_constant<int, 64>{}, std::false_type{});
    }
}

} // namespace sm89_replayssm_v8


namespace sm89_replayssm_commit {

struct ActiveCommitRow {
    int64_t state_idx;
    int64_t replay_idx;
    int64_t track_idx;
    int32_t n_history;
    int32_t base;
    int32_t track_len;
    int8_t  fold_active;
    int8_t  has_track;
};

struct CommitScratch {
    int32_t n_active;
    int32_t pad[3];
    ActiveCommitRow rows[1024];
};

static CommitScratch* g_commit_scratch = nullptr;
static CommitScratch* get_scratch() {
    if (!g_commit_scratch) cudaMalloc(&g_commit_scratch, sizeof(CommitScratch));
    return g_commit_scratch;
}

__device__ __forceinline__ int64_t load_idx(const void* ptr, int64_t off, bool is_i64) {
    return is_i64 ? reinterpret_cast<const int64_t*>(ptr)[off]
                  : static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[off]);
}
__device__ __forceinline__ uint4 ld_cs_v4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}
__device__ __forceinline__ void st_cs_v4(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, const void* smem) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__global__ void commit_prescan_and_finish_k(
    CommitScratch* __restrict__ scratch,
    const void* __restrict__ ssm_state_indices,
    const void* __restrict__ replay_indices,
    int32_t* __restrict__ write_pos,
    int32_t* __restrict__ cache_base,
    int8_t* __restrict__ is_flush,
    const void* __restrict__ accept_lens,
    const void* __restrict__ mamba_track_indices,
    const void* __restrict__ mamba_steps_to_track,
    int B, int max_cache_len, int null_block_id,
    bool has_track_arg,
    int64_t stride_idx, int64_t stride_ridx, int64_t stride_acc,
    int64_t stride_track, int64_t stride_steps,
    int64_t stride_wp, int64_t stride_cb, int64_t stride_fl,
    bool idx_i64, bool ridx_i64, bool acc_i64, bool trk_i64, bool stp_i64
) {
    if (threadIdx.x != 0) return;
    int cnt = 0;
    const int mask_l = max_cache_len - 1;
    for (int i = 0; i < B; ++i) {
        int64_t sidx = load_idx(ssm_state_indices, i * stride_idx, idx_i64);
        if (sidx <= static_cast<int64_t>(null_block_id)) continue;
        int64_t ridx = load_idx(replay_indices, i * stride_ridx, ridx_i64);

        int32_t n_hist = write_pos[ridx * stride_wp];
        int32_t cb     = cache_base[ridx * stride_cb];
        int8_t  fl     = is_flush[ridx * stride_fl];
        bool fold_active = (fl != 0);

        int64_t tidx = null_block_id;
        int32_t trk_len = 0;
        bool has_track = false;
        if (has_track_arg) {
            tidx = load_idx(mamba_track_indices, i * stride_track, trk_i64);
            int32_t tstep = static_cast<int32_t>(load_idx(mamba_steps_to_track, i * stride_steps, stp_i64));
            if (tidx > static_cast<int64_t>(null_block_id) && tstep >= 0) {
                int32_t n_acc = static_cast<int32_t>(load_idx(accept_lens, i * stride_acc, acc_i64));
                trk_len = n_hist - n_acc + tstep + 1;
                has_track = true;
            }
        }

        if (fold_active || has_track) {
            if (cnt < 1024) {
                ActiveCommitRow& row = scratch->rows[cnt++];
                row.state_idx   = sidx;
                row.replay_idx  = ridx;
                row.track_idx   = tidx;
                row.n_history   = n_hist;
                row.base        = cb;
                row.track_len   = trk_len;
                row.fold_active = fold_active ? 1 : 0;
                row.has_track   = has_track ? 1 : 0;
            }
        }

        if (fold_active) {
            cache_base[ridx * stride_cb] = (cb + n_hist) & mask_l;
            write_pos[ridx * stride_wp]  = 0;
            is_flush[ridx * stride_fl]   = 0;
        }
    }
    scratch->n_active = cnt;
}

// v6: 2-barrier-per-v_tile, 0-spill, 0-bank-conflict, 3-CTA/SM (50% occ!) Tensor-Core Commit Fold!
// SMEM: sK_hi(8704B) + sK_lo(8704B) + sH(8192B) + sD_hi(2560B) + sD_lo(2560B) + sDec(264B) = 30,984 B (<32KB -> 3 CTAs/SM!)
template <bool HAS_RESIDUAL>
__global__ __launch_bounds__(256, 3) void commit_fold_tc_sm89_k(
    const CommitScratch* __restrict__ scratch,
    __nv_bfloat16* __restrict__ h0,
    const __nv_bfloat16* __restrict__ d_cache,
    const __nv_bfloat16* __restrict__ k_cache,
    const float* __restrict__ g_cache,
    const __nv_bfloat16* __restrict__ d_res,
    const __nv_bfloat16* __restrict__ k_res,
    int64_t st_h0_layer, int64_t st_h0_slot,
    int64_t st_d_layer, int64_t st_d_slot,
    int64_t st_k_layer, int64_t st_k_slot,
    int64_t st_g_layer, int64_t st_g_slot,
    int64_t st_dr_layer, int64_t st_dr_slot,
    int64_t st_kr_layer, int64_t st_kr_slot,
    int num_layers, int H, int HV, int max_cache_len
) {
    const int n_active = scratch->n_active;
    if (n_active == 0) return;

    constexpr int K = 128;
    constexpr int V = 128;
    constexpr int K_STR = 136;
    constexpr int D_STR = 40;

    __shared__ __align__(16) __nv_bfloat16 sK_hi[32][K_STR];
    __shared__ __align__(16) __nv_bfloat16 sK_lo[32][K_STR];
    __shared__ __align__(16) union {
        uint4 u4[32][16];
        uint32_t u32[32][64];
    } sH;
    __shared__ __align__(16) __nv_bfloat16 sD_hi[32][D_STR];
    __shared__ __align__(16) __nv_bfloat16 sD_lo[32][D_STR];
    __shared__ float sDecF[32];
    __shared__ float sDecT[32];
    __shared__ float sTotF;
    __shared__ float sTotT;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int wv   = wid >> 2;
    const int wk   = wid & 3;
    const int gid  = lane >> 2;
    const int tg   = lane & 3;

    const int row_in_16 = tid >> 4;
    const int k8        = tid & 15;
    const int rA = row_in_16;
    const int rB = row_in_16 + 16;
    const int swA = k8 ^ (rA & 7);
    const int swB = k8 ^ (rB & 7);

    const int rr0 = wv * 16 + gid;
    const int rr1 = rr0 + 8;
    const int sw0 = rr0 & 7;
    const int sw1 = rr1 & 7;

    const int dt_me = tid >> 2;      // 0..31 (for tid < 128)
    const int vc_me = (tid & 3) * 8; // 0, 8, 16, 24

    const int gqa = HV / H;
    const int mask_l = max_cache_len - 1;
    const int total_tasks = n_active * num_layers * HV * 2; // BV=64 (2 v_tiles per task -> half sK loads, half R/W!)

    for (int task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        int v_half = task & 1;
        int t0_id = task >> 1;
        int hv = t0_id % HV;
        int tmp = t0_id / HV;
        int a_idx = tmp % n_active;
        int layer = tmp / n_active;
        int h = hv / gqa;

        ActiveCommitRow r = scratch->rows[a_idx];
        int L_hist  = min(max(r.n_history, 0), max_cache_len);
        int L_fold  = r.fold_active ? L_hist : 0;
        int L_track = r.has_track ? min(max(r.track_len, 0), L_hist) : 0;

        if (wid == 0) {
            const float* gp = g_cache + layer * st_g_layer + r.replay_idx * st_g_slot + hv * max_cache_len;
            float gv = (lane < L_hist) ? gp[(r.base + lane) & mask_l] : 0.0f;
            if (r.fold_active) {
                float gf = (lane < L_fold) ? gv : 0.0f;
                float pf = gf;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    float v = __shfl_up_sync(0xffffffffu, pf, off);
                    if (lane >= off) pf += v;
                }
                float tot = __shfl_sync(0xffffffffu, pf, 31);
                sDecF[lane] = (lane < L_fold) ? expf(tot - pf) : 0.0f;
                if (lane == 0) sTotF = expf(tot);
            }
            if (r.has_track) {
                float gt = (lane < L_track) ? gv : 0.0f;
                float pt = gt;
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    float v = __shfl_up_sync(0xffffffffu, pt, off);
                    if (lane >= off) pt += v;
                }
                float tot = __shfl_sync(0xffffffffu, pt, 31);
                sDecT[lane] = (lane < L_track) ? expf(tot - pt) : 0.0f;
                if (lane == 0) sTotT = expf(tot);
            }
        }

        const __nv_bfloat16* kp  = k_cache + layer * st_k_layer  + r.replay_idx * st_k_slot  + h * max_cache_len * K;
        const __nv_bfloat16* krp = HAS_RESIDUAL ? (k_res + layer * st_kr_layer + r.replay_idx * st_kr_slot + h * max_cache_len * K) : nullptr;
        uint4 z4 = make_uint4(0, 0, 0, 0);
        for (int t = row_in_16; t < 32; t += 16) {
            if (t < L_hist) {
                int ph = (r.base + t) & mask_l;
                *reinterpret_cast<uint4*>(&sK_hi[t][k8 * 8]) = *reinterpret_cast<const uint4*>(kp + ph * K + k8 * 8);
                if constexpr (HAS_RESIDUAL) {
                    *reinterpret_cast<uint4*>(&sK_lo[t][k8 * 8]) = *reinterpret_cast<const uint4*>(krp + ph * K + k8 * 8);
                }
            } else {
                *reinterpret_cast<uint4*>(&sK_hi[t][k8 * 8]) = z4;
                if constexpr (HAS_RESIDUAL) *reinterpret_cast<uint4*>(&sK_lo[t][k8 * 8]) = z4;
            }
        }
        // Must ensure sDecF/sDecT/sK are ready before v_tile loop!
        __syncthreads();

        const __nv_bfloat16* dp  = d_cache + layer * st_d_layer  + r.replay_idx * st_d_slot  + hv * max_cache_len * V;
        const __nv_bfloat16* drp = HAS_RESIDUAL ? (d_res + layer * st_dr_layer + r.replay_idx * st_dr_slot + hv * max_cache_len * V) : nullptr;
        __nv_bfloat16* h0_head  = h0 + layer * st_h0_layer + r.state_idx * st_h0_slot + hv * V * K;
        __nv_bfloat16* trk_head = r.has_track ? (h0 + layer * st_h0_layer + r.track_idx * st_h0_slot + hv * V * K) : nullptr;

        const int ph_me = (r.base + dt_me) & mask_l;

        // Loop passes (0=track first if BOTH active so h0_head isn't overwritten yet! 1=fold!)
        // Wait: doing track BEFORE fold means h0_head is still intact when fold reads it — ZERO extra register copy of h0_r!!
        for (int pass = 0; pass < 2; ++pass) {
            bool active = (pass == 0) ? (r.has_track != 0) : (r.fold_active != 0);
            if (!active) continue;

            int L_use          = (pass == 0) ? L_track : L_fold;
            float tot_exp      = (pass == 0) ? sTotT   : sTotF;
            const float* sDec  = (pass == 0) ? sDecT   : sDecF;
            __nv_bfloat16* dst = (pass == 0) ? trk_head : h0_head;
            int n_kt = (L_use + 15) >> 4;
            float my_dec = (tid < 128 && dt_me < L_use) ? sDec[dt_me] : 0.0f;

            for (int v_sub = 0; v_sub < 2; ++v_sub) {
                int v0 = (v_half * 2 + v_sub) * 32;

                // 1) Coalesced 128-bit load of H0 directly into sH AND d(+d_res)*decay directly into sD_hi/sD_lo!
                {
                    const uint4* h0_4 = reinterpret_cast<const uint4*>(h0_head + v0 * K);
                    sH.u4[rA][swA] = ld_cs_v4(h0_4 + rA * 16 + k8);
                    sH.u4[rB][swB] = ld_cs_v4(h0_4 + rB * 16 + k8);
                }
                if (tid < 128) {
                    if (dt_me < L_use) {
                        uint4 vd = ld_cs_v4(dp + ph_me * V + v0 + vc_me);
                        uint4 vr = HAS_RESIDUAL ? ld_cs_v4(drp + ph_me * V + v0 + vc_me) : z4;
                        const __nv_bfloat162* bd = reinterpret_cast<const __nv_bfloat162*>(&vd);
                        const __nv_bfloat162* br = reinterpret_cast<const __nv_bfloat162*>(&vr);
                        uint4 hi4, lo4;
                        __nv_bfloat162* bhi = reinterpret_cast<__nv_bfloat162*>(&hi4);
                        __nv_bfloat162* blo = reinterpret_cast<__nv_bfloat162*>(&lo4);
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            float2 fd = __bfloat1622float2(bd[m]);
                            if constexpr (HAS_RESIDUAL) {
                                float2 fr = __bfloat1622float2(br[m]);
                                fd.x += fr.x;
                                fd.y += fr.y;
                            }
                            float x0 = fd.x * my_dec;
                            float x1 = fd.y * my_dec;
                            __nv_bfloat162 h2 = __floats2bfloat162_rn(x0, x1);
                            float2 hf = __bfloat1622float2(h2);
                            bhi[m] = h2;
                            blo[m] = __floats2bfloat162_rn(x0 - hf.x, x1 - hf.y);
                        }
                        *reinterpret_cast<uint4*>(&sD_hi[dt_me][vc_me]) = hi4;
                        *reinterpret_cast<uint4*>(&sD_lo[dt_me][vc_me]) = lo4;
                    } else {
                        *reinterpret_cast<uint4*>(&sD_hi[dt_me][vc_me]) = z4;
                        *reinterpret_cast<uint4*>(&sD_lo[dt_me][vc_me]) = z4;
                    }
                }
                __syncthreads(); // BARRIER 1 of 2!

                // 2) Unpack H0 * tot_exp directly into MMA accumulator c[4][4] (NO separate h0_r copy!)
                float c[4][4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int cu4 = wk * 4 + j;
                    uint32_t u0 = sH.u32[rr0][(cu4 ^ sw0) * 4 + tg];
                    uint32_t u1 = sH.u32[rr1][(cu4 ^ sw1) * 4 + tg];
                    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u0));
                    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u1));
                    c[j][0] = f0.x * tot_exp; c[j][1] = f0.y * tot_exp;
                    c[j][2] = f1.x * tot_exp; c[j][3] = f1.y * tot_exp;
                }

                // 3) Tensor Core MMA (only n_kt=1 for L<=16, n_kt=2 for L<=32!)
                for (int kt = 0; kt < n_kt; ++kt) {
                    int t0 = kt * 16;
                    int a_t = t0 + (lane & 7) + ((lane & 16) ? 8 : 0);
                    int a_v = wv * 16 + ((lane & 8) ? 8 : 0);
                    uint32_t ahi0, ahi1, ahi2, ahi3, alo0, alo1, alo2, alo3;
                    ldmatrix_x4_trans(ahi0, ahi1, ahi2, ahi3, &sD_hi[a_t][a_v]);
                    ldmatrix_x4_trans(alo0, alo1, alo2, alo3, &sD_lo[a_t][a_v]);

                    int b_t = t0 + (lane & 15);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int b_k = wk * 32 + j * 8;
                        uint32_t bhi0, bhi1;
                        ldmatrix_x2_trans(bhi0, bhi1, &sK_hi[b_t][b_k]);
                        mma_m16n8k16_bf16(c[j][0], c[j][1], c[j][2], c[j][3], ahi0, ahi1, ahi2, ahi3, bhi0, bhi1);
                        mma_m16n8k16_bf16(c[j][0], c[j][1], c[j][2], c[j][3], alo0, alo1, alo2, alo3, bhi0, bhi1);
                        if constexpr (HAS_RESIDUAL) {
                            uint32_t blo0, blo1;
                            ldmatrix_x2_trans(blo0, blo1, &sK_lo[b_t][b_k]);
                            mma_m16n8k16_bf16(c[j][0], c[j][1], c[j][2], c[j][3], ahi0, ahi1, ahi2, ahi3, blo0, blo1);
                        }
                    }
                }

                // 4) Same thread writes back to its exact same sH slots (ZERO barrier needed before this!)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int cu4 = wk * 4 + j;
                    __nv_bfloat162 p0 = __floats2bfloat162_rn(c[j][0], c[j][1]);
                    __nv_bfloat162 p1 = __floats2bfloat162_rn(c[j][2], c[j][3]);
                    sH.u32[rr0][(cu4 ^ sw0) * 4 + tg] = *reinterpret_cast<const uint32_t*>(&p0);
                    sH.u32[rr1][(cu4 ^ sw1) * 4 + tg] = *reinterpret_cast<const uint32_t*>(&p1);
                }
                __syncthreads(); // BARRIER 2 of 2! (Also ensures all warps finished reading sD_hi/lo!)

                // 5) 100% Coalesced 128-bit streaming store! (Same thread overwrites sH[rA/rB] next v_tile -> ZERO trailing barrier!)
                uint4* dst4 = reinterpret_cast<uint4*>(dst + v0 * K);
                st_cs_v4(dst4 + rA * 16 + k8, sH.u4[rA][swA]);
                st_cs_v4(dst4 + rB * 16 + k8, sH.u4[rB][swB]);
            }
        }
        __syncthreads(); // Ensure sK_hi/sK_lo are safe before next persistent task overwrites them!
    }
}

__global__ __launch_bounds__(256, 4) void conv_window_scatter_dual_sm89_k(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    const void* __restrict__ act_dst_idx,
    const void* __restrict__ act_step_idx,
    const void* __restrict__ trk_dst_idx,
    const void* __restrict__ trk_step_idx,
    const void* __restrict__ src_idx_arr,
    int dim, int src_req_size, int src_step_size, int dst_req_size,
    int64_t src_layer_st, int64_t src_req_st, int64_t src_step_st, int64_t src_dim_st,
    int64_t dst_layer_st, int64_t dst_req_st,
    int64_t st_adst, int64_t st_astp, int64_t st_tdst, int64_t st_tstp, int64_t st_sidx,
    bool adst_i64, bool astp_i64, bool tdst_i64, bool tstp_i64, bool sidx_i64,
    bool has_track, bool has_src_idx
) {
    int req = blockIdx.y;
    int layer = blockIdx.z;
    int64_t a_step = load_idx(act_step_idx, req * st_astp, astp_i64);
    int64_t a_dst  = load_idx(act_dst_idx,  req * st_adst, adst_i64);
    int64_t s_idx  = has_src_idx ? load_idx(src_idx_arr, req * st_sidx, sidx_i64) : static_cast<int64_t>(req);
    bool do_act = (a_step >= 0 && a_step < src_step_size && a_dst >= 0 && a_dst < dst_req_size && s_idx >= 0 && s_idx < src_req_size);
    int64_t t_step = -1, t_dst = -1;
    bool do_trk = false;
    if (has_track) {
        t_step = load_idx(trk_step_idx, req * st_tstp, tstp_i64);
        t_dst  = load_idx(trk_dst_idx,  req * st_tdst, tdst_i64);
        do_trk = (t_step >= 0 && t_step < src_step_size && t_dst >= 0 && t_dst < dst_req_size && s_idx >= 0 && s_idx < src_req_size);
    }
    if (!do_act && !do_trk) return;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int d0 = blockIdx.x * 256 + wid * 32;
    if (d0 >= dim) return;

    __shared__ __align__(16) __nv_bfloat16 sIn[8][32 * 16];
    __shared__ __align__(16) __nv_bfloat16 sOut[8][96];

    const __nv_bfloat16* sp_base = src + layer * src_layer_st + s_idx * src_req_st + d0 * src_dim_st;
    const int total_bf16 = 32 * static_cast<int>(src_dim_st);
    const int total_u4   = total_bf16 >> 3;

    if ((reinterpret_cast<uintptr_t>(sp_base) & 15) == 0 && (total_bf16 & 7) == 0 && src_dim_st <= 16 && d0 + 32 <= dim) {
        const uint4* sp4 = reinterpret_cast<const uint4*>(sp_base);
        uint4* sm4 = reinterpret_cast<uint4*>(sIn[wid]);
        for (int i = lane; i < total_u4; i += 32) {
            sm4[i] = ld_cs_v4(sp4 + i);
        }
        __syncwarp();
        if (do_act) {
            int off = static_cast<int>(a_step * src_step_st);
            sOut[wid][lane * 3 + 0] = sIn[wid][lane * src_dim_st + off + 0];
            sOut[wid][lane * 3 + 1] = sIn[wid][lane * src_dim_st + off + 1];
            sOut[wid][lane * 3 + 2] = sIn[wid][lane * src_dim_st + off + 2];
            __syncwarp();
            uint4* dp4 = reinterpret_cast<uint4*>(dst + layer * dst_layer_st + a_dst * dst_req_st + d0 * 3);
            const uint4* om4 = reinterpret_cast<const uint4*>(sOut[wid]);
            if (lane < 12) st_cs_v4(dp4 + lane, om4[lane]);
        }
        if (do_trk) {
            if (do_act) __syncwarp();
            int off = static_cast<int>(t_step * src_step_st);
            sOut[wid][lane * 3 + 0] = sIn[wid][lane * src_dim_st + off + 0];
            sOut[wid][lane * 3 + 1] = sIn[wid][lane * src_dim_st + off + 1];
            sOut[wid][lane * 3 + 2] = sIn[wid][lane * src_dim_st + off + 2];
            __syncwarp();
            uint4* dp4 = reinterpret_cast<uint4*>(dst + layer * dst_layer_st + t_dst * dst_req_st + d0 * 3);
            const uint4* om4 = reinterpret_cast<const uint4*>(sOut[wid]);
            if (lane < 12) st_cs_v4(dp4 + lane, om4[lane]);
        }
    } else {
        int d = d0 + lane;
        if (d < dim) {
            const __nv_bfloat16* sp = src + layer * src_layer_st + s_idx * src_req_st + d * src_dim_st;
            if (do_act) {
                __nv_bfloat16* dp = dst + layer * dst_layer_st + a_dst * dst_req_st + d * 3;
                const __nv_bfloat16* rp = sp + a_step * src_step_st;
                dp[0] = rp[0]; dp[1] = rp[1]; dp[2] = rp[2];
            }
            if (do_trk) {
                __nv_bfloat16* dp = dst + layer * dst_layer_st + t_dst * dst_req_st + d * 3;
                const __nv_bfloat16* rp = sp + t_step * src_step_st;
                dp[0] = rp[0]; dp[1] = rp[1]; dp[2] = rp[2];
            }
        }
    }
}

void commit_gdn_replayssm_circular_sm89(
    torch::Tensor checkpoint_state, torch::Tensor d_cache, torch::Tensor k_cache, torch::Tensor g_cache,
    c10::optional<torch::Tensor> d_residual_cache, c10::optional<torch::Tensor> k_residual_cache,
    torch::Tensor state_batch_indices, torch::Tensor replay_indices,
    torch::Tensor write_pos, torch::Tensor cache_base, torch::Tensor is_flush, torch::Tensor accept_lens,
    c10::optional<torch::Tensor> mamba_track_indices, c10::optional<torch::Tensor> mamba_steps_to_track,
    int null_block_id
) {
    int num_layers = static_cast<int>(checkpoint_state.size(0));
    int HV = static_cast<int>(checkpoint_state.size(2));
    int H = static_cast<int>(k_cache.size(2));
    int max_cache_len = static_cast<int>(d_cache.size(3));
    int B = static_cast<int>(state_batch_indices.size(0));
    if (B <= 0) return;

    auto stream = at::cuda::getCurrentCUDAStream();
    CommitScratch* scr = get_scratch();
    bool has_trk = mamba_track_indices.has_value() && mamba_steps_to_track.has_value();
    bool has_res = d_residual_cache.has_value() && k_residual_cache.has_value();

    commit_prescan_and_finish_k<<<1, 32, 0, stream>>>(
        scr, state_batch_indices.data_ptr(), replay_indices.data_ptr(),
        write_pos.data_ptr<int32_t>(), cache_base.data_ptr<int32_t>(), is_flush.data_ptr<int8_t>(),
        accept_lens.data_ptr(),
        has_trk ? mamba_track_indices->data_ptr() : nullptr,
        has_trk ? mamba_steps_to_track->data_ptr() : nullptr,
        B, max_cache_len, null_block_id, has_trk,
        state_batch_indices.stride(0), replay_indices.stride(0), accept_lens.stride(0),
        has_trk ? mamba_track_indices->stride(0) : 0,
        has_trk ? mamba_steps_to_track->stride(0) : 0,
        write_pos.stride(0), cache_base.stride(0), is_flush.stride(0),
        state_batch_indices.scalar_type() == torch::kInt64,
        replay_indices.scalar_type() == torch::kInt64,
        accept_lens.scalar_type() == torch::kInt64,
        has_trk && mamba_track_indices->scalar_type() == torch::kInt64,
        has_trk && mamba_steps_to_track->scalar_type() == torch::kInt64
    );

    const __nv_bfloat16* dr_ptr = has_res ? reinterpret_cast<const __nv_bfloat16*>(d_residual_cache->data_ptr()) : nullptr;
    const __nv_bfloat16* kr_ptr = has_res ? reinterpret_cast<const __nv_bfloat16*>(k_residual_cache->data_ptr()) : nullptr;
    int64_t st_dr_l = has_res ? d_residual_cache->stride(0) : 0;
    int64_t st_dr_s = has_res ? d_residual_cache->stride(1) : 0;
    int64_t st_kr_l = has_res ? k_residual_cache->stride(0) : 0;
    int64_t st_kr_s = has_res ? k_residual_cache->stride(1) : 0;

    int grid_ctas = 384; // 3 CTAs/SM x 128 SMs!
    if (has_res) {
        commit_fold_tc_sm89_k<true><<<grid_ctas, 256, 0, stream>>>(
            scr, reinterpret_cast<__nv_bfloat16*>(checkpoint_state.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(d_cache.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(k_cache.data_ptr()),
            g_cache.data_ptr<float>(), dr_ptr, kr_ptr,
            checkpoint_state.stride(0), checkpoint_state.stride(1),
            d_cache.stride(0), d_cache.stride(1), k_cache.stride(0), k_cache.stride(1),
            g_cache.stride(0), g_cache.stride(1), st_dr_l, st_dr_s, st_kr_l, st_kr_s,
            num_layers, H, HV, max_cache_len);
    } else {
        commit_fold_tc_sm89_k<false><<<grid_ctas, 256, 0, stream>>>(
            scr, reinterpret_cast<__nv_bfloat16*>(checkpoint_state.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(d_cache.data_ptr()),
            reinterpret_cast<const __nv_bfloat16*>(k_cache.data_ptr()),
            g_cache.data_ptr<float>(), nullptr, nullptr,
            checkpoint_state.stride(0), checkpoint_state.stride(1),
            d_cache.stride(0), d_cache.stride(1), k_cache.stride(0), k_cache.stride(1),
            g_cache.stride(0), g_cache.stride(1), 0, 0, 0, 0,
            num_layers, H, HV, max_cache_len);
    }
}

void conv_window_scatter_dual_sm89(
    torch::Tensor dst, torch::Tensor src,
    torch::Tensor act_dst_idx, torch::Tensor act_step_idx,
    c10::optional<torch::Tensor> trk_dst_idx, c10::optional<torch::Tensor> trk_step_idx,
    c10::optional<torch::Tensor> src_idx
) {
    int B = static_cast<int>(act_step_idx.size(0));
    if (B <= 0 || dst.numel() == 0) return;
    int num_layers = static_cast<int>(dst.size(0));
    int dst_req_size = static_cast<int>(dst.size(1));
    int dim = static_cast<int>(dst.size(2));
    int src_req_size = static_cast<int>(src.size(1));
    int src_step_size = static_cast<int>(src.size(2));
    bool has_trk = trk_dst_idx.has_value() && trk_step_idx.has_value();
    bool has_sidx = src_idx.has_value();

    auto stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((dim + 255) / 256, B, num_layers);
    conv_window_scatter_dual_sm89_k<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(src.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(dst.data_ptr()),
        act_dst_idx.data_ptr(), act_step_idx.data_ptr(),
        has_trk ? trk_dst_idx->data_ptr() : nullptr,
        has_trk ? trk_step_idx->data_ptr() : nullptr,
        has_sidx ? src_idx->data_ptr() : nullptr,
        dim, src_req_size, src_step_size, dst_req_size,
        src.stride(0), src.stride(1), src.stride(2), src.stride(3),
        dst.stride(0), dst.stride(1),
        act_dst_idx.stride(0), act_step_idx.stride(0),
        has_trk ? trk_dst_idx->stride(0) : 0,
        has_trk ? trk_step_idx->stride(0) : 0,
        has_sidx ? src_idx->stride(0) : 0,
        act_dst_idx.scalar_type() == torch::kInt64,
        act_step_idx.scalar_type() == torch::kInt64,
        has_trk && trk_dst_idx->scalar_type() == torch::kInt64,
        has_trk && trk_step_idx->scalar_type() == torch::kInt64,
        has_sidx && src_idx->scalar_type() == torch::kInt64,
        has_trk, has_sidx);
}

void init_commit_scratch() { get_scratch(); }

} // namespace sm89_replayssm_commit

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gdn_replayssm_spec_circular_bf16", &sm89_replayssm_v8::gdn_replayssm_spec_circular_bf16,
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("a"), py::arg("b"),
          py::arg("A_log"), py::arg("dt_bias"), py::arg("out"), py::arg("h0"),
          py::arg("d_cache"), py::arg("k_cache"), py::arg("g_cache"),
          py::arg("rawv_buf"), py::arg("rawk_buf"), py::arg("beta_buf"),
          py::arg("query_start_loc"), py::arg("ssm_state_indices"), py::arg("replay_indices"),
          py::arg("write_pos"), py::arg("cache_base"), py::arg("is_flush"),
          py::arg("scale"), py::arg("max_cache_len"),
          py::arg("use_qk_l2norm"), py::arg("is_flush_kernel"),
          py::arg("store_exact_raw"), py::arg("store_residual"), py::arg("null_block_id"),
          py::arg("force_bv") = 0);
    m.def("init_commit_scratch", &sm89_replayssm_commit::init_commit_scratch);
    m.def("commit_gdn_replayssm_circular_sm89", &sm89_replayssm_commit::commit_gdn_replayssm_circular_sm89);
    m.def("conv_window_scatter_dual_sm89", &sm89_replayssm_commit::conv_window_scatter_dual_sm89);
}
