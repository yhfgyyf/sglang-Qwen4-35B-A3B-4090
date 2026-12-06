#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include <type_traits>

namespace sm89_replayssm {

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

__device__ __forceinline__ void cp_async16_cg(void* smem_dst, const void* gmem_src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_u32(smem_dst)), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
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
// ReplaySSM v6: <= 19.0 KB SMEM -> 5 CTAs/SM (640 CTAs = 1 SINGLE WAVE @ B=10!)
//   - BV=64 (grid = (2, B, 32) = 640 CTAs @ B=10 = EXACTLY 5 CTAs/SM x 128 SMs!)
//   - 2-pass 32x128 sH0 streaming (8 KB) with Pass 0 overlapped over Phases 1-3
//     and Pass 1 overlapped over A_inv triangular solve!
//   - All-TC MMA for kk/kq, history scores_q/scores_k, and H0 @ Q/K!
//   - Zero-barrier register-only Phase 5, 0 register spills!
// ============================================================================
template <bool IS_FLUSH, bool STORE_EXACT_RAW, bool STORE_RESIDUAL>
__global__ void __launch_bounds__(128, 5)
sm89_gdn_replayssm_v6_k(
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
    constexpr int BV = 64;
    const int i_v  = blockIdx.x;   // 0 or 1
    const int i_n  = blockIdx.y;   // 0..B-1
    const int i_hv = blockIdx.z;   // 0..31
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

    // STRICT <= 19 KB SMEM -> 5 CTAs/SM (640 CTAs = 100% SM @ B=10!)
    __shared__ union {
        __align__(128) __nv_bfloat16 sH0[32 * K];           // 8,192 B
        __align__(128) __nv_bfloat16 s_Dhist[MAX_L][BV];    // 4,096 B
    } u_h0;

    __shared__ union {
        struct {
            __align__(128) __nv_bfloat16 sQ[MAX_S * K];     // 2,048 B
            __align__(128) __nv_bfloat16 sK_hi[MAX_S * K];  // 2,048 B
            __align__(128) __nv_bfloat16 sK_res[MAX_S * K]; // 2,048 B
        } qk;
        struct {
            __align__(128) float s_hiQ[32][MAX_S];          // 1,024 B
            __align__(128) float s_hiK[32][MAX_S];          // 1,024 B
        } hi;
    } u_qk;

    __shared__ union {
        struct {
            __align__(128) float s_kk_red[4][MAX_S][MAX_S]; // 1,024 B
            __align__(128) float s_kq_red[4][MAX_S][MAX_S]; // 1,024 B
        } p2;
        struct {
            __align__(128) __nv_bfloat16 sKhist[8 * K];     // 2,048 B
            __align__(128) float s_sc_red[4][8][MAX_S];     // 1,024 B
        } p3;
        struct {
            __align__(128) float s_loQ[32][MAX_S];          // 1,024 B
            __align__(128) float s_loK[32][MAX_S];          // 1,024 B
        } lo;
    } u_scr;

    __shared__ float s_beta[MAX_S], s_G[MAX_S], s_expG[MAX_S];                  //  96 B
    __shared__ float s_A[MAX_S][MAX_S], s_T[MAX_S][MAX_S], s_F[MAX_S][MAX_S]; // 768 B
    __shared__ __nv_bfloat16 s_scQ[MAX_L][MAX_S]; // 512 B
    __shared__ __nv_bfloat16 s_scK[MAX_L][MAX_S]; // 512 B
    __shared__ float s_rdec[MAX_L];               // 128 B
    __shared__ float s_tdec;                      //   4 B

    // STEP 0 (LINE 1!): Launch cp.async.cg for H0[0..31] (8 KB) immediately!
    const int r0 = tid >> 4, c8 = tid & 15;
    const __nv_bfloat16* h_base_lo = h0 + state_idx * stride_state_slot + (i_hv * V + v0 + r0) * K + c8 * 8;
    {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            cp_async16_cg(&u_h0.sH0[swz128_bf16(p * 8 + r0, c8)], h_base_lo + p * 8 * K);
        }
        cp_async_commit();
    }

    const int b_write_pos  = write_pos[replay_idx * stride_wp];
    const int b_cache_base = cache_base[replay_idx * stride_cb];
    const int L_mask = MAX_CACHE_LEN - 1;
    const bool has_history = (!IS_FLUSH) && (b_write_pos > 0);
    const bool write_k = (i_v == 0) && (i_hv == i_h * (HV / H));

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

    // Phase 1: Q/K L2 norm (warp-only, 0 intra-loop barriers!)
    {
        const int k4 = lane * 4, c8_l = lane >> 1, sub4 = (lane & 1) * 4;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int s = warp_id + pass * 4;
            int swz_off = swz128_bf16(s, c8_l) + sub4;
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
                __nv_bfloat162 qbf[2] = {__floats2bfloat162_rn(q0.x*qs, q0.y*qs), __floats2bfloat162_rn(q1.x*qs, q1.y*qs)};
                float kp0x = k0.x*k_rn, kp0y = k0.y*k_rn, kp1x = k1.x*k_rn, kp1y = k1.y*k_rn;
                __nv_bfloat162 khi[2] = {__floats2bfloat162_rn(kp0x, kp0y), __floats2bfloat162_rn(kp1x, kp1y)};
                *reinterpret_cast<uint2*>(&u_qk.qk.sQ[swz_off])    = *reinterpret_cast<const uint2*>(qbf);
                *reinterpret_cast<uint2*>(&u_qk.qk.sK_hi[swz_off]) = *reinterpret_cast<const uint2*>(khi);

                __nv_bfloat162 kres[2];
                if constexpr (STORE_RESIDUAL) {
                    float2 h0f = __bfloat1622float2(khi[0]), h1f = __bfloat1622float2(khi[1]);
                    kres[0] = __floats2bfloat162_rn(kp0x - h0f.x, kp0y - h0f.y);
                    kres[1] = __floats2bfloat162_rn(kp1x - h1f.x, kp1y - h1f.y);
                    *reinterpret_cast<uint2*>(&u_qk.qk.sK_res[swz_off]) = *reinterpret_cast<const uint2*>(kres);
                }
                if (write_k && (b_write_pos + s < MAX_CACHE_LEN)) {
                    int phys = (b_cache_base + b_write_pos + s) & L_mask;
                    *reinterpret_cast<uint2*>(k_cache + replay_idx * stride_k_slot + (i_h * MAX_CACHE_LEN + phys) * K + k4) =
                        *reinterpret_cast<const uint2*>(khi);
                    if constexpr (STORE_EXACT_RAW) {
                        *reinterpret_cast<uint2*>(rawk_cache + replay_idx * stride_rawk_slot + (i_h * MAX_CACHE_LEN + phys) * K + k4) = kr;
                    } else if constexpr (STORE_RESIDUAL) {
                        *reinterpret_cast<uint2*>(rawk_cache + replay_idx * stride_rawk_slot + (i_h * MAX_CACHE_LEN + phys) * K + k4) =
                            *reinterpret_cast<const uint2*>(kres);
                    }
                }
            } else {
                uint2 z = {0, 0};
                *reinterpret_cast<uint2*>(&u_qk.qk.sQ[swz_off])    = z;
                *reinterpret_cast<uint2*>(&u_qk.qk.sK_hi[swz_off]) = z;
                if constexpr (STORE_RESIDUAL) *reinterpret_cast<uint2*>(&u_qk.qk.sK_res[swz_off]) = z;
            }
        }
    }
    __syncthreads();

    const int gid = lane >> 2, tid_g = lane & 3;
    const int a_r = lane & 15, a_c8 = lane >> 4;
    const int b_r = lane & 7,  b_c8 = (lane >> 3) & 1;
    const int a_r_safe = a_r & 7;

    // Phase 2: ALL-TC kk_mat & kq_mat -> reduce into s_A / s_T / s_F immediately (frees u_scr!)
    {
        float dkk0=0.f, dkk1=0.f, dkk2=0.f, dkk3=0.f;
        float dkq0=0.f, dkq1=0.f, dkq2=0.f, dkq3=0.f;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int kc8 = warp_id * 4 + ks * 2;
            uint32_t a0, a1, a2, a3, bk0, bk1, bq0, bq1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32(&u_qk.qk.sK_hi[swz128_bf16(a_r_safe, kc8 + a_c8)])));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(bk0), "=r"(bk1) : "r"(smem_u32(&u_qk.qk.sK_hi[swz128_bf16(b_r, kc8 + b_c8)])));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(bq0), "=r"(bq1) : "r"(smem_u32(&u_qk.qk.sQ[swz128_bf16(b_r, kc8 + b_c8)])));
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
                             : "r"(smem_u32(&u_qk.qk.sK_res[swz128_bf16(a_r_safe, kc8 + a_c8)])));
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(br0), "=r"(br1) : "r"(smem_u32(&u_qk.qk.sK_res[swz128_bf16(b_r, kc8 + b_c8)])));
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
        u_scr.p2.s_kk_red[warp_id][gid][tid_g * 2 + 0] = dkk0;
        u_scr.p2.s_kk_red[warp_id][gid][tid_g * 2 + 1] = dkk1;
        u_scr.p2.s_kq_red[warp_id][gid][tid_g * 2 + 0] = dkq0;
        u_scr.p2.s_kq_red[warp_id][gid][tid_g * 2 + 1] = dkq1;
    }
    __syncthreads();

    if (tid < 64) {
        int i = tid >> 3, j = tid & 7;
        float kk = u_scr.p2.s_kk_red[0][i][j] + u_scr.p2.s_kk_red[1][i][j]
                 + u_scr.p2.s_kk_red[2][i][j] + u_scr.p2.s_kk_red[3][i][j];
        float kq = u_scr.p2.s_kq_red[0][i][j] + u_scr.p2.s_kq_red[1][i][j]
                 + u_scr.p2.s_kq_red[2][i][j] + u_scr.p2.s_kq_red[3][i][j];
        bool vld = (i < spec_len) && (j < spec_len);
        float aij = (vld && i > j) ? (s_beta[i] * expf(s_G[i] - s_G[j]) * kk) : 0.0f;
        s_A[i][j] = aij;
        s_T[i][j] = -aij;
        s_F[i][j] = (vld && i <= j) ? (expf(s_G[j] - s_G[i]) * kq) : 0.0f;
    }
    __syncthreads();

    // Phase 3: History scores_q & scores_k (8-row tiles -> only 3 KB in u_scr!)
    if constexpr (!IS_FLUSH) {
        if (has_history) {
            for (int c_base = 0; c_base < b_write_pos; c_base += 8) {
                int gc_load = c_base + r0;
                uint4 val = {0, 0, 0, 0};
                if (gc_load < b_write_pos) {
                    int phys = (b_cache_base + gc_load) & L_mask;
                    val = __ldg(reinterpret_cast<const uint4*>(
                        k_cache + replay_idx * stride_k_slot + (i_h * MAX_CACHE_LEN + phys) * K + c8 * 8));
                }
                *reinterpret_cast<uint4*>(&u_scr.p3.sKhist[swz128_bf16(r0, c8)]) = val;
                __syncthreads();

                float sq0=0.f, sq1=0.f, sq2=0.f, sq3=0.f;
                float sk0=0.f, sk1=0.f, sk2=0.f, sk3=0.f;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int kc8 = warp_id * 4 + ks * 2;
                    uint32_t a0, a1, a2, a3, bq0, bq1, bk0, bk1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                                 : "r"(smem_u32(&u_scr.p3.sKhist[swz128_bf16(a_r_safe, kc8 + a_c8)])));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(bq0), "=r"(bq1) : "r"(smem_u32(&u_qk.qk.sQ[swz128_bf16(b_r, kc8 + b_c8)])));
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(bk0), "=r"(bk1) : "r"(smem_u32(&u_qk.qk.sK_hi[swz128_bf16(b_r, kc8 + b_c8)])));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                 : "+f"(sq0), "+f"(sq1), "+f"(sq2), "+f"(sq3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bq0), "r"(bq1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                 : "+f"(sk0), "+f"(sk1), "+f"(sk2), "+f"(sk3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bk0), "r"(bk1));
                }
                u_scr.p3.s_sc_red[warp_id][gid][tid_g * 2 + 0] = sq0;
                u_scr.p3.s_sc_red[warp_id][gid][tid_g * 2 + 1] = sq1;
                __syncthreads();
                if (tid < 64) {
                    int lr = tid >> 3, ls = tid & 7, gc = c_base + lr;
                    if (gc < b_write_pos) {
                        float qv = u_scr.p3.s_sc_red[0][lr][ls] + u_scr.p3.s_sc_red[1][lr][ls]
                                 + u_scr.p3.s_sc_red[2][lr][ls] + u_scr.p3.s_sc_red[3][lr][ls];
                        s_scQ[gc][ls] = __float2bfloat16_rn(qv);
                    }
                }
                __syncthreads();
                u_scr.p3.s_sc_red[warp_id][gid][tid_g * 2 + 0] = sk0;
                u_scr.p3.s_sc_red[warp_id][gid][tid_g * 2 + 1] = sk1;
                __syncthreads();
                if (tid < 64) {
                    int lr = tid >> 3, ls = tid & 7, gc = c_base + lr;
                    if (gc < b_write_pos) {
                        float kv = u_scr.p3.s_sc_red[0][lr][ls] + u_scr.p3.s_sc_red[1][lr][ls]
                                 + u_scr.p3.s_sc_red[2][lr][ls] + u_scr.p3.s_sc_red[3][lr][ls];
                        s_scK[gc][ls] = __float2bfloat16_rn(kv);
                    }
                }
                __syncthreads();
            }
        }
    }

    // Phase 4a: H0[0..31] @ Q^T & K^T (4 warps = 2 v-halves x 2 k-halves!)
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    const int v_half = warp_id >> 1, k_half = warp_id & 1;
    {
        float dq0=0.f, dq1=0.f, dq2=0.f, dq3=0.f;
        float dk0=0.f, dk1=0.f, dk2=0.f, dk3=0.f;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int kc8 = k_half * 8 + ks * 2;
            uint32_t a0, a1, a2, a3, bq0, bq1, bk0, bk1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32(&u_h0.sH0[swz128_bf16(v_half * 16 + a_r, kc8 + a_c8)])));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(bq0), "=r"(bq1) : "r"(smem_u32(&u_qk.qk.sQ[swz128_bf16(b_r, kc8 + b_c8)])));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(bk0), "=r"(bk1) : "r"(smem_u32(&u_qk.qk.sK_hi[swz128_bf16(b_r, kc8 + b_c8)])));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(dq0), "+f"(dq1), "+f"(dq2), "+f"(dq3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bq0), "r"(bq1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(dk0), "+f"(dk1), "+f"(dk2), "+f"(dk3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bk0), "r"(bk1));
            if constexpr (STORE_RESIDUAL) {
                uint32_t br0, br1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(br0), "=r"(br1) : "r"(smem_u32(&u_qk.qk.sK_res[swz128_bf16(b_r, kc8 + b_c8)])));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(dk0), "+f"(dk1), "+f"(dk2), "+f"(dk3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(br0), "r"(br1));
            }
        }
        if (k_half == 0) {
            u_scr.lo.s_loQ[v_half * 16 + gid][tid_g * 2 + 0]     = dq0;
            u_scr.lo.s_loQ[v_half * 16 + gid][tid_g * 2 + 1]     = dq1;
            u_scr.lo.s_loQ[v_half * 16 + gid + 8][tid_g * 2 + 0] = dq2;
            u_scr.lo.s_loQ[v_half * 16 + gid + 8][tid_g * 2 + 1] = dq3;
            u_scr.lo.s_loK[v_half * 16 + gid][tid_g * 2 + 0]     = dk0;
            u_scr.lo.s_loK[v_half * 16 + gid][tid_g * 2 + 1]     = dk1;
            u_scr.lo.s_loK[v_half * 16 + gid + 8][tid_g * 2 + 0] = dk2;
            u_scr.lo.s_loK[v_half * 16 + gid + 8][tid_g * 2 + 1] = dk3;
        }
        __syncthreads();
        const __nv_bfloat16* h_base_hi = h_base_lo + 32 * K;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            cp_async16_cg(&u_h0.sH0[swz128_bf16(p * 8 + r0, c8)], h_base_hi + p * 8 * K);
        }
        cp_async_commit();

        if (k_half == 1) {
            u_scr.lo.s_loQ[v_half * 16 + gid][tid_g * 2 + 0]     += dq0;
            u_scr.lo.s_loQ[v_half * 16 + gid][tid_g * 2 + 1]     += dq1;
            u_scr.lo.s_loQ[v_half * 16 + gid + 8][tid_g * 2 + 0] += dq2;
            u_scr.lo.s_loQ[v_half * 16 + gid + 8][tid_g * 2 + 1] += dq3;
            u_scr.lo.s_loK[v_half * 16 + gid][tid_g * 2 + 0]     += dk0;
            u_scr.lo.s_loK[v_half * 16 + gid][tid_g * 2 + 1]     += dk1;
            u_scr.lo.s_loK[v_half * 16 + gid + 8][tid_g * 2 + 0] += dk2;
            u_scr.lo.s_loK[v_half * 16 + gid + 8][tid_g * 2 + 1] += dk3;
        }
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
    }

    // Phase 4b: H0[32..63] @ Q^T & K^T!
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();
    {
        float dq0=0.f, dq1=0.f, dq2=0.f, dq3=0.f;
        float dk0=0.f, dk1=0.f, dk2=0.f, dk3=0.f;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int kc8 = k_half * 8 + ks * 2;
            uint32_t a0, a1, a2, a3, bq0, bq1, bk0, bk1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(smem_u32(&u_h0.sH0[swz128_bf16(v_half * 16 + a_r, kc8 + a_c8)])));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(bq0), "=r"(bq1) : "r"(smem_u32(&u_qk.qk.sQ[swz128_bf16(b_r, kc8 + b_c8)])));
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                         : "=r"(bk0), "=r"(bk1) : "r"(smem_u32(&u_qk.qk.sK_hi[swz128_bf16(b_r, kc8 + b_c8)])));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(dq0), "+f"(dq1), "+f"(dq2), "+f"(dq3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bq0), "r"(bq1));
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                         : "+f"(dk0), "+f"(dk1), "+f"(dk2), "+f"(dk3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bk0), "r"(bk1));
            if constexpr (STORE_RESIDUAL) {
                uint32_t br0, br1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(br0), "=r"(br1) : "r"(smem_u32(&u_qk.qk.sK_res[swz128_bf16(b_r, kc8 + b_c8)])));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(dk0), "+f"(dk1), "+f"(dk2), "+f"(dk3) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(br0), "r"(br1));
            }
        }
        __syncthreads();
        if (k_half == 0) {
            u_qk.hi.s_hiQ[v_half * 16 + gid][tid_g * 2 + 0]     = dq0;
            u_qk.hi.s_hiQ[v_half * 16 + gid][tid_g * 2 + 1]     = dq1;
            u_qk.hi.s_hiQ[v_half * 16 + gid + 8][tid_g * 2 + 0] = dq2;
            u_qk.hi.s_hiQ[v_half * 16 + gid + 8][tid_g * 2 + 1] = dq3;
            u_qk.hi.s_hiK[v_half * 16 + gid][tid_g * 2 + 0]     = dk0;
            u_qk.hi.s_hiK[v_half * 16 + gid][tid_g * 2 + 1]     = dk1;
            u_qk.hi.s_hiK[v_half * 16 + gid + 8][tid_g * 2 + 0] = dk2;
            u_qk.hi.s_hiK[v_half * 16 + gid + 8][tid_g * 2 + 1] = dk3;
        }
        if constexpr (!IS_FLUSH) {
            if (has_history) {
                for (int idx = tid; idx < b_write_pos * BV; idx += 128) {
                    int c = idx >> 6, vl = idx & 63;
                    int phys = (b_cache_base + c) & L_mask;
                    float dv = __bfloat162float(__ldg(d_cache + replay_idx * stride_d_slot + (i_hv * MAX_CACHE_LEN + phys) * V + v0 + vl));
                    u_h0.s_Dhist[c][vl] = __float2bfloat16_rn(dv * s_rdec[c]);
                }
            }
        }
        __syncthreads();
        if (k_half == 1) {
            u_qk.hi.s_hiQ[v_half * 16 + gid][tid_g * 2 + 0]     += dq0;
            u_qk.hi.s_hiQ[v_half * 16 + gid][tid_g * 2 + 1]     += dq1;
            u_qk.hi.s_hiQ[v_half * 16 + gid + 8][tid_g * 2 + 0] += dq2;
            u_qk.hi.s_hiQ[v_half * 16 + gid + 8][tid_g * 2 + 1] += dq3;
            u_qk.hi.s_hiK[v_half * 16 + gid][tid_g * 2 + 0]     += dk0;
            u_qk.hi.s_hiK[v_half * 16 + gid][tid_g * 2 + 1]     += dk1;
            u_qk.hi.s_hiK[v_half * 16 + gid + 8][tid_g * 2 + 0] += dk2;
            u_qk.hi.s_hiK[v_half * 16 + gid + 8][tid_g * 2 + 1] += dk3;
        }
    }
    __syncthreads();

    // Phase 5: ZERO-BARRIER REGISTER-ONLY UT-TRANSFORM (64 threads: 1 per V-col!)
    if (tid < BV) {
        const int vl = tid;
        const bool is_hi = (vl >= 32);
        const int v_loc = vl & 31;
        float hq[8], R[8], Dsp[8];
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            float qv = is_hi ? u_qk.hi.s_hiQ[v_loc][s] : u_scr.lo.s_loQ[v_loc][s];
            float kv = is_hi ? u_qk.hi.s_hiK[v_loc][s] : u_scr.lo.s_loK[v_loc][s];
            if constexpr (!IS_FLUSH) {
                if (has_history && s < spec_len) {
                    float aq = 0.f, ak = 0.f;
                    for (int c = 0; c < b_write_pos; ++c) {
                        float dh = __bfloat162float(u_h0.s_Dhist[c][vl]);
                        aq = fmaf(dh, __bfloat162float(s_scQ[c][s]), aq);
                        ak = fmaf(dh, __bfloat162float(s_scK[c][s]), ak);
                    }
                    qv = fmaf(s_tdec, qv, aq);
                    kv = fmaf(s_tdec, kv, ak);
                }
            }
            hq[s] = qv;
            float vv = (s < spec_len) ? __bfloat162float(__ldg(v + (bos + s) * stride_v_t + i_hv * V + v0 + vl)) : 0.f;
            R[s] = s_beta[s] * (vv - s_expG[s] * kv);
            if constexpr (STORE_EXACT_RAW) {
                if (s < spec_len && (b_write_pos + s < MAX_CACHE_LEN)) {
                    int phys = (b_cache_base + b_write_pos + s) & L_mask;
                    rawv_cache[replay_idx * stride_rawv_slot + (i_hv * MAX_CACHE_LEN + phys) * V + v0 + vl] = __float2bfloat16_rn(vv);
                }
            }
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            float acc = 0.f;
#pragma unroll
            for (int j = 0; j <= s; ++j) acc = fmaf(R[j], s_T[s][j], acc);
            Dsp[s] = acc;
            if (s < spec_len && (b_write_pos + s < MAX_CACHE_LEN)) {
                int phys = (b_cache_base + b_write_pos + s) & L_mask;
                __nv_bfloat16 d_hi = __float2bfloat16_rn(acc);
                d_cache[replay_idx * stride_d_slot + (i_hv * MAX_CACHE_LEN + phys) * V + v0 + vl] = d_hi;
                if constexpr (STORE_RESIDUAL) {
                    rawv_cache[replay_idx * stride_rawv_slot + (i_hv * MAX_CACHE_LEN + phys) * V + v0 + vl] =
                        __float2bfloat16_rn(acc - __bfloat162float(d_hi));
                }
            }
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            if (s < spec_len) {
                float df = 0.f;
#pragma unroll
                for (int j = 0; j <= s; ++j) df = fmaf(Dsp[j], s_F[j][s], df);
                o[(bos + s) * stride_o_t + i_hv * V + v0 + vl] = __float2bfloat16_rn(fmaf(s_expG[s], hq[s], df));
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

static bool g_carveout_init = false;
static void init_carveout() {
    if (g_carveout_init) return;
    g_carveout_init = true;
    auto set_c = [](auto fn) {
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    };
    set_c(sm89_gdn_replayssm_v6_k<false, false, false>);
    set_c(sm89_gdn_replayssm_v6_k<false, false, true>);
    set_c(sm89_gdn_replayssm_v6_k<false, true,  false>);
    set_c(sm89_gdn_replayssm_v6_k<true,  false, false>);
    set_c(sm89_gdn_replayssm_v6_k<true,  false, true>);
    set_c(sm89_gdn_replayssm_v6_k<true,  true,  false>);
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
    init_carveout();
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
    dim3 grid(2, B, HV);

    auto launch = [&](auto flush_tag, auto raw_tag, auto res_tag) {
        constexpr bool FLUSH = decltype(flush_tag)::value;
        constexpr bool RAW   = decltype(raw_tag)::value;
        constexpr bool RES   = decltype(res_tag)::value;
        sm89_gdn_replayssm_v6_k<FLUSH, RAW, RES><<<grid, 128, 0, stream>>>(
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
    auto dm = [&](auto ft) {
        if (store_exact_raw)     launch(ft, std::true_type{},  std::false_type{});
        else if (store_residual) launch(ft, std::false_type{}, std::true_type{});
        else                     launch(ft, std::false_type{}, std::false_type{});
    };
    if (is_flush_kernel) dm(std::true_type{});
    else                 dm(std::false_type{});
}

} // namespace sm89_replayssm

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gdn_replayssm_spec_circular_bf16", &sm89_replayssm::gdn_replayssm_spec_circular_bf16,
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
}
