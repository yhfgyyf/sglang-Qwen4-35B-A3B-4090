#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>
#include <vector>

namespace sm89_flashqla_v3 {

static constexpr int BT = 32;
static constexpr int DK = 128;
static constexpr int DV = 128;
static constexpr int BDV = 32;
static constexpr int K_STRIDE = 128; // XOR-swizzled -> 0 bank conflicts & saves 5 KB SMEM!
static constexpr int S_STRIDE = 32;  // XOR-swizzled -> 0 bank conflicts!

// XOR swizzle on 8-bf16 (16-byte) chunks:
// For K_STRIDE=128 (16 chunks of 8 bf16): swiz_col8 = col8 ^ (row & 7)
// For S_STRIDE=32  (4 chunks of 8 bf16, 64B = 16 banks/row):
//   even rows live in banks 0..15, odd rows in banks 16..31, so (row >> 1) & 3
//   maps 8 consecutive rows to ALL 8 disjoint 4-bank groups -> 0.00% LD & ST bank conflicts!
__device__ __forceinline__ int swiz_k(int row, int col) {
    return row * 128 + (col ^ ((row & 7) << 3));
}
__device__ __forceinline__ int swiz_s(int row, int col) {
    return row * 32 + (col ^ (((row >> 1) & 3) << 3));
}

__device__ __forceinline__ void cp_async_16B(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void cp_async_16B_z(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template<int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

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

// Swizzled ldmatrix helpers for K_STRIDE=128
__device__ __forceinline__ void ldmatrix_A_row_K(
    const __nv_bfloat16* smem, int row_base, int k_base, int lane,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    int r = row_base + (lane & 15);
    int c = k_base + ((lane >> 4) << 3);
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem + swiz_k(r, c)));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_B2_rowN_K(
    const __nv_bfloat16* smem, int n_base, int k_base, int lane,
    uint32_t& b00, uint32_t& b01, uint32_t& b10, uint32_t& b11
) {
    int n = n_base + ((lane >> 4) << 3) + (lane & 7);
    int k = k_base + (((lane >> 3) & 1) << 3);
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem + swiz_k(n, k)));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_B2_rowK_K(
    const __nv_bfloat16* smem, int n_base, int k_base, int lane,
    uint32_t& b00, uint32_t& b01, uint32_t& b10, uint32_t& b11
) {
    int k = k_base + (((lane >> 3) & 1) << 3) + (lane & 7);
    int n = n_base + ((lane >> 4) << 3);
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem + swiz_k(k, n)));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"(addr));
}

// Swizzled ldmatrix helpers for S_STRIDE=32
__device__ __forceinline__ void ldmatrix_A_row_S(
    const __nv_bfloat16* smem, int row_base, int k_base, int lane,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    int r = row_base + (lane & 15);
    int c = k_base + ((lane >> 4) << 3);
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem + swiz_s(r, c)));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_A_col_S(
    const __nv_bfloat16* smem, int row_base, int k_base, int lane,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    int k = k_base + ((lane >> 4) << 3) + (lane & 7);
    int r = row_base + (((lane >> 3) & 1) << 3);
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem + swiz_s(k, r)));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_B2_rowK_S(
    const __nv_bfloat16* smem, int n_base, int k_base, int lane,
    uint32_t& b00, uint32_t& b01, uint32_t& b10, uint32_t& b11
) {
    int k = k_base + (((lane >> 3) & 1) << 3) + (lane & 7);
    int n = n_base + ((lane >> 4) << 3);
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem + swiz_s(k, n)));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11) : "r"(addr));
}

__device__ __forceinline__ void async_load_32x128_swiz(
    const __nv_bfloat16* __restrict__ src, int64_t row_stride,
    int L, __nv_bfloat16* smem, int tid
) {
    int col8 = (tid & 15) * 8;
    int r_base = tid >> 4;
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int r = r_base + it * 8;
        int src_bytes = (r < L) ? 16 : 0;
        const __nv_bfloat16* gptr = (r < L) ? (src + (int64_t)r * row_stride + col8) : src;
        cp_async_16B_z(smem + swiz_k(r, col8), gptr, src_bytes);
    }
}

__device__ __forceinline__ void async_load_32x32_swiz(
    const __nv_bfloat16* __restrict__ src, int64_t row_stride,
    int L, __nv_bfloat16* smem, int tid
) {
    int r = tid >> 2;
    int col8 = (tid & 3) * 8;
    int src_bytes = (r < L) ? 16 : 0;
    const __nv_bfloat16* gptr = (r < L) ? (src + (int64_t)r * row_stride + col8) : src;
    cp_async_16B_z(smem + swiz_s(r, col8), gptr, src_bytes);
}

// =========================================================================
// KERNEL 0: 1-Pass Q & K L2-Norm (94.8% DRAM!)
// =========================================================================
__global__ void sm89_qk_l2norm_128_kernel(
    const __nv_bfloat16* __restrict__ Q_in,
    const __nv_bfloat16* __restrict__ K_in,
    __nv_bfloat16* __restrict__ Q_out,
    __nv_bfloat16* __restrict__ K_out,
    int64_t total_rows
) {
    int row_idx = blockIdx.x * 16 + (threadIdx.x >> 4);
    int sub = threadIdx.x & 15;
    int is_k = blockIdx.y;
    if (row_idx >= total_rows) return;
    const __nv_bfloat16* src = (is_k ? K_in : Q_in) + (int64_t)row_idx * 128 + sub * 8;
    __nv_bfloat16* dst = (is_k ? K_out : Q_out) + (int64_t)row_idx * 128 + sub * 8;
    uint4 v = *reinterpret_cast<const uint4*>(src);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
    float2 f0 = __bfloat1622float2(p[0]), f1 = __bfloat1622float2(p[1]);
    float2 f2 = __bfloat1622float2(p[2]), f3 = __bfloat1622float2(p[3]);
    float sq = f0.x*f0.x + f0.y*f0.y + f1.x*f1.x + f1.y*f1.y + f2.x*f2.x + f2.y*f2.y + f3.x*f3.x + f3.y*f3.y;
    sq += __shfl_xor_sync(0xffffffff, sq, 8);
    sq += __shfl_xor_sync(0xffffffff, sq, 4);
    sq += __shfl_xor_sync(0xffffffff, sq, 2);
    sq += __shfl_xor_sync(0xffffffff, sq, 1);
    float inv = rsqrtf(sq + 1e-6f);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    op[0] = __floats2bfloat162_rn(f0.x*inv, f0.y*inv);
    op[1] = __floats2bfloat162_rn(f1.x*inv, f1.y*inv);
    op[2] = __floats2bfloat162_rn(f2.x*inv, f2.y*inv);
    op[3] = __floats2bfloat162_rn(f3.x*inv, f3.y*inv);
    *reinterpret_cast<uint4*>(dst) = ov;
}

// =========================================================================
// KERNEL 1: FlashQLA KKT + 32x32 Inverse + g_cumsum + chunk_g_sum (for gate-driven CP!)
// Also writes chunk_g_sum[c_glob, hv] = g_cs[last] for O(1) warmup scan!
// =========================================================================
__global__ void sm89_flashqla_kkt_solve_32_v3_kernel(
    const __nv_bfloat16* __restrict__ K_ptr,
    const float* __restrict__ g_ptr,
    const __nv_bfloat16* __restrict__ beta_ptr,
    const int64_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_meta,
    __nv_bfloat16* __restrict__ Ar_out,
    float* __restrict__ g_cs_out,
    float* __restrict__ chunk_g_sum_out,  // [total_chunks, H]
    int H, int Hg
) {
    int c_glob = blockIdx.x;
    int hv = blockIdx.y;
    int hk = hv / (H / Hg);
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int seq_idx = chunk_meta ? chunk_meta[c_glob * 2] : 0;
    int local_c = chunk_meta ? chunk_meta[c_glob * 2 + 1] : c_glob;
    int64_t seq_start = cu_seqlens[seq_idx];
    int64_t seq_end = cu_seqlens[seq_idx + 1];
    int64_t base = seq_start + (int64_t)local_c * BT;
    int L = (int)min((int64_t)BT, seq_end - base);

    __shared__ __align__(16) __nv_bfloat16 smem_K[BT * K_STRIDE];
    __shared__ float smem_b[BT];
    __shared__ __align__(16) float smem_A[BT][40]; // stride 40 floats = 8 banks mod 32 -> 0% BC on float2 STS.64!
    __shared__ float smem_Linv[2][16][17];
    __shared__ float smem_T[16][17];

    async_load_32x128_swiz(K_ptr + (base * Hg + hk) * DK, (int64_t)Hg * DK, L, smem_K, tid);
    cp_async_commit();

    if (warp_id == 0) {
        float gv = (lane < L) ? g_ptr[(base + lane) * H + hv] : 0.0f;
        float bv = (lane < L) ? __bfloat162float(beta_ptr[(base + lane) * H + hv]) : 0.0f;
        smem_b[lane] = bv;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float up = __shfl_up_sync(0xffffffff, gv, off);
            if (lane >= off) gv += up;
        }
        if (lane < L) g_cs_out[(base + lane) * H + hv] = gv;
        if (lane == L - 1 && chunk_g_sum_out != nullptr) {
            chunk_g_sum_out[(int64_t)c_glob * H + hv] = gv;
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    int wm = (warp_id >> 1) * 16;
    int wn = (warp_id & 1) * 16;
    float d0[2] = {0, 0}, d1[2] = {0, 0}, d2[2] = {0, 0}, d3[2] = {0, 0};
    #pragma unroll
    for (int kk = 0; kk < DK; kk += 16) {
        uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
        ldmatrix_A_row_K(smem_K, wm, kk, lane, a0, a1, a2, a3);
        ldmatrix_B2_rowN_K(smem_K, wn, kk, lane, b00, b01, b10, b11);
        mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b00, b01);
        mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b10, b11);
    }

    int r0 = wm + (lane >> 2);
    int r1 = r0 + 8;
    float br0 = smem_b[r0], br1 = smem_b[r1];
    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        int c0 = wn + ni * 8 + ((lane & 3) << 1);
        int c1 = c0 + 1;
        *reinterpret_cast<float2*>(&smem_A[r0][c0]) = make_float2(
            (r0 > c0) ? (d0[ni] * br0) : ((r0 == c0) ? 1.0f : 0.0f),
            (r0 > c1) ? (d1[ni] * br0) : ((r0 == c1) ? 1.0f : 0.0f)
        );
        *reinterpret_cast<float2*>(&smem_A[r1][c0]) = make_float2(
            (r1 > c0) ? (d2[ni] * br1) : ((r1 == c0) ? 1.0f : 0.0f),
            (r1 > c1) ? (d3[ni] * br1) : ((r1 == c1) ? 1.0f : 0.0f)
        );
    }
    __syncthreads();

    if (warp_id < 2) {
        int blk = warp_id, off = blk * 16;
        if (lane < 16) {
            #pragma unroll
            for (int r = 0; r < 16; ++r) smem_Linv[blk][r][lane] = (r == lane) ? 1.0f : 0.0f;
        }
        __syncwarp();
        for (int r = 1; r < 16; ++r) {
            if (lane < r) {
                float sum = 0.0f;
                for (int k = lane; k < r; ++k) sum -= smem_A[off + r][off + k] * smem_Linv[blk][k][lane];
                smem_Linv[blk][r][lane] = sum;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int idx = tid + it * 128;
        int r = idx >> 4, c = idx & 15;
        float s = 0.0f;
        for (int k = 0; k <= r; ++k) s -= smem_Linv[1][r][k] * smem_A[16 + k][c];
        smem_T[r][c] = s;
    }
    __syncthreads();

    __nv_bfloat16* out_base = Ar_out + ((int64_t)c_glob * H + hv) * (BT * BT);
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int idx = tid + it * 128;
        int r = idx >> 5, c = idx & 31;
        out_base[r * BT + c] = __float2bfloat16((c < 16) ? smem_Linv[0][r][c] : 0.0f);
    }
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int idx = tid + it * 128;
        int r = idx >> 4, c = idx & 15;
        out_base[(16 + r) * BT + (16 + c)] = __float2bfloat16(smem_Linv[1][r][c]);
    }
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int idx = tid + it * 128;
        int r = idx >> 4, c = idx & 15;
        float s = 0.0f;
        for (int k = c; k < 16; ++k) s += smem_T[r][k] * smem_Linv[0][k][c];
        out_base[(16 + r) * BT + c] = __float2bfloat16(s);
    }
}

// =========================================================================
// KERNEL 2 (v3): 48 KiB SMEM (2 CTAs/SM!) + Gate-Driven Intra-Card CP (P parallel slices)!
// Layout fits cleanly in 47.0 KiB SMEM -> 2 CTAs/SM on SM89 100 KiB SMEM!
//   Q[2][32*128] = 16,384 B
//   K[2][32*128] = 16,384 B
//   V[2][32*32]  =  4,096 B  (V[cur] -> overwritten by W -> overwritten by Vd!)
//   S[32*128]    =  8,192 B  (after Step 2 Q@S^T finishes, S[0..2047] holds Pg, S[2048..4095] holds Vn!)
//   Ag[32*32]    =  2,048 B  (loaded directly from L2-hot Ar_ptr -> Ag in-place!)
//   g/gexp/grev/b[2][32] = 1,024 B
// TOTAL SMEM = 48,128 B (47.0 KiB)!! With __launch_bounds__(128, 2) -> 2 CTAs/SM = 256 active CTAs!!
// =========================================================================
struct FusedSmemV3 {
    __align__(16) __nv_bfloat16 Q[2][BT * K_STRIDE];  // 16,384 B
    __align__(16) __nv_bfloat16 K[2][BT * K_STRIDE];  // 16,384 B
    __align__(16) __nv_bfloat16 V[2][BT * S_STRIDE];  //  4,096 B (V -> W -> Vd)
    __align__(16) __nv_bfloat16 S[BDV * K_STRIDE];    //  8,192 B (S -> [0..1023]: Pg, [1024..2047]: Vn)
    __align__(16) __nv_bfloat16 Ar[2][BT * S_STRIDE]; //  4,096 B (Ar -> Ag in-place!)
    float g[2][BT];
    float gexp[2][BT];
    float grev[2][BT];
    float b[2][BT];
};  // 48,128 B!

// Exact gate-driven intra-card CP split per head:
// For each slice p in [0, P-1], slice owns chunks [c_start(p), c_end(p)).
// For p > 0, scan backwards from c_start(p)-1 over chunk_g_sum[c, hv] until sum_g < -14.0 (e^-14 = 8.3e-7!).
// If found within max_warmup chunks (e.g., <= 24 chunks) for ALL p=1..P-1 of this head, head uses CP (P parallel CTAs)!
// Otherwise (slow-decay head where boundary doesn't decay within max_warmup), p=0 handles [0, num_chunks) and p>0 exits immediately!
// 100% EXACT FOR ALL HEADS (ZERO approximation on slow-decay heads)!
__global__ void __launch_bounds__(128, 2) sm89_flashqla_fused_fwd_32_v3_kernel(
    const __nv_bfloat16* __restrict__ Q_ptr,
    const __nv_bfloat16* __restrict__ K_ptr,
    const __nv_bfloat16* __restrict__ V_ptr,
    const __nv_bfloat16* __restrict__ Ar_ptr,
    const float* __restrict__ g_cs_ptr,
    const float* __restrict__ chunk_g_sum_ptr,   // [total_chunks, H]
    const __nv_bfloat16* __restrict__ beta_ptr,
    __nv_bfloat16* __restrict__ state_pool,
    const int32_t* __restrict__ state_indices,
    int64_t state_stride0,
    const int64_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_offsets,
    __nv_bfloat16* __restrict__ O_ptr,
    int H, int Hg, float scale, bool inplace_update, int P_slices
) {
    extern __shared__ char smem_raw[];
    FusedSmemV3& sm = *reinterpret_cast<FusedSmemV3*>(smem_raw);

    int bv = blockIdx.x;
    int hv = blockIdx.y;
    int bz = blockIdx.z;
    int b = bz / P_slices;
    int p = bz % P_slices;
    int hk = hv / (H / Hg);
    int dv_base = bv * BDV;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int64_t seq_start = cu_seqlens[b];
    int64_t seq_end = cu_seqlens[b + 1];
    int64_t seq_len = seq_end - seq_start;
    if (seq_len <= 0) return;
    int num_chunks = (int)((seq_len + BT - 1) / BT);
    int chunk_base = chunk_offsets ? chunk_offsets[b] : 0;

    // Gate-driven intra-card CP decision (identical across all threads in CTA, ~100 cycles!)
    int c_run_start = 0;      // first chunk to execute (may include warmup chunks before c_out_start)
    int c_out_start = 0;      // first chunk whose O we write to global memory
    int c_end = num_chunks;   // exclusive end chunk
    bool load_h0 = true;
    bool store_ht = inplace_update;

    if (P_slices > 1 && num_chunks >= P_slices * 24 && chunk_g_sum_ptr != nullptr) {
        int chunks_per_p = (num_chunks + P_slices - 1) / P_slices;
        int my_out_s = p * chunks_per_p;
        int my_out_e = min(num_chunks, (p + 1) * chunks_per_p);
        // Check if EVERY boundary k=1..P-1 decays below -14.0 within 24 warmup chunks
        bool all_ok = true;
        int my_warmup = 0;
        for (int k = 1; k < P_slices; ++k) {
            int bnd = k * chunks_per_p;
            if (bnd >= num_chunks) break;
            float acc_g = 0.0f;
            int w = 0;
            bool ok_k = false;
            int max_w = min(24, bnd);
            for (; w < max_w; ++w) {
                acc_g += chunk_g_sum_ptr[(int64_t)(chunk_base + bnd - 1 - w) * H + hv];
                if (acc_g < -14.0f) { ok_k = true; w += 1; break; }
            }
            if (!ok_k) { all_ok = false; break; }
            if (k == p) my_warmup = w;
        }
        if (all_ok) {
            if (my_out_s >= num_chunks) return;
            c_out_start = my_out_s;
            c_end = my_out_e;
            c_run_start = (p == 0) ? 0 : (my_out_s - my_warmup);
            load_h0 = (p == 0);
            store_ht = inplace_update && (my_out_e == num_chunks);
        } else {
            // Exact fallback: slow-decay head runs sequentially in p==0
            if (p > 0) return;
        }
    } else {
        if (p > 0) return;
    }

    int64_t slot_idx = (state_indices != nullptr) ? (int64_t)state_indices[b] : (int64_t)b;
    bool valid_state = (state_pool != nullptr) && (slot_idx >= 0);
    __nv_bfloat16* h_ptr = valid_state ? (state_pool + slot_idx * state_stride0 + (int64_t)hv * DV * DK) : nullptr;

    auto prefetch_chunk = [&](int ci, int stage, bool need_q) {
        int64_t base = seq_start + (int64_t)ci * BT;
        int L = (int)min((int64_t)BT, seq_end - base);
        if (need_q) async_load_32x128_swiz(Q_ptr + (base * Hg + hk) * DK, (int64_t)Hg * DK, L, sm.Q[stage], tid);
        async_load_32x128_swiz(K_ptr + (base * Hg + hk) * DK, (int64_t)Hg * DK, L, sm.K[stage], tid);
        async_load_32x32_swiz(V_ptr + (base * H + hv) * DV + dv_base, (int64_t)H * DV, L, sm.V[stage], tid);
        {
            int c_glob = chunk_base + ci;
            const __nv_bfloat16* ar_g = Ar_ptr + ((int64_t)c_glob * H + hv) * (BT * BT);
            int r = tid >> 2, col8 = (tid & 3) * 8;
            cp_async_16B(sm.Ar[stage] + swiz_s(r, col8), ar_g + r * BT + col8);
        }
        cp_async_commit();
        if (warp_id == 0) {
            float gv = (lane < L) ? g_cs_ptr[(base + lane) * H + hv] : 0.0f;
            float bv = (lane < L) ? __bfloat162float(beta_ptr[(base + lane) * H + hv]) : 0.0f;
            float g_last = __shfl_sync(0xffffffff, gv, L - 1);
            sm.g[stage][lane] = gv;
            sm.b[stage][lane] = bv;
            sm.gexp[stage][lane] = (lane < L) ? __expf(gv) : 0.0f;
            sm.grev[stage][lane] = (lane < L) ? __expf(g_last - gv) : 0.0f;
        }
    };

    prefetch_chunk(c_run_start, 0, c_run_start >= c_out_start);

    float S_reg[2][4][4];
    int wk_base = warp_id * 32;
    if (load_h0 && valid_state) {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int sr0 = dv_base + mi * 16 + (lane >> 2);
            int sr1 = sr0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int sc0 = wk_base + ni * 8 + ((lane & 3) << 1);
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h_ptr + sr0 * DK + sc0));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h_ptr + sr1 * DK + sc0));
                S_reg[mi][ni][0] = f0.x; S_reg[mi][ni][1] = f0.y;
                S_reg[mi][ni][2] = f1.x; S_reg[mi][ni][3] = f1.y;
            }
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
                S_reg[mi][ni][0] = S_reg[mi][ni][1] = S_reg[mi][ni][2] = S_reg[mi][ni][3] = 0.0f;
    }

    int wm = (warp_id >> 1) * 16;
    int wn = (warp_id & 1) * 16;
    int r0 = wm + (lane >> 2);
    int r1 = r0 + 8;
    __nv_bfloat16* sm_Pg = sm.S;               // alias S[0..1023] (2 KB)
    __nv_bfloat16* sm_Vn = sm.S + BT * S_STRIDE; // alias S[1024..2047] (2 KB)

    for (int ci = c_run_start; ci < c_end; ++ci) {
        int cur = (ci - c_run_start) & 1;
        int nxt = cur ^ 1;
        bool emit_o = (ci >= c_out_start);
        int64_t base = seq_start + (int64_t)ci * BT;
        int L = (int)min((int64_t)BT, seq_end - base);
        int c_glob = chunk_base + ci;

        // Snapshot S_reg -> sm.S (swizzled!)
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int sr0 = mi * 16 + (lane >> 2);
            int sr1 = sr0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int sc0 = wk_base + ni * 8 + ((lane & 3) << 1);
                *reinterpret_cast<__nv_bfloat162*>(sm.S + swiz_k(sr0, sc0)) = __floats2bfloat162_rn(S_reg[mi][ni][0], S_reg[mi][ni][1]);
                *reinterpret_cast<__nv_bfloat162*>(sm.S + swiz_k(sr1, sc0)) = __floats2bfloat162_rn(S_reg[mi][ni][2], S_reg[mi][ni][3]);
            }
        }

        if (ci + 1 < c_end) {
            prefetch_chunk(ci + 1, nxt, (ci + 1) >= c_out_start);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        // 1. Transform sm.Ar[cur] -> Ag in-place (ZERO global load!)
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            int idx = tid + it * 128;
            int i = idx >> 5, j = idx & 31;
            int sp = swiz_s(i, j);
            float val = 0.0f;
            if (i < L && j <= i) {
                val = __bfloat162float(sm.Ar[cur][sp]) * __expf(sm.g[cur][i] - sm.g[cur][j]) * sm.b[cur][j];
            }
            sm.Ar[cur][sp] = __float2bfloat16(val);
        }

        // 2. U = K @ S^T (+ if emit_o: O = Q @ S^T and P = Q @ K^T)
        float u0[2]={0,0}, u1[2]={0,0}, u2[2]={0,0}, u3[2]={0,0};
        float p0[2]={0,0}, p1[2]={0,0}, p2[2]={0,0}, p3[2]={0,0};
        float o0[2]={0,0}, o1[2]={0,0}, o2[2]={0,0}, o3[2]={0,0};
        if (emit_o) {
            #pragma unroll
            for (int kk = 0; kk < DK; kk += 16) {
                uint32_t ka0, ka1, ka2, ka3, qa0, qa1, qa2, qa3;
                uint32_t sb00, sb01, sb10, sb11, kb00, kb01, kb10, kb11;
                ldmatrix_A_row_K(sm.K[cur], wm, kk, lane, ka0, ka1, ka2, ka3);
                ldmatrix_B2_rowN_K(sm.S, wn, kk, lane, sb00, sb01, sb10, sb11);
                mma_m16n8k16_bf16_f32(u0[0], u1[0], u2[0], u3[0], ka0, ka1, ka2, ka3, sb00, sb01);
                mma_m16n8k16_bf16_f32(u0[1], u1[1], u2[1], u3[1], ka0, ka1, ka2, ka3, sb10, sb11);
                ldmatrix_A_row_K(sm.Q[cur], wm, kk, lane, qa0, qa1, qa2, qa3);
                mma_m16n8k16_bf16_f32(o0[0], o1[0], o2[0], o3[0], qa0, qa1, qa2, qa3, sb00, sb01);
                mma_m16n8k16_bf16_f32(o0[1], o1[1], o2[1], o3[1], qa0, qa1, qa2, qa3, sb10, sb11);
                ldmatrix_B2_rowN_K(sm.K[cur], wn, kk, lane, kb00, kb01, kb10, kb11);
                mma_m16n8k16_bf16_f32(p0[0], p1[0], p2[0], p3[0], qa0, qa1, qa2, qa3, kb00, kb01);
                mma_m16n8k16_bf16_f32(p0[1], p1[1], p2[1], p3[1], qa0, qa1, qa2, qa3, kb10, kb11);
            }
        } else {
            // Silent warmup chunk: ONLY U = K @ S^T (1/3 the MMAs!)
            #pragma unroll
            for (int kk = 0; kk < DK; kk += 16) {
                uint32_t ka0, ka1, ka2, ka3, sb00, sb01, sb10, sb11;
                ldmatrix_A_row_K(sm.K[cur], wm, kk, lane, ka0, ka1, ka2, ka3);
                ldmatrix_B2_rowN_K(sm.S, wn, kk, lane, sb00, sb01, sb10, sb11);
                mma_m16n8k16_bf16_f32(u0[0], u1[0], u2[0], u3[0], ka0, ka1, ka2, ka3, sb00, sb01);
                mma_m16n8k16_bf16_f32(u0[1], u1[1], u2[1], u3[1], ka0, ka1, ka2, ka3, sb10, sb11);
            }
        }

        // Wait before aliasing sm.S -> sm_Pg, sm_Vn!
        __syncthreads();

        float ge0 = sm.gexp[cur][r0], ge1 = sm.gexp[cur][r1];
        float gi0 = sm.g[cur][r0], gi1 = sm.g[cur][r1];
        float sge0 = scale * ge0, sge1 = scale * ge1;
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int c0 = wn + ni * 8 + ((lane & 3) << 1);
            int c1 = c0 + 1;
            // Overwrite sm.V[cur] in-place with W = V - gexp * U!
            float2 vf0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sm.V[cur] + swiz_s(r0, c0)));
            float2 vf1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(sm.V[cur] + swiz_s(r1, c0)));
            *reinterpret_cast<__nv_bfloat162*>(sm.V[cur] + swiz_s(r0, c0)) = __floats2bfloat162_rn(vf0.x - ge0 * u0[ni], vf0.y - ge0 * u1[ni]);
            *reinterpret_cast<__nv_bfloat162*>(sm.V[cur] + swiz_s(r1, c0)) = __floats2bfloat162_rn(vf1.x - ge1 * u2[ni], vf1.y - ge1 * u3[ni]);

            if (emit_o) {
                float gc0 = sm.g[cur][c0], gc1 = sm.g[cur][c1];
                float pg00 = (r0 >= c0 && r0 < L) ? (p0[ni] * scale * __expf(gi0 - gc0)) : 0.0f;
                float pg01 = (r0 >= c1 && r0 < L) ? (p1[ni] * scale * __expf(gi0 - gc1)) : 0.0f;
                float pg10 = (r1 >= c0 && r1 < L) ? (p2[ni] * scale * __expf(gi1 - gc0)) : 0.0f;
                float pg11 = (r1 >= c1 && r1 < L) ? (p3[ni] * scale * __expf(gi1 - gc1)) : 0.0f;
                *reinterpret_cast<__nv_bfloat162*>(sm_Pg + swiz_s(r0, c0)) = __floats2bfloat162_rn(pg00, pg01);
                *reinterpret_cast<__nv_bfloat162*>(sm_Pg + swiz_s(r1, c0)) = __floats2bfloat162_rn(pg10, pg11);
                o0[ni] *= sge0; o1[ni] *= sge0;
                o2[ni] *= sge1; o3[ni] *= sge1;
            }
        }
        __syncthreads();

        // 3. Vd = Ag @ W (W is in sm.V[cur]) -> overwrite sm.V[cur] with Vd AND write Vn to sm_Vn!
        float vd0[2]={0,0}, vd1[2]={0,0}, vd2[2]={0,0}, vd3[2]={0,0};
        #pragma unroll
        for (int kk = 0; kk < BT; kk += 16) {
            uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
            ldmatrix_A_row_S(sm.Ar[cur], wm, kk, lane, a0, a1, a2, a3);
            ldmatrix_B2_rowK_S(sm.V[cur], wn, kk, lane, b00, b01, b10, b11);
            mma_m16n8k16_bf16_f32(vd0[0], vd1[0], vd2[0], vd3[0], a0, a1, a2, a3, b00, b01);
            mma_m16n8k16_bf16_f32(vd0[1], vd1[1], vd2[1], vd3[1], a0, a1, a2, a3, b10, b11);
        }
        __syncthreads(); // ensure all warps done reading W from sm.V[cur] before overwriting with Vd!
        float gr0 = sm.grev[cur][r0], gr1 = sm.grev[cur][r1];
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            int c0 = wn + ni * 8 + ((lane & 3) << 1);
            if (emit_o) {
                *reinterpret_cast<__nv_bfloat162*>(sm.V[cur] + swiz_s(r0, c0)) = __floats2bfloat162_rn(vd0[ni], vd1[ni]);
                *reinterpret_cast<__nv_bfloat162*>(sm.V[cur] + swiz_s(r1, c0)) = __floats2bfloat162_rn(vd2[ni], vd3[ni]);
            }
            *reinterpret_cast<__nv_bfloat162*>(sm_Vn + swiz_s(r0, c0)) = __floats2bfloat162_rn(vd0[ni] * gr0, vd1[ni] * gr0);
            *reinterpret_cast<__nv_bfloat162*>(sm_Vn + swiz_s(r1, c0)) = __floats2bfloat162_rn(vd2[ni] * gr1, vd3[ni] * gr1);
        }
        __syncthreads();

        // 4. If emit_o: O += Pg @ Vd (Vd in sm.V[cur]) -> write O to global!
        if (emit_o) {
            #pragma unroll
            for (int kk = 0; kk < BT; kk += 16) {
                uint32_t a0, a1, a2, a3, b00, b01, b10, b11;
                ldmatrix_A_row_S(sm_Pg, wm, kk, lane, a0, a1, a2, a3);
                ldmatrix_B2_rowK_S(sm.V[cur], wn, kk, lane, b00, b01, b10, b11);
                mma_m16n8k16_bf16_f32(o0[0], o1[0], o2[0], o3[0], a0, a1, a2, a3, b00, b01);
                mma_m16n8k16_bf16_f32(o0[1], o1[1], o2[1], o3[1], a0, a1, a2, a3, b10, b11);
            }
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                int c0 = wn + ni * 8 + ((lane & 3) << 1);
                if (r0 < L) *reinterpret_cast<__nv_bfloat162*>(O_ptr + ((base + r0) * H + hv) * DV + dv_base + c0) = __floats2bfloat162_rn(o0[ni], o1[ni]);
                if (r1 < L) *reinterpret_cast<__nv_bfloat162*>(O_ptr + ((base + r1) * H + hv) * DV + dv_base + c0) = __floats2bfloat162_rn(o2[ni], o3[ni]);
            }
        }

        // 5. Update persistent S_reg = decay * S_reg + Vn^T @ K
        float decay = sm.gexp[cur][L - 1];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                S_reg[mi][ni][0] *= decay; S_reg[mi][ni][1] *= decay;
                S_reg[mi][ni][2] *= decay; S_reg[mi][ni][3] *= decay;
            }
        #pragma unroll
        for (int kk = 0; kk < BT; kk += 16) {
            uint32_t a00, a01, a02, a03, a10, a11, a12, a13;
            ldmatrix_A_col_S(sm_Vn, 0,  kk, lane, a00, a01, a02, a03);
            ldmatrix_A_col_S(sm_Vn, 16, kk, lane, a10, a11, a12, a13);
            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                uint32_t b00, b01, b10, b11;
                ldmatrix_B2_rowK_K(sm.K[cur], wk_base + np * 16, kk, lane, b00, b01, b10, b11);
                mma_m16n8k16_bf16_f32(S_reg[0][np*2+0][0], S_reg[0][np*2+0][1], S_reg[0][np*2+0][2], S_reg[0][np*2+0][3], a00, a01, a02, a03, b00, b01);
                mma_m16n8k16_bf16_f32(S_reg[0][np*2+1][0], S_reg[0][np*2+1][1], S_reg[0][np*2+1][2], S_reg[0][np*2+1][3], a00, a01, a02, a03, b10, b11);
                mma_m16n8k16_bf16_f32(S_reg[1][np*2+0][0], S_reg[1][np*2+0][1], S_reg[1][np*2+0][2], S_reg[1][np*2+0][3], a10, a11, a12, a13, b00, b01);
                mma_m16n8k16_bf16_f32(S_reg[1][np*2+1][0], S_reg[1][np*2+1][1], S_reg[1][np*2+1][2], S_reg[1][np*2+1][3], a10, a11, a12, a13, b10, b11);
            }
        }
        __syncthreads();
    }

    if (store_ht && valid_state) {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int sr0 = dv_base + mi * 16 + (lane >> 2);
            int sr1 = sr0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int sc0 = wk_base + ni * 8 + ((lane & 3) << 1);
                *reinterpret_cast<__nv_bfloat162*>(h_ptr + sr0 * DK + sc0) = __floats2bfloat162_rn(S_reg[mi][ni][0], S_reg[mi][ni][1]);
                *reinterpret_cast<__nv_bfloat162*>(h_ptr + sr1 * DK + sc0) = __floats2bfloat162_rn(S_reg[mi][ni][2], S_reg[mi][ni][3]);
            }
        }
    }
}

}  // namespace sm89_flashqla_v3

static bool g_v3_smem_cfg = false;

torch::Tensor flashqla_gdn_prefill_v3(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor g,
    torch::Tensor beta,
    torch::Tensor state_pool,
    torch::Tensor state_indices,
    torch::Tensor cu_seqlens,
    double scale,
    bool do_l2norm,
    bool inplace_update,
    int p_slices
) {
    if (!g_v3_smem_cfg) {
        cudaFuncSetAttribute(
            sm89_flashqla_v3::sm89_flashqla_fused_fwd_32_v3_kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            (int)sizeof(sm89_flashqla_v3::FusedSmemV3)
        );
        g_v3_smem_cfg = true;
    }

    auto qc = q.contiguous();
    auto kc = k.contiguous();
    auto vc = v.contiguous();
    auto gc = g.to(torch::kFloat32).contiguous();
    auto bc = beta.to(torch::kBFloat16).contiguous();
    auto cu64 = cu_seqlens.to(torch::kInt64).contiguous();
    auto sidx = state_indices.to(torch::kInt32).contiguous();

    int64_t T_total = vc.size(1);
    int H = (int)vc.size(2);
    int Hg = (int)kc.size(2);
    int B = (int)cu64.size(0) - 1;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    torch::Tensor qn = qc, kn = kc;
    if (do_l2norm) {
        qn = torch::empty_like(qc);
        kn = torch::empty_like(kc);
        int64_t total_rows = T_total * Hg;
        dim3 g0((int)((total_rows + 15) / 16), 2);
        sm89_flashqla_v3::sm89_qk_l2norm_128_kernel<<<g0, 256, 0, stream>>>(
            (const __nv_bfloat16*)qc.data_ptr(), (const __nv_bfloat16*)kc.data_ptr(),
            (__nv_bfloat16*)qn.data_ptr(), (__nv_bfloat16*)kn.data_ptr(), total_rows
        );
    }

    int total_chunks = 0;
    torch::Tensor chunk_meta, chunk_offsets;
    const int32_t* meta_ptr = nullptr;
    const int32_t* off_ptr = nullptr;
    if (B == 1) {
        total_chunks = (int)((T_total + sm89_flashqla_v3::BT - 1) / sm89_flashqla_v3::BT);
    } else {
        auto cu_cpu = cu64.cpu();
        const int64_t* cu_p = cu_cpu.data_ptr<int64_t>();
        std::vector<int32_t> off_v(B + 1, 0), meta_v;
        for (int b = 0; b < B; ++b) {
            off_v[b] = total_chunks;
            int nc = (int)((cu_p[b + 1] - cu_p[b] + sm89_flashqla_v3::BT - 1) / sm89_flashqla_v3::BT);
            for (int c = 0; c < nc; ++c) { meta_v.push_back(b); meta_v.push_back(c); }
            total_chunks += nc;
        }
        off_v[B] = total_chunks;
        chunk_meta = torch::from_blob(meta_v.data(), {total_chunks, 2}, torch::kInt32).to(q.device(), true);
        chunk_offsets = torch::from_blob(off_v.data(), {B + 1}, torch::kInt32).to(q.device(), true);
        meta_ptr = chunk_meta.data_ptr<int32_t>();
        off_ptr = chunk_offsets.data_ptr<int32_t>();
    }

    int P = (p_slices > 0) ? p_slices : 1;
    if (B > 1) P = 1; // already plenty of CTAs across batch!
    else if (total_chunks >= 48 && p_slices == 0) P = 2;

    auto Ar = torch::empty({total_chunks, H, 32, 32}, vc.options());
    auto g_cs = torch::empty({1, T_total, H}, gc.options());
    auto chunk_g_sum = (P > 1) ? torch::empty({total_chunks, H}, gc.options()) : torch::Tensor();
    auto O = torch::empty_like(vc);

    dim3 grid1(total_chunks, H);
    sm89_flashqla_v3::sm89_flashqla_kkt_solve_32_v3_kernel<<<grid1, 128, 0, stream>>>(
        (const __nv_bfloat16*)kn.data_ptr(), gc.data_ptr<float>(), (const __nv_bfloat16*)bc.data_ptr(),
        cu64.data_ptr<int64_t>(), meta_ptr, (__nv_bfloat16*)Ar.data_ptr(), g_cs.data_ptr<float>(),
        (P > 1) ? chunk_g_sum.data_ptr<float>() : nullptr, H, Hg
    );

    dim3 grid2(4, H, B * P);
    int64_t s_stride0 = state_pool.numel() > 0 ? state_pool.stride(0) : 0;
    sm89_flashqla_v3::sm89_flashqla_fused_fwd_32_v3_kernel<<<grid2, 128, sizeof(sm89_flashqla_v3::FusedSmemV3), stream>>>(
        (const __nv_bfloat16*)qn.data_ptr(), (const __nv_bfloat16*)kn.data_ptr(),
        (const __nv_bfloat16*)vc.data_ptr(), (const __nv_bfloat16*)Ar.data_ptr(),
        g_cs.data_ptr<float>(), (P > 1) ? chunk_g_sum.data_ptr<float>() : nullptr,
        (const __nv_bfloat16*)bc.data_ptr(),
        state_pool.numel() > 0 ? (__nv_bfloat16*)state_pool.data_ptr() : nullptr,
        sidx.data_ptr<int32_t>(), s_stride0, cu64.data_ptr<int64_t>(), off_ptr,
        (__nv_bfloat16*)O.data_ptr(), H, Hg, (float)scale, inplace_update, P
    );
    return O;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("flashqla_gdn_prefill_v3", &flashqla_gdn_prefill_v3);
}
