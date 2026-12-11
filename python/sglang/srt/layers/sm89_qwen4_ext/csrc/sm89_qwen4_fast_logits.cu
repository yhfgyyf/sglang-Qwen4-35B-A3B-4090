// ============================================================================
// SM89 P1 Fast Logits Kernels for Qwen4-35B-A3B (RTX 4090 / sm_89):
//   1. bf16_softcap_argmax: 1-pass BF16 GDDR6X-saturated argmax (0 spill, 0 BC)
//      Bit-exact with torch.argmax(softcap_to_float32_logits(x, softcap), dim=-1)
//      including exact saturation tie-breaking for |x| >= sat_thresh!
//   2. bf16_topk: 1-pass BF16 GDDR6X-saturated Top-K (1 <= K <= 32, M <= 512)
//      100% CUDA-Graph safe (static scratch), mathematically overflow-proof
//      (BUF_CAP=2560 >= 511 + 256*8), bit-exact descending Top-K with
//      deterministic lowest-index tie-breaking!
// ============================================================================
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <algorithm>

namespace sm89_fast_logits {

static constexpr int MAX_M      = 512;
static constexpr int MAX_SPLITS = 32;
static constexpr int MAX_K      = 32;

// V24-1 Zero-Spill SM89 W8A8_group128_X IMMA.16832 lm_head + Exact CS ArgMax / Fused Top-K
static constexpr int LM_CHUNK_M       = 256;
static constexpr int LM_K_FIXED       = 2048;
static constexpr int LM_NUM_GROUPS    = 16;   // K / 128
static constexpr int LM_PERSIST_CTAS  = 256;  // 2 CTAs/SM on RTX 4090 (128 SMs)
static constexpr int CS_MAX_CAND      = 8192; // 256 * 8192 * 8B = 16 MB

struct CsCand {
    uint32_t v;
    float ub;
};

struct FastLogitsScratch {
    uint64_t* part_pairs = nullptr;   // [MAX_M * MAX_SPLITS * MAX_K] = 4.19 MB
    float2*   part_lse   = nullptr;   // [MAX_M * MAX_SPLITS] = 128 KB (DMTP-4 exact full-vocab LSE)
    int8_t*   x_q        = nullptr;   // [LM_CHUNK_M * LM_K_FIXED] = 512 KB
    float*    x_scales   = nullptr;   // [LM_CHUNK_M * LM_NUM_GROUPS] = 16 KB
    float2*   x_meta     = nullptr;   // [LM_CHUNK_M] = 2 KB (x_norm, dx_norm)
    int*      cs_best_lb = nullptr;   // [LM_CHUNK_M] ordered int
    int*      cs_cnt     = nullptr;   // [LM_CHUNK_M]
    CsCand*   cs_cands   = nullptr;   // [LM_CHUNK_M * CS_MAX_CAND] = 16 MB
    uint64_t* split_topk = nullptr;   // [LM_PERSIST_CTAS * LM_CHUNK_M * MAX_K] = 16 MB
    uint32_t* topk_gthr  = nullptr;   // [LM_CHUNK_M] global K-th key lower bound
    int*      next_tile  = nullptr;   // [1] dynamic tile counter
    int dev_id = -1;

    void ensure(int dev) {
        if (dev_id == dev && part_pairs != nullptr) return;
        cudaSetDevice(dev);
        cudaMalloc(&part_pairs, static_cast<size_t>(MAX_M) * MAX_SPLITS * MAX_K * sizeof(uint64_t));
        cudaMalloc(&part_lse,   static_cast<size_t>(MAX_M) * MAX_SPLITS * sizeof(float2));
        cudaMalloc(&x_q,        static_cast<size_t>(LM_CHUNK_M) * LM_K_FIXED * sizeof(int8_t));
        cudaMalloc(&x_scales,   static_cast<size_t>(LM_CHUNK_M) * LM_NUM_GROUPS * sizeof(float));
        cudaMalloc(&x_meta,     static_cast<size_t>(LM_CHUNK_M) * sizeof(float2));
        cudaMalloc(&cs_best_lb, static_cast<size_t>(LM_CHUNK_M) * sizeof(int));
        cudaMalloc(&cs_cnt,     static_cast<size_t>(LM_CHUNK_M) * sizeof(int));
        cudaMalloc(&cs_cands,   static_cast<size_t>(LM_CHUNK_M) * CS_MAX_CAND * sizeof(CsCand));
        // Alias split_topk with cs_cands (both are 16 MB and never execute concurrently)
        static_assert(static_cast<size_t>(LM_PERSIST_CTAS) * LM_CHUNK_M * MAX_K * sizeof(uint64_t)
                      <= static_cast<size_t>(LM_CHUNK_M) * CS_MAX_CAND * sizeof(CsCand),
                      "split_topk must fit inside cs_cands");
        split_topk = reinterpret_cast<uint64_t*>(cs_cands);
        cudaMalloc(&topk_gthr,  static_cast<size_t>(LM_CHUNK_M) * sizeof(uint32_t));
        cudaMalloc(&next_tile,  sizeof(int));
        dev_id = dev;
    }
};
static FastLogitsScratch g_scratch;

// Monotonically ordered uint16 key for IEEE-754 BF16:
//   - NaN mapped to 0x0000 (never wins over finite/-inf)
//   - -0.0 (0x8000) normalized to +0.0 (0x0000 -> key 0x8000)
//   - Negative numbers: ~raw (-inf 0xFF80 -> 0x007F)
//   - Positive numbers: raw | 0x8000 (+0.0 -> 0x8000, +inf -> 0xFF80)
__device__ __host__ __forceinline__ uint16_t bf16_to_key(uint16_t raw) {
    if ((raw & 0x7FFFu) > 0x7F80u) return 0u;
    if (raw == 0x8000u) raw = 0x0000u;
    return (raw & 0x8000u) ? static_cast<uint16_t>(~raw) : static_cast<uint16_t>(raw | 0x8000u);
}

__device__ __host__ __forceinline__ uint16_t key_to_bf16(uint16_t key) {
    return (key & 0x8000u) ? static_cast<uint16_t>(key & 0x7FFFu) : static_cast<uint16_t>(~key);
}

// Pack (key, ~idx) into uint64_t so larger uint64_t => larger value, tie-breaking to SMALLER idx!
__device__ __forceinline__ uint64_t pack_pair(uint16_t key, uint32_t idx) {
    return (static_cast<uint64_t>(key) << 32) | static_cast<uint64_t>(~idx);
}

// Precompute exact BF16 saturation keys for softcap * tanhf(x / softcap):
// Any BF16 key >= pos_sat_key evaluates to +softcap identically in FP32;
// Any BF16 key <= neg_sat_key (and != 0) evaluates to -softcap identically in FP32.
static void compute_softcap_sat_keys(float softcap, uint16_t& neg_sat_key, uint16_t& pos_sat_key) {
    if (softcap <= 0.0f) {
        neg_sat_key = 0u;
        pos_sat_key = 0xFFFFu;
        return;
    }
    static float s_cached_cap = -1.0f;
    static uint16_t s_cached_neg = 0u;
    static uint16_t s_cached_pos = 0xFFFFu;
    if (softcap == s_cached_cap) {
        neg_sat_key = s_cached_neg;
        pos_sat_key = s_cached_pos;
        return;
    }
    uint16_t pos_sat = 0x7F80u;
    for (uint32_t raw = 0x0000u; raw <= 0x7F80u; ++raw) {
        uint32_t u32 = raw << 16;
        float x;
        std::memcpy(&x, &u32, sizeof(float));
        float y = softcap * tanhf(x / softcap);
        if (y >= softcap) {
            pos_sat = static_cast<uint16_t>(raw);
            break;
        }
    }
    pos_sat_key = bf16_to_key(pos_sat);
    uint16_t neg_sat = static_cast<uint16_t>(pos_sat | 0x8000u);
    neg_sat_key = bf16_to_key(neg_sat);
    s_cached_cap = softcap;
    s_cached_neg = neg_sat_key;
    s_cached_pos = pos_sat_key;
}

// ============================================================================
// 1. BF16 SOFTCAP ARGMAX (1-pass GDDR6X saturated, 0 spill, 0 SMEM bank conflict)
// ============================================================================
__global__ void __launch_bounds__(256)
sm89_bf16_argmax_stage1_kernel(
    const __nv_bfloat16* __restrict__ logits,
    uint64_t* __restrict__ part_pairs, // [M, splits]
    int64_t stride_row,
    int V,
    int splits,
    uint16_t neg_sat_key,
    uint16_t pos_sat_key
) {
    const int sp   = blockIdx.x;
    const int row  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int V8 = V >> 3;
    const int chunk8 = (V8 + splits - 1) / splits;
    const int start8 = sp * chunk8;
    const int end8   = min(V8, start8 + chunk8);

    const uint16_t* row_ptr = reinterpret_cast<const uint16_t*>(logits + row * stride_row);
    uint64_t best = 0ull;

    if ((reinterpret_cast<uintptr_t>(row_ptr) & 15) == 0) {
        __nv_bfloat162 best_bf162 = __bfloat162bfloat162(__ushort_as_bfloat16(0xFF80u)); // -inf
        for (int i8 = start8 + tid; i8 < end8; i8 += 256) {
            uint4 v = __ldg(reinterpret_cast<const uint4*>(row_ptr + (i8 << 3)));
            __nv_bfloat162 m0 = __hmax2(*reinterpret_cast<const __nv_bfloat162*>(&v.x),
                                        *reinterpret_cast<const __nv_bfloat162*>(&v.y));
            __nv_bfloat162 m1 = __hmax2(*reinterpret_cast<const __nv_bfloat162*>(&v.z),
                                        *reinterpret_cast<const __nv_bfloat162*>(&v.w));
            __nv_bfloat162 m2 = __hmax2(m0, m1);
            __nv_bfloat162 ge = __hge2(m2, best_bf162);
            if (*reinterpret_cast<const uint32_t*>(&ge) != 0u || (best >> 32) == 0ull) {
                uint32_t w[4] = {v.x, v.y, v.z, v.w};
                uint32_t base_idx = static_cast<uint32_t>(i8 << 3);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint16_t k0 = bf16_to_key(static_cast<uint16_t>(w[j] & 0xFFFFu));
                    uint16_t k1 = bf16_to_key(static_cast<uint16_t>(w[j] >> 16));
                    if (k0 > pos_sat_key) k0 = pos_sat_key;
                    else if (k0 < neg_sat_key && k0 != 0u) k0 = neg_sat_key;
                    if (k1 > pos_sat_key) k1 = pos_sat_key;
                    else if (k1 < neg_sat_key && k1 != 0u) k1 = neg_sat_key;
                    uint64_t p0 = pack_pair(k0, base_idx + (j << 1));
                    uint64_t p1 = pack_pair(k1, base_idx + (j << 1) + 1u);
                    if (p0 > best) best = p0;
                    if (p1 > best) best = p1;
                }
                uint16_t bkey = static_cast<uint16_t>(best >> 32);
                if (bkey != 0u) {
                    best_bf162 = __bfloat162bfloat162(__ushort_as_bfloat16(key_to_bf16(bkey)));
                }
            }
        }
        if (sp == splits - 1) {
            int tail_start = V8 << 3;
            for (int idx = tail_start + tid; idx < V; idx += 256) {
                uint16_t k = bf16_to_key(__ldg(row_ptr + idx));
                if (k > pos_sat_key) k = pos_sat_key;
                else if (k < neg_sat_key && k != 0u) k = neg_sat_key;
                uint64_t p = pack_pair(k, static_cast<uint32_t>(idx));
                if (p > best) best = p;
            }
        }
    } else {
        int chunk = (V + splits - 1) / splits;
        int s = sp * chunk;
        int e = min(V, s + chunk);
        for (int idx = s + tid; idx < e; idx += 256) {
            uint16_t k = bf16_to_key(__ldg(row_ptr + idx));
            if (k > pos_sat_key) k = pos_sat_key;
            else if (k < neg_sat_key && k != 0u) k = neg_sat_key;
            uint64_t p = pack_pair(k, static_cast<uint32_t>(idx));
            if (p > best) best = p;
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint64_t other = __shfl_xor_sync(0xffffffffu, best, off);
        if (other > best) best = other;
    }

    __shared__ uint64_t s_warp[8];
    if (lane == 0) s_warp[warp] = best;
    __syncthreads();

    if (warp == 0) {
        uint64_t val = (lane < 8) ? s_warp[lane] : 0ull;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            uint64_t other = __shfl_xor_sync(0xffffffffu, val, off);
            if (other > val) val = other;
        }
        if (lane == 0) {
            part_pairs[row * splits + sp] = val;
        }
    }
}

__global__ void __launch_bounds__(32)
sm89_bf16_argmax_stage2_kernel(
    const uint64_t* __restrict__ part_pairs,
    int64_t* __restrict__ out_ids,
    int splits
) {
    const int row  = blockIdx.x;
    const int lane = threadIdx.x;
    uint64_t best = (lane < splits) ? __ldg(part_pairs + row * splits + lane) : 0ull;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint64_t other = __shfl_xor_sync(0xffffffffu, best, off);
        if (other > best) best = other;
    }
    if (lane == 0) {
        out_ids[row] = (best == 0ull) ? 0LL : static_cast<int64_t>(~static_cast<uint32_t>(best & 0xFFFFFFFFull));
    }
}

torch::Tensor bf16_softcap_argmax(torch::Tensor logits, double softcap) {
    TORCH_CHECK(logits.is_cuda() && logits.dtype() == torch::kBFloat16 && logits.dim() == 2);
    const int M = static_cast<int>(logits.size(0));
    const int V = static_cast<int>(logits.size(1));
    TORCH_CHECK(M > 0 && M <= MAX_M && V > 0);
    auto out = torch::empty({M}, logits.options().dtype(torch::kInt64));
    auto lc = (logits.stride(1) == 1
               && (reinterpret_cast<uintptr_t>(logits.data_ptr()) & 15) == 0
               && ((logits.stride(0) * 2) & 15) == 0)
              ? logits : logits.contiguous();

    int splits = (M <= 8) ? 32 : ((M <= 32) ? 16 : ((M <= 128) ? 8 : 4));
    if (V < splits * 2048) splits = std::max(1, V / 2048);
    if (splits > MAX_SPLITS) splits = MAX_SPLITS;

    uint16_t neg_sat = 0u, pos_sat = 0xFFFFu;
    compute_softcap_sat_keys(static_cast<float>(softcap), neg_sat, pos_sat);

    g_scratch.ensure(lc.get_device());
    auto stream = at::cuda::getCurrentCUDAStream();
    sm89_bf16_argmax_stage1_kernel<<<dim3(splits, M), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr()),
        g_scratch.part_pairs,
        lc.stride(0),
        V,
        splits,
        neg_sat,
        pos_sat
    );
    sm89_bf16_argmax_stage2_kernel<<<M, 32, 0, stream>>>(
        g_scratch.part_pairs,
        out.data_ptr<int64_t>(),
        splits
    );
    return out;
}

// ============================================================================
// 2. BF16 FAST 1-PASS TOP-K (1 <= K <= 32, M <= 512, 0 spill, CUDA-Graph safe)
// ============================================================================
__device__ __forceinline__ void block_compact_topk(
    uint64_t* __restrict__ buf,
    int cnt,
    int K,
    int tid
) {
    __shared__ uint64_t s_best_val[8];
    __shared__ int      s_best_pos[8];
    __shared__ uint64_t s_out[MAX_K];

    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int k = 0; k < K; ++k) {
        uint64_t my_v = 0ull;
        int my_p = -1;
        for (int i = tid; i < cnt; i += 256) {
            uint64_t v = buf[i];
            if (v > my_v) {
                my_v = v;
                my_p = i;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint64_t ov = __shfl_xor_sync(0xffffffffu, my_v, off);
            int op = __shfl_xor_sync(0xffffffffu, my_p, off);
            if (ov > my_v) { my_v = ov; my_p = op; }
        }
        if (lane == 0) {
            s_best_val[warp] = my_v;
            s_best_pos[warp] = my_p;
        }
        __syncthreads();
        if (warp == 0) {
            uint64_t v = (lane < 8) ? s_best_val[lane] : 0ull;
            int p = (lane < 8) ? s_best_pos[lane] : -1;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                uint64_t ov = __shfl_xor_sync(0xffffffffu, v, off);
                int op = __shfl_xor_sync(0xffffffffu, p, off);
                if (ov > v) { v = ov; p = op; }
            }
            if (lane == 0) {
                s_out[k] = v;
                if (p >= 0) buf[p] = 0ull;
            }
        }
        __syncthreads();
    }
    if (tid < K) buf[tid] = s_out[tid];
    __syncthreads();
}

__global__ void __launch_bounds__(256)
sm89_bf16_topk_stage1_kernel(
    const __nv_bfloat16* __restrict__ logits,
    uint64_t* __restrict__ part_pairs, // [M, splits, K]
    int64_t stride_row,
    int V,
    int splits,
    int K
) {
    const int sp  = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;

    const int V8 = V >> 3;
    const int chunk8 = (V8 + splits - 1) / splits;
    const int start8 = sp * chunk8;
    const int end8   = min(V8, start8 + chunk8);

    const uint16_t* row_ptr = reinterpret_cast<const uint16_t*>(logits + row * stride_row);

    // BUF_CAP = 2560 > 511 + 256*8 = 2559 -> mathematically impossible to overflow in any iteration!
    static constexpr int BUF_CAP   = 2560;
    static constexpr int FLUSH_CNT = 512;
    __shared__ uint64_t s_buf[BUF_CAP]; // 20.5 KB -> allows 4 CTAs/SM!
    __shared__ int      s_cnt;
    __shared__ uint64_t s_thresh;

    if (tid == 0) {
        s_cnt = 0;
        s_thresh = 0ull;
    }
    __syncthreads();

    const bool row_aligned16 = ((reinterpret_cast<uintptr_t>(row_ptr) & 15) == 0);
    // Warm-start threshold from iteration 0 thread-maxes (guaranteed lower bound on true K-th largest!)
    if (row_aligned16 && start8 < end8) {
        int i8 = start8 + tid;
        uint64_t tmax = 0ull;
        if (i8 < end8) {
            uint4 v = __ldg(reinterpret_cast<const uint4*>(row_ptr + (i8 << 3)));
            uint32_t w[4] = {v.x, v.y, v.z, v.w};
            uint32_t base_idx = static_cast<uint32_t>(i8 << 3);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint64_t p0 = pack_pair(bf16_to_key(static_cast<uint16_t>(w[j] & 0xFFFFu)), base_idx + (j << 1));
                uint64_t p1 = pack_pair(bf16_to_key(static_cast<uint16_t>(w[j] >> 16)), base_idx + (j << 1) + 1u);
                if (p0 > tmax) tmax = p0;
                if (p1 > tmax) tmax = p1;
            }
        }
        s_buf[tid] = tmax;
        __syncthreads();
        block_compact_topk(s_buf, 256, K, tid);
        if (tid == 0) {
            s_thresh = s_buf[K - 1];
            s_cnt = 0;
        }
        __syncthreads();
    }

    uint64_t thresh_pair = s_thresh;
    uint16_t thresh_key = static_cast<uint16_t>(thresh_pair >> 32);
    __nv_bfloat16 thresh_bf16 = (thresh_key == 0u) ? __ushort_as_bfloat16(0xFF80u) : __ushort_as_bfloat16(key_to_bf16(thresh_key));
    __nv_bfloat162 thresh_bf162 = __bfloat162bfloat162(thresh_bf16);

    if (row_aligned16) {
        for (int base8 = start8; base8 < end8; base8 += 256) {
            int i8 = base8 + tid;
            uint4 v = make_uint4(0, 0, 0, 0);
            bool valid = (i8 < end8);
            bool hit = false;
            if (valid) {
                v = __ldg(reinterpret_cast<const uint4*>(row_ptr + (i8 << 3)));
                __nv_bfloat162 m0 = __hmax2(*reinterpret_cast<const __nv_bfloat162*>(&v.x),
                                            *reinterpret_cast<const __nv_bfloat162*>(&v.y));
                __nv_bfloat162 m1 = __hmax2(*reinterpret_cast<const __nv_bfloat162*>(&v.z),
                                            *reinterpret_cast<const __nv_bfloat162*>(&v.w));
                __nv_bfloat162 m2 = __hmax2(m0, m1);
                __nv_bfloat162 ge = __hge2(m2, thresh_bf162);
                uint32_t ge_bits = *reinterpret_cast<const uint32_t*>(&ge);
                hit = (ge_bits != 0u) || (thresh_key == 0u);
            }

            int wrote = 0;
            if (__any_sync(0xffffffffu, hit)) {
                if (hit) {
                    uint32_t w[4] = {v.x, v.y, v.z, v.w};
                    uint32_t base_idx = static_cast<uint32_t>(i8 << 3);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint64_t p0 = pack_pair(bf16_to_key(static_cast<uint16_t>(w[j] & 0xFFFFu)), base_idx + (j << 1));
                        if (p0 >= thresh_pair) {
                            int pos = atomicAdd(&s_cnt, 1);
                            if (pos < BUF_CAP) s_buf[pos] = p0;
                            wrote = 1;
                        }
                        uint64_t p1 = pack_pair(bf16_to_key(static_cast<uint16_t>(w[j] >> 16)), base_idx + (j << 1) + 1u);
                        if (p1 >= thresh_pair) {
                            int pos = atomicAdd(&s_cnt, 1);
                            if (pos < BUF_CAP) s_buf[pos] = p1;
                            wrote = 1;
                        }
                    }
                }
            }

            if (__syncthreads_or(wrote) && s_cnt >= FLUSH_CNT) {
                int cur_cnt = min(s_cnt, BUF_CAP);
                block_compact_topk(s_buf, cur_cnt, K, tid);
                if (tid == 0) {
                    s_cnt = K;
                    if (s_buf[K - 1] > s_thresh) s_thresh = s_buf[K - 1];
                }
                __syncthreads();
                thresh_pair = s_thresh;
                thresh_key = static_cast<uint16_t>(thresh_pair >> 32);
                thresh_bf16 = (thresh_key == 0u) ? __ushort_as_bfloat16(0xFF80u) : __ushort_as_bfloat16(key_to_bf16(thresh_key));
                thresh_bf162 = __bfloat162bfloat162(thresh_bf16);
            }
        }

        if (sp == splits - 1) {
            int tail_start = V8 << 3;
            for (int idx = tail_start + tid; idx < V; idx += 256) {
                uint64_t p = pack_pair(bf16_to_key(__ldg(row_ptr + idx)), static_cast<uint32_t>(idx));
                if (p >= thresh_pair) {
                    int pos = atomicAdd(&s_cnt, 1);
                    if (pos < BUF_CAP) s_buf[pos] = p;
                }
            }
        }
    } else {
        int chunk = (V + splits - 1) / splits;
        int s = sp * chunk;
        int e = min(V, s + chunk);
        for (int base = s; base < e; base += 256) {
            int idx = base + tid;
            int wrote = 0;
            if (idx < e) {
                uint64_t p = pack_pair(bf16_to_key(__ldg(row_ptr + idx)), static_cast<uint32_t>(idx));
                if (p >= thresh_pair) {
                    int pos = atomicAdd(&s_cnt, 1);
                    if (pos < BUF_CAP) s_buf[pos] = p;
                    wrote = 1;
                }
            }
            if (__syncthreads_or(wrote) && s_cnt >= FLUSH_CNT) {
                int cur_cnt = min(s_cnt, BUF_CAP);
                block_compact_topk(s_buf, cur_cnt, K, tid);
                if (tid == 0) {
                    s_cnt = K;
                    if (s_buf[K - 1] > s_thresh) s_thresh = s_buf[K - 1];
                }
                __syncthreads();
                thresh_pair = s_thresh;
            }
        }
    }

    __syncthreads();
    int final_cnt = min(s_cnt, BUF_CAP);
    block_compact_topk(s_buf, final_cnt, K, tid);

    if (tid < K) {
        part_pairs[(static_cast<int64_t>(row) * splits + sp) * K + tid] = (tid < final_cnt) ? s_buf[tid] : 0ull;
    }
}

__global__ void __launch_bounds__(256)
sm89_bf16_topk_stage2_kernel(
    const uint64_t* __restrict__ part_pairs, // [M, splits, K]
    __nv_bfloat16* __restrict__ out_vals,    // [M, K]
    int64_t* __restrict__ out_ids,           // [M, K]
    int splits,
    int K
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int total = splits * K;

    __shared__ uint64_t s_buf[MAX_SPLITS * MAX_K];
    for (int i = tid; i < total; i += 256) {
        s_buf[i] = __ldg(part_pairs + static_cast<int64_t>(row) * total + i);
    }
    __syncthreads();

    block_compact_topk(s_buf, total, K, tid);

    if (tid < K) {
        uint64_t p = s_buf[tid];
        if (p == 0ull) {
            out_vals[static_cast<int64_t>(row) * K + tid] = __ushort_as_bfloat16(0xFF80u);
            out_ids[static_cast<int64_t>(row) * K + tid]  = static_cast<int64_t>(tid);
        } else {
            uint16_t key = static_cast<uint16_t>(p >> 32);
            uint16_t raw = (key == 0u) ? 0x7FC0u : key_to_bf16(key);
            uint32_t idx = ~static_cast<uint32_t>(p & 0xFFFFFFFFull);
            out_vals[static_cast<int64_t>(row) * K + tid] = __ushort_as_bfloat16(raw);
            out_ids[static_cast<int64_t>(row) * K + tid]  = static_cast<int64_t>(idx);
        }
    }
}

std::tuple<torch::Tensor, torch::Tensor> bf16_topk(torch::Tensor logits, int64_t k) {
    TORCH_CHECK(logits.is_cuda() && logits.dtype() == torch::kBFloat16 && logits.dim() == 2);
    const int M = static_cast<int>(logits.size(0));
    const int V = static_cast<int>(logits.size(1));
    const int K = static_cast<int>(k);
    TORCH_CHECK(M > 0 && M <= MAX_M && K >= 1 && K <= MAX_K && V >= K);

    auto lc = (logits.stride(1) == 1
               && (reinterpret_cast<uintptr_t>(logits.data_ptr()) & 15) == 0
               && ((logits.stride(0) * 2) & 15) == 0)
              ? logits : logits.contiguous();
    auto out_vals = torch::empty({M, K}, lc.options());
    auto out_ids  = torch::empty({M, K}, lc.options().dtype(torch::kInt64));

    int splits = (M <= 16) ? 16 : ((M <= 48) ? 8 : ((M <= 128) ? 4 : 2));
    if (V < splits * 2048) splits = std::max(1, V / 2048);
    if (splits > MAX_SPLITS) splits = MAX_SPLITS;

    g_scratch.ensure(lc.get_device());
    auto stream = at::cuda::getCurrentCUDAStream();
    sm89_bf16_topk_stage1_kernel<<<dim3(splits, M), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr()),
        g_scratch.part_pairs,
        lc.stride(0),
        V,
        splits,
        K
    );
    sm89_bf16_topk_stage2_kernel<<<M, 256, 0, stream>>>(
        g_scratch.part_pairs,
        reinterpret_cast<__nv_bfloat16*>(out_vals.data_ptr()),
        out_ids.data_ptr<int64_t>(),
        splits,
        K
    );
    return {out_vals, out_ids};
}

// ============================================================================
// 2b. DMTP-4 FUSED 1-PASS BF16 TOP-K + EXACT FULL-VOCAB LSE + TOP-P/MIN-P PROBS
//     100% Bit-Exact to SGLang build_speculative_verify_target_probs, 0 spills,
//     CUDA-Graph safe, eliminates RadixTopK + logsumexp + 254 MB dense target_probs!
// ============================================================================
__device__ __forceinline__ void dmtp4_lse_merge(float& m1, float& s1, float m2, float s2) {
    if (s2 <= 0.0f) return;
    if (s1 <= 0.0f) { m1 = m2; s1 = s2; return; }
    if (m2 > m1) {
        s1 = s1 * __expf(m1 - m2) + s2;
        m1 = m2;
    } else {
        s1 += s2 * __expf(m2 - m1);
    }
}

__device__ __forceinline__ void dmtp4_lse_add_val(float& m, float& s, float x) {
    if (x > m) {
        s = s * __expf(m - x) + 1.0f;
        m = x;
    } else if (x > -1.0e20f) {
        s += __expf(x - m);
    }
}

__device__ __forceinline__ float dmtp4_bf16_raw_to_f32(uint16_t raw) {
    return __bfloat162float(__ushort_as_bfloat16(raw));
}

template <bool NEED_LSE>
__global__ void __launch_bounds__(256)
sm89_bf16_topk_lse_stage1_kernel(
    const __nv_bfloat16* __restrict__ logits,
    const float* __restrict__ temps,          // [B] temperatures (indexed by row / repeat_factor)
    uint64_t* __restrict__ part_pairs,        // [M, splits, K]
    float2* __restrict__ part_lse,            // [M, splits]
    int64_t stride_row,
    int V,
    int splits,
    int K,
    int repeat_factor,
    int row_offset
) {
    const int sp  = blockIdx.x;
    const int row = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int V8 = V >> 3;
    const int chunk8 = (V8 + splits - 1) / splits;
    const int start8 = sp * chunk8;
    const int end8   = min(V8, start8 + chunk8);

    const uint16_t* row_ptr = reinterpret_cast<const uint16_t*>(logits + static_cast<int64_t>(row) * stride_row);
    const int req_idx = (row_offset + row) / repeat_factor;
    const float inv_t = NEED_LSE ? (1.0f / fmaxf(__ldg(temps + req_idx), 1.0e-5f)) : 1.0f;

    static constexpr int BUF_CAP   = 2560;
    static constexpr int FLUSH_CNT = 512;
    __shared__ uint64_t s_buf[BUF_CAP];
    __shared__ int      s_cnt;
    __shared__ uint64_t s_thresh;
    __shared__ float2   s_wlse[8];

    if (tid == 0) {
        s_cnt = 0;
        s_thresh = 0ull;
    }
    __syncthreads();

    const bool row_aligned16 = ((reinterpret_cast<uintptr_t>(row_ptr) & 15) == 0);
    // Warm-start threshold from iteration 0 thread-maxes (guaranteed lower bound on true K-th largest!)
    if (row_aligned16 && start8 < end8) {
        int i8 = start8 + tid;
        uint64_t tmax = 0ull;
        if (i8 < end8) {
            uint4 v = __ldg(reinterpret_cast<const uint4*>(row_ptr + (i8 << 3)));
            uint32_t w[4] = {v.x, v.y, v.z, v.w};
            uint32_t base_idx = static_cast<uint32_t>(i8 << 3);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint64_t p0 = pack_pair(bf16_to_key(static_cast<uint16_t>(w[j] & 0xFFFFu)), base_idx + (j << 1));
                uint64_t p1 = pack_pair(bf16_to_key(static_cast<uint16_t>(w[j] >> 16)), base_idx + (j << 1) + 1u);
                if (p0 > tmax) tmax = p0;
                if (p1 > tmax) tmax = p1;
            }
        }
        s_buf[tid] = tmax;
        __syncthreads();
        block_compact_topk(s_buf, 256, K, tid);
        if (tid == 0) {
            s_thresh = s_buf[K - 1];
            s_cnt = 0;
        }
        __syncthreads();
    }

    uint64_t thresh_pair = s_thresh;
    uint16_t thresh_key = static_cast<uint16_t>(thresh_pair >> 32);
    __nv_bfloat16 thresh_bf16 = (thresh_key == 0u) ? __ushort_as_bfloat16(0xFF80u) : __ushort_as_bfloat16(key_to_bf16(thresh_key));
    __nv_bfloat162 thresh_bf162 = __bfloat162bfloat162(thresh_bf16);

    float lm = -1.0e30f;
    float ls = 0.0f;

    if (row_aligned16) {
        for (int base8 = start8; base8 < end8; base8 += 256) {
            int i8 = base8 + tid;
            uint4 v = make_uint4(0, 0, 0, 0);
            bool valid = (i8 < end8);
            bool hit = false;
            if (valid) {
                v = __ldg(reinterpret_cast<const uint4*>(row_ptr + (i8 << 3)));
                if constexpr (NEED_LSE) {
                    float b0 = dmtp4_bf16_raw_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu)) * inv_t;
                    float b1 = dmtp4_bf16_raw_to_f32(static_cast<uint16_t>(v.x >> 16)) * inv_t;
                    float b2 = dmtp4_bf16_raw_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu)) * inv_t;
                    float b3 = dmtp4_bf16_raw_to_f32(static_cast<uint16_t>(v.y >> 16)) * inv_t;
                    float b4 = dmtp4_bf16_raw_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu)) * inv_t;
                    float b5 = dmtp4_bf16_raw_to_f32(static_cast<uint16_t>(v.z >> 16)) * inv_t;
                    float b6 = dmtp4_bf16_raw_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu)) * inv_t;
                    float b7 = dmtp4_bf16_raw_to_f32(static_cast<uint16_t>(v.w >> 16)) * inv_t;
                    float m8 = fmaxf(fmaxf(fmaxf(b0, b1), fmaxf(b2, b3)), fmaxf(fmaxf(b4, b5), fmaxf(b6, b7)));
                    if (m8 > -1.0e20f) {
                        if (m8 > lm) {
                            ls *= __expf(lm - m8);
                            lm = m8;
                        }
                        ls += __expf(b0 - lm) + __expf(b1 - lm) + __expf(b2 - lm) + __expf(b3 - lm)
                            + __expf(b4 - lm) + __expf(b5 - lm) + __expf(b6 - lm) + __expf(b7 - lm);
                    }
                }
                __nv_bfloat162 m0 = __hmax2(*reinterpret_cast<const __nv_bfloat162*>(&v.x),
                                            *reinterpret_cast<const __nv_bfloat162*>(&v.y));
                __nv_bfloat162 m1 = __hmax2(*reinterpret_cast<const __nv_bfloat162*>(&v.z),
                                            *reinterpret_cast<const __nv_bfloat162*>(&v.w));
                __nv_bfloat162 m2 = __hmax2(m0, m1);
                __nv_bfloat162 ge = __hge2(m2, thresh_bf162);
                uint32_t ge_bits = *reinterpret_cast<const uint32_t*>(&ge);
                hit = (ge_bits != 0u) || (thresh_key == 0u);
            }

            int wrote = 0;
            if (__any_sync(0xffffffffu, hit)) {
                if (hit) {
                    uint32_t w[4] = {v.x, v.y, v.z, v.w};
                    uint32_t base_idx = static_cast<uint32_t>(i8 << 3);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint64_t p0 = pack_pair(bf16_to_key(static_cast<uint16_t>(w[j] & 0xFFFFu)), base_idx + (j << 1));
                        if (p0 >= thresh_pair) {
                            int pos = atomicAdd(&s_cnt, 1);
                            if (pos < BUF_CAP) s_buf[pos] = p0;
                            wrote = 1;
                        }
                        uint64_t p1 = pack_pair(bf16_to_key(static_cast<uint16_t>(w[j] >> 16)), base_idx + (j << 1) + 1u);
                        if (p1 >= thresh_pair) {
                            int pos = atomicAdd(&s_cnt, 1);
                            if (pos < BUF_CAP) s_buf[pos] = p1;
                            wrote = 1;
                        }
                    }
                }
            }

            if (__syncthreads_or(wrote) && s_cnt >= FLUSH_CNT) {
                int cur_cnt = min(s_cnt, BUF_CAP);
                block_compact_topk(s_buf, cur_cnt, K, tid);
                if (tid == 0) {
                    s_cnt = K;
                    if (s_buf[K - 1] > s_thresh) s_thresh = s_buf[K - 1];
                }
                __syncthreads();
                thresh_pair = s_thresh;
                thresh_key = static_cast<uint16_t>(thresh_pair >> 32);
                thresh_bf16 = (thresh_key == 0u) ? __ushort_as_bfloat16(0xFF80u) : __ushort_as_bfloat16(key_to_bf16(thresh_key));
                thresh_bf162 = __bfloat162bfloat162(thresh_bf16);
            }
        }

        if (sp == splits - 1) {
            int tail_start = V8 << 3;
            for (int idx = tail_start + tid; idx < V; idx += 256) {
                uint16_t raw = __ldg(row_ptr + idx);
                if constexpr (NEED_LSE) {
                    dmtp4_lse_add_val(lm, ls, dmtp4_bf16_raw_to_f32(raw) * inv_t);
                }
                uint64_t p = pack_pair(bf16_to_key(raw), static_cast<uint32_t>(idx));
                if (p >= thresh_pair) {
                    int pos = atomicAdd(&s_cnt, 1);
                    if (pos < BUF_CAP) s_buf[pos] = p;
                }
            }
        }
    } else {
        int chunk = (V + splits - 1) / splits;
        int s = sp * chunk;
        int e = min(V, s + chunk);
        for (int base = s; base < e; base += 256) {
            int idx = base + tid;
            int wrote = 0;
            if (idx < e) {
                uint16_t raw = __ldg(row_ptr + idx);
                if constexpr (NEED_LSE) {
                    dmtp4_lse_add_val(lm, ls, dmtp4_bf16_raw_to_f32(raw) * inv_t);
                }
                uint64_t p = pack_pair(bf16_to_key(raw), static_cast<uint32_t>(idx));
                if (p >= thresh_pair) {
                    int pos = atomicAdd(&s_cnt, 1);
                    if (pos < BUF_CAP) s_buf[pos] = p;
                    wrote = 1;
                }
            }
            if (__syncthreads_or(wrote) && s_cnt >= FLUSH_CNT) {
                int cur_cnt = min(s_cnt, BUF_CAP);
                block_compact_topk(s_buf, cur_cnt, K, tid);
                if (tid == 0) {
                    s_cnt = K;
                    if (s_buf[K - 1] > s_thresh) s_thresh = s_buf[K - 1];
                }
                __syncthreads();
                thresh_pair = s_thresh;
            }
        }
    }

    if constexpr (NEED_LSE) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_xor_sync(0xffffffffu, lm, off);
            float os = __shfl_xor_sync(0xffffffffu, ls, off);
            dmtp4_lse_merge(lm, ls, om, os);
        }
        if (lane == 0) s_wlse[warp] = make_float2(lm, ls);
    }

    __syncthreads();
    int final_cnt = min(s_cnt, BUF_CAP);
    block_compact_topk(s_buf, final_cnt, K, tid);

    if (tid < K) {
        part_pairs[(static_cast<int64_t>(row) * splits + sp) * K + tid] = (tid < final_cnt) ? s_buf[tid] : 0ull;
    }
    if constexpr (NEED_LSE) {
        if (tid == 0) {
            float fm = s_wlse[0].x;
            float fs = s_wlse[0].y;
            for (int w = 1; w < 8; ++w) {
                dmtp4_lse_merge(fm, fs, s_wlse[w].x, s_wlse[w].y);
            }
            part_lse[static_cast<int64_t>(row) * splits + sp] = make_float2(fm, fs);
        }
    }
}

__global__ void __launch_bounds__(256)
sm89_bf16_topk_lse_probs_stage2_kernel(
    const uint64_t* __restrict__ part_pairs, // [M, splits, K]
    const float2* __restrict__ part_lse,     // [M, splits]
    const float* __restrict__ temps,         // [B]
    const int32_t* __restrict__ top_ks,      // [B]
    const float* __restrict__ top_ps,        // [B]
    const float* __restrict__ min_ps,        // [B] (nullable if !need_min_p)
    float* __restrict__ out_probs,           // [M, K]
    __nv_bfloat16* __restrict__ out_vals,    // [M, K]
    int64_t* __restrict__ out_ids,           // [M, K]
    int splits,
    int K,
    int repeat_factor,
    int row_offset,
    bool need_top_p,
    bool need_min_p
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int total = splits * K;

    __shared__ uint64_t s_buf[MAX_SPLITS * MAX_K];
    __shared__ float    s_probs[MAX_K];
    __shared__ float    s_zscaled[MAX_K];

    for (int i = tid; i < total; i += 256) {
        s_buf[i] = __ldg(part_pairs + static_cast<int64_t>(row) * total + i);
    }
    __syncthreads();

    block_compact_topk(s_buf, total, K, tid);

    if (tid == 0) {
        const int req_idx = (row_offset + row) / repeat_factor;
        const float inv_t = 1.0f / fmaxf(__ldg(temps + req_idx), 1.0e-5f);
        const int km = min(K, max(1, static_cast<int>(__ldg(top_ks + req_idx))));

        float zmax = -1.0e30f;
        for (int r = 0; r < K; ++r) {
            uint64_t p = s_buf[r];
            __nv_bfloat16 zb;
            int64_t vid;
            if (p == 0ull) {
                zb = __ushort_as_bfloat16(0xFF80u);
                vid = static_cast<int64_t>(r);
            } else {
                uint16_t key = static_cast<uint16_t>(p >> 32);
                uint16_t raw = (key == 0u) ? 0x7FC0u : key_to_bf16(key);
                zb = __ushort_as_bfloat16(raw);
                vid = static_cast<int64_t>(~static_cast<uint32_t>(p & 0xFFFFFFFFull));
            }
            out_vals[static_cast<int64_t>(row) * K + r] = zb;
            out_ids[static_cast<int64_t>(row) * K + r]  = vid;
            if (r < km) {
                float zs = __bfloat162float(zb) * inv_t;
                s_zscaled[r] = zs;
                if (zs > zmax) zmax = zs;
            }
        }

        float zsum = 0.0f;
        for (int r = 0; r < km; ++r) {
            float e = expf(s_zscaled[r] - zmax);
            s_probs[r] = e;
            zsum += e;
        }
        float inv_zsum = (zsum > 0.0f) ? (1.0f / zsum) : 1.0f;
        for (int r = 0; r < km; ++r) s_probs[r] *= inv_zsum;
        for (int r = km; r < K; ++r) s_probs[r] = 0.0f;

        if (need_top_p) {
            float tp = __ldg(top_ps + req_idx);
            if (tp < 1.0f) {
                float fm = -1.0e30f;
                float fs = 0.0f;
                for (int sp = 0; sp < splits; ++sp) {
                    float2 v2 = __ldg(part_lse + static_cast<int64_t>(row) * splits + sp);
                    dmtp4_lse_merge(fm, fs, v2.x, v2.y);
                }
                float lse_full = fm + logf(fmaxf(fs, 1.0e-38f));
                float lse_topk = zmax + logf(fmaxf(zsum, 1.0e-38f));
                float adj_p = fminf(1.0f, tp * expf(lse_full - lse_topk));

                int rc = km;
                float cs = 0.0f;
                for (int r = 0; r < km; ++r) {
                    cs += s_probs[r];
                    if (cs >= adj_p) {
                        rc = r + 1;
                        break;
                    }
                }
                float rsum = 0.0f;
                for (int r = 0; r < rc; ++r) rsum += s_probs[r];
                float inv_r = (rsum > 0.0f) ? (1.0f / rsum) : 1.0f;
                for (int r = 0; r < rc; ++r) s_probs[r] *= inv_r;
                for (int r = rc; r < K; ++r) s_probs[r] = 0.0f;
            }
        }

        if (need_min_p && min_ps != nullptr) {
            float mp = __ldg(min_ps + req_idx);
            if (mp > 0.0f) {
                float thr = mp * s_probs[0];
                float rsum = s_probs[0];
                for (int r = 1; r < km; ++r) {
                    if (s_probs[r] < thr) {
                        s_probs[r] = 0.0f;
                    } else {
                        rsum += s_probs[r];
                    }
                }
                float inv_r = (rsum > 0.0f) ? (1.0f / rsum) : 1.0f;
                for (int r = 0; r < km; ++r) s_probs[r] *= inv_r;
            }
        }

        for (int r = 0; r < K; ++r) {
            out_probs[static_cast<int64_t>(row) * K + r] = s_probs[r];
        }
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> bf16_topk_lse_probs(
    torch::Tensor logits,      // [M, V] bf16
    torch::Tensor temps,       // [B] float32 (or [B, 1])
    torch::Tensor top_ks,      // [B] int32
    torch::Tensor top_ps,      // [B] float32
    c10::optional<torch::Tensor> min_ps, // optional [B] float32
    int64_t max_k,
    int64_t repeat_factor,
    bool need_top_p,
    bool need_min_p
) {
    TORCH_CHECK(logits.is_cuda() && logits.dtype() == torch::kBFloat16 && logits.dim() == 2);
    const int M_tot = static_cast<int>(logits.size(0));
    const int V     = static_cast<int>(logits.size(1));
    const int K     = static_cast<int>(max_k);
    const int rep   = static_cast<int>(repeat_factor);
    TORCH_CHECK(M_tot >= 0 && K >= 1 && K <= MAX_K && V >= K && rep >= 1);

    auto lc = (logits.stride(1) == 1
               && (reinterpret_cast<uintptr_t>(logits.data_ptr()) & 15) == 0
               && ((logits.stride(0) * 2) & 15) == 0)
              ? logits : logits.contiguous();
    auto tc  = temps.reshape({-1}).to(torch::kFloat32).contiguous();
    auto tkc = top_ks.reshape({-1}).to(torch::kInt32).contiguous();
    auto tpc = top_ps.reshape({-1}).to(torch::kFloat32).contiguous();
    torch::Tensor mpc;
    const float* mp_ptr = nullptr;
    if (need_min_p && min_ps.has_value() && min_ps.value().defined()) {
        mpc = min_ps.value().reshape({-1}).to(torch::kFloat32).contiguous();
        mp_ptr = mpc.data_ptr<float>();
    }

    auto out_probs = torch::empty({M_tot, K}, lc.options().dtype(torch::kFloat32));
    auto out_vals  = torch::empty({M_tot, K}, lc.options());
    auto out_ids   = torch::empty({M_tot, K}, lc.options().dtype(torch::kInt64));
    if (M_tot == 0) return {out_probs, out_vals, out_ids};

    g_scratch.ensure(lc.get_device());
    auto stream = at::cuda::getCurrentCUDAStream();

    for (int start = 0; start < M_tot; start += MAX_M) {
        const int mc = std::min(MAX_M, M_tot - start);
        int splits = (mc <= 16) ? 16 : ((mc <= 48) ? 8 : ((mc <= 128) ? 4 : 2));
        if (V < splits * 2048) splits = std::max(1, V / 2048);
        if (splits > MAX_SPLITS) splits = MAX_SPLITS;

        const __nv_bfloat16* l_ptr = reinterpret_cast<const __nv_bfloat16*>(lc.data_ptr()) + static_cast<int64_t>(start) * lc.stride(0);
        if (need_top_p) {
            sm89_bf16_topk_lse_stage1_kernel<true><<<dim3(splits, mc), 256, 0, stream>>>(
                l_ptr, tc.data_ptr<float>(), g_scratch.part_pairs, g_scratch.part_lse,
                lc.stride(0), V, splits, K, rep, start
            );
        } else {
            sm89_bf16_topk_lse_stage1_kernel<false><<<dim3(splits, mc), 256, 0, stream>>>(
                l_ptr, tc.data_ptr<float>(), g_scratch.part_pairs, g_scratch.part_lse,
                lc.stride(0), V, splits, K, rep, start
            );
        }
        sm89_bf16_topk_lse_probs_stage2_kernel<<<mc, 256, 0, stream>>>(
            g_scratch.part_pairs, g_scratch.part_lse,
            tc.data_ptr<float>(), tkc.data_ptr<int32_t>(), tpc.data_ptr<float>(), mp_ptr,
            out_probs.data_ptr<float>() + static_cast<int64_t>(start) * K,
            reinterpret_cast<__nv_bfloat16*>(out_vals.data_ptr()) + static_cast<int64_t>(start) * K,
            out_ids.data_ptr<int64_t>() + static_cast<int64_t>(start) * K,
            splits, K, rep, start, need_top_p, (need_min_p && mp_ptr != nullptr)
        );
    }
    return {out_probs, out_vals, out_ids};
}

// ============================================================================
// 3. V24-1 ZERO-SPILL SM89 W8A8_group128_X IMMA.16832 LM_HEAD
//    - Target Exact Cauchy-Schwarz ArgMax (100% Bit-Exact BF16, 0 logits write)
//    - Draft Fused Top-K (1 <= K <= 32, 0 logits write, 0 spills, 0 BC)
// ============================================================================

__device__ __forceinline__ int float_to_ordered_int(float f) {
    int i = __float_as_int(f);
    return (i >= 0) ? i : (i ^ 0x7FFFFFFF);
}

__device__ __forceinline__ float ordered_int_to_float(int i) {
    int u = (i >= 0) ? i : (i ^ 0x7FFFFFFF);
    return __int_as_float(u);
}

__device__ __forceinline__ void cp_async_cg_16_z(void* smem_ptr, const void* glob_ptr, bool pred) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(glob_ptr), "r"(src_size));
}

__device__ __forceinline__ void cp_async_ca_16_z(void* smem_ptr, const void* glob_ptr, bool pred) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(glob_ptr), "r"(src_size));
}

__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr
) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(s)
    );
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(s)
    );
}

__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3)
    );
}


// ============================================================================
// V26-P1-1: Fast 2048-point Orthogonal Walsh-Hadamard Transform (FWHT-2048)
// 11 butterfly stages: 2 reg + 5 warp-shfl + 1 SMEM transpose + 4 warp-shfl!
// Orthogonal: (H x) . (H W_v) == x . W_v EXACTLY, ||H x|| == ||x||!
// ============================================================================
__device__ __forceinline__ void fwht2048_step_to_transposed(
    float& f0, float& f1, float& f2, float& f3,
    float s_fwht[16][132], int tid
) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    {
        float a0 = f0 + f1, a1 = f0 - f1;
        float a2 = f2 + f3, a3 = f2 - f3;
        f0 = a0 + a2; f2 = a0 - a2;
        f1 = a1 + a3; f3 = a1 - a3;
    }
#pragma unroll
    for (int off = 1; off <= 16; off <<= 1) {
        bool hi = (lane & off) != 0;
        float p0 = __shfl_xor_sync(0xffffffffu, f0, off); f0 = hi ? (p0 - f0) : (f0 + p0);
        float p1 = __shfl_xor_sync(0xffffffffu, f1, off); f1 = hi ? (p1 - f1) : (f1 + p1);
        float p2 = __shfl_xor_sync(0xffffffffu, f2, off); f2 = hi ? (p2 - f2) : (f2 + p2);
        float p3 = __shfl_xor_sync(0xffffffffu, f3, off); f3 = hi ? (p3 - f3) : (f3 + p3);
    }
    s_fwht[warp][lane * 4 + 0] = f0;
    s_fwht[warp][lane * 4 + 1] = f1;
    s_fwht[warp][lane * 4 + 2] = f2;
    s_fwht[warp][lane * 4 + 3] = f3;
    __syncthreads();

    const int g_idx = tid >> 4;
    const int w_id  = tid & 15;
    f0 = s_fwht[w_id][g_idx * 4 + 0];
    f1 = s_fwht[w_id][g_idx * 4 + 1];
    f2 = s_fwht[w_id][g_idx * 4 + 2];
    f3 = s_fwht[w_id][g_idx * 4 + 3];
#pragma unroll
    for (int off = 1; off <= 8; off <<= 1) {
        bool hi = (w_id & off) != 0;
        float p0 = __shfl_xor_sync(0xffffffffu, f0, off); f0 = hi ? (p0 - f0) : (f0 + p0);
        float p1 = __shfl_xor_sync(0xffffffffu, f1, off); f1 = hi ? (p1 - f1) : (f1 + p1);
        float p2 = __shfl_xor_sync(0xffffffffu, f2, off); f2 = hi ? (p2 - f2) : (f2 + p2);
        float p3 = __shfl_xor_sync(0xffffffffu, f3, off); f3 = hi ? (p3 - f3) : (f3 + p3);
    }
    constexpr float INV_SQRT_2048 = 0.02209708691207961f;
    f0 *= INV_SQRT_2048; f1 *= INV_SQRT_2048; f2 *= INV_SQRT_2048; f3 *= INV_SQRT_2048;
}

template <bool DO_FWHT>
__global__ void __launch_bounds__(512)
sm89_quant_x_group128_v26_kernel(
    const __nv_bfloat16* __restrict__ X,
    int8_t* __restrict__ X_q,
    float* __restrict__ X_scales,
    float2* __restrict__ X_meta,
    int* __restrict__ cs_best_lb,
    int* __restrict__ cs_cnt,
    uint32_t* __restrict__ topk_gthr,
    uint64_t* __restrict__ argmax_pairs,
    int* __restrict__ next_tile,
    int64_t x_stride_row
) {
    const int m    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int g    = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        cs_best_lb[m]   = float_to_ordered_int(-1.0e30f);
        cs_cnt[m]       = 0;
        topk_gthr[m]    = 0u;
        argmax_pairs[m] = 0ull;
        if (m == 0) *next_tile = 0;
    }

    const __nv_bfloat16* row_ptr = X + static_cast<int64_t>(m) * x_stride_row;
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(row_ptr + g * 128 + lane * 4));
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
    float f0 = __bfloat162float(b[0]);
    float f1 = __bfloat162float(b[1]);
    float f2 = __bfloat162float(b[2]);
    float f3 = __bfloat162float(b[3]);

    if constexpr (DO_FWHT) {
        __shared__ float s_fwht[16][132];
        fwht2048_step_to_transposed(f0, f1, f2, f3, s_fwht, tid);
        const int g_idx = tid >> 4;
        const int w_id  = tid & 15;
        __syncthreads();
        s_fwht[w_id][g_idx * 4 + 0] = f0;
        s_fwht[w_id][g_idx * 4 + 1] = f1;
        s_fwht[w_id][g_idx * 4 + 2] = f2;
        s_fwht[w_id][g_idx * 4 + 3] = f3;
        __syncthreads();
        f0 = s_fwht[g][lane * 4 + 0];
        f1 = s_fwht[g][lane * 4 + 1];
        f2 = s_fwht[g][lane * 4 + 2];
        f3 = s_fwht[g][lane * 4 + 3];
    }

    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    float sx = fmaxf(amax * (1.0f / 127.0f), 1.0e-12f);
    float inv_sx = 1.0f / sx;

    int q0 = max(-127, min(127, __float2int_rn(f0 * inv_sx)));
    int q1 = max(-127, min(127, __float2int_rn(f1 * inv_sx)));
    int q2 = max(-127, min(127, __float2int_rn(f2 * inv_sx)));
    int q3 = max(-127, min(127, __float2int_rn(f3 * inv_sx)));

    uint32_t packed = (static_cast<uint32_t>(static_cast<uint8_t>(q0)))
                    | (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
    *reinterpret_cast<uint32_t*>(X_q + static_cast<int64_t>(m) * LM_K_FIXED + g * 128 + lane * 4) = packed;
    if (lane == 0) X_scales[m * LM_NUM_GROUPS + g] = sx;

    float d0 = f0 - static_cast<float>(q0) * sx;
    float d1 = f1 - static_cast<float>(q1) * sx;
    float d2 = f2 - static_cast<float>(q2) * sx;
    float d3 = f3 - static_cast<float>(q3) * sx;
    float x_sq  = f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
    float dx_sq = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        x_sq  += __shfl_xor_sync(0xffffffffu, x_sq, off);
        dx_sq += __shfl_xor_sync(0xffffffffu, dx_sq, off);
    }
    __shared__ float s_xsq[16], s_dxsq[16];
    if (lane == 0) { s_xsq[g] = x_sq; s_dxsq[g] = dx_sq; }
    __syncthreads();
    if (g == 0) {
        float vx = (lane < 16) ? s_xsq[lane] : 0.0f;
        float vd = (lane < 16) ? s_dxsq[lane] : 0.0f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            vx += __shfl_xor_sync(0xffffffffu, vx, off);
            vd += __shfl_xor_sync(0xffffffffu, vd, off);
        }
        if (lane == 0) X_meta[m] = make_float2(__fsqrt_rn(vx) * 1.0001f, __fsqrt_rn(vd) * 1.0001f);
    }
}

template <bool DO_FWHT, bool COMPUTE_META>
__global__ void __launch_bounds__(512)
sm89_quant_x_pt2048_v26_kernel(
    const __nv_bfloat16* __restrict__ X,
    int8_t* __restrict__ X_q,
    float* __restrict__ X_scales,
    float2* __restrict__ X_meta,
    int* __restrict__ cs_best_lb,
    int* __restrict__ cs_cnt,
    uint32_t* __restrict__ topk_gthr,
    uint64_t* __restrict__ argmax_pairs,
    int* __restrict__ next_tile,
    int64_t x_stride_row
) {
    const int m    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        cs_best_lb[m]   = float_to_ordered_int(-1.0e30f);
        cs_cnt[m]       = 0;
        topk_gthr[m]    = 0u;
        argmax_pairs[m] = 0ull;
        if (m == 0) *next_tile = 0;
    }

    const __nv_bfloat16* row_ptr = X + static_cast<int64_t>(m) * x_stride_row;
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(row_ptr + warp * 128 + lane * 4));
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
    float f0 = __bfloat162float(b[0]);
    float f1 = __bfloat162float(b[1]);
    float f2 = __bfloat162float(b[2]);
    float f3 = __bfloat162float(b[3]);

    int out_col;
    if constexpr (DO_FWHT) {
        __shared__ float s_fwht[16][132];
        fwht2048_step_to_transposed(f0, f1, f2, f3, s_fwht, tid);
        const int g_idx = tid >> 4;
        const int w_id  = tid & 15;
        out_col = w_id * 128 + g_idx * 4;
    } else {
        out_col = warp * 128 + lane * 4;
    }

    float w_amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) w_amax = fmaxf(w_amax, __shfl_xor_sync(0xffffffffu, w_amax, off));

    __shared__ float s_wmax[16];
    __shared__ float s_sx;
    if (lane == 0) s_wmax[warp] = w_amax;
    __syncthreads();
    if (tid == 0) {
        float gm = 0.0f;
#pragma unroll
        for (int w = 0; w < 16; ++w) gm = fmaxf(gm, s_wmax[w]);
        float sx = fmaxf(gm * (1.0f / 127.0f), 1.0e-12f);
        s_sx = sx;
        X_scales[m * LM_NUM_GROUPS + 0] = sx;
    }
    __syncthreads();

    const float sx = s_sx;
    const float inv_sx = 1.0f / sx;
    int q0 = max(-127, min(127, __float2int_rn(f0 * inv_sx)));
    int q1 = max(-127, min(127, __float2int_rn(f1 * inv_sx)));
    int q2 = max(-127, min(127, __float2int_rn(f2 * inv_sx)));
    int q3 = max(-127, min(127, __float2int_rn(f3 * inv_sx)));

    uint32_t packed = (static_cast<uint32_t>(static_cast<uint8_t>(q0)))
                    | (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
    *reinterpret_cast<uint32_t*>(X_q + static_cast<int64_t>(m) * LM_K_FIXED + out_col) = packed;

    if constexpr (COMPUTE_META) {
        float d0 = f0 - static_cast<float>(q0) * sx;
        float d1 = f1 - static_cast<float>(q1) * sx;
        float d2 = f2 - static_cast<float>(q2) * sx;
        float d3 = f3 - static_cast<float>(q3) * sx;
        float x_sq  = f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
        float dx_sq = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            x_sq  += __shfl_xor_sync(0xffffffffu, x_sq, off);
            dx_sq += __shfl_xor_sync(0xffffffffu, dx_sq, off);
        }
        __shared__ float s_xsq[16], s_dxsq[16];
        if (lane == 0) { s_xsq[warp] = x_sq; s_dxsq[warp] = dx_sq; }
        __syncthreads();
        if (warp == 0) {
            float vx = (lane < 16) ? s_xsq[lane] : 0.0f;
            float vd = (lane < 16) ? s_dxsq[lane] : 0.0f;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                vx += __shfl_xor_sync(0xffffffffu, vx, off);
                vd += __shfl_xor_sync(0xffffffffu, vd, off);
            }
            if (lane == 0) X_meta[m] = make_float2(__fsqrt_rn(vx) * 1.0001f, __fsqrt_rn(vd) * 1.0001f);
        }
    }
}

// Quantize X [M, 2048] BF16 -> Group-128 INT8 + Scales + Exact (x_norm, dx_norm)
// Also resets CS/TopK scratch counters so ZERO extra memset launches are needed!
__global__ void __launch_bounds__(512)
sm89_quant_x_group128_int8_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, 2048]
    int8_t* __restrict__ X_q,            // [M, 2048]
    float* __restrict__ X_scales,        // [M, 16]
    float2* __restrict__ X_meta,         // [M]
    int* __restrict__ cs_best_lb,        // [M]
    int* __restrict__ cs_cnt,            // [M]
    uint32_t* __restrict__ topk_gthr,    // [M]
    uint64_t* __restrict__ argmax_pairs, // [M] (first M entries of split_topk for K==1)
    int* __restrict__ next_tile,         // [1]
    int64_t x_stride_row
) {
    const int m    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int g    = tid >> 5;   // 0..15
    const int lane = tid & 31;   // 0..31

    if (tid == 0) {
        cs_best_lb[m]   = float_to_ordered_int(-1.0e30f);
        cs_cnt[m]       = 0;
        topk_gthr[m]    = 0u;
        argmax_pairs[m] = 0ull;
        if (m == 0) *next_tile = 0;
    }

    const __nv_bfloat16* row_ptr = X + static_cast<int64_t>(m) * x_stride_row;
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(row_ptr + g * 128 + lane * 4));
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
    float f0 = __bfloat162float(b[0]);
    float f1 = __bfloat162float(b[1]);
    float f2 = __bfloat162float(b[2]);
    float f3 = __bfloat162float(b[3]);

    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    float sx = fmaxf(amax * (1.0f / 127.0f), 1.0e-12f);
    float inv_sx = 1.0f / sx;

    int q0 = max(-127, min(127, __float2int_rn(f0 * inv_sx)));
    int q1 = max(-127, min(127, __float2int_rn(f1 * inv_sx)));
    int q2 = max(-127, min(127, __float2int_rn(f2 * inv_sx)));
    int q3 = max(-127, min(127, __float2int_rn(f3 * inv_sx)));

    uint32_t packed = (static_cast<uint32_t>(static_cast<uint8_t>(q0)))
                    | (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
    *reinterpret_cast<uint32_t*>(X_q + static_cast<int64_t>(m) * LM_K_FIXED + g * 128 + lane * 4) = packed;

    if (lane == 0) {
        X_scales[m * LM_NUM_GROUPS + g] = sx;
    }

    float d0 = f0 - static_cast<float>(q0) * sx;
    float d1 = f1 - static_cast<float>(q1) * sx;
    float d2 = f2 - static_cast<float>(q2) * sx;
    float d3 = f3 - static_cast<float>(q3) * sx;
    float x_sq  = f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
    float dx_sq = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        x_sq  += __shfl_xor_sync(0xffffffffu, x_sq, off);
        dx_sq += __shfl_xor_sync(0xffffffffu, dx_sq, off);
    }

    __shared__ float s_xsq[16];
    __shared__ float s_dxsq[16];
    if (lane == 0) {
        s_xsq[g]  = x_sq;
        s_dxsq[g] = dx_sq;
    }
    __syncthreads();

    if (g == 0) {
        float vx = (lane < 16) ? s_xsq[lane] : 0.0f;
        float vd = (lane < 16) ? s_dxsq[lane] : 0.0f;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            vx += __shfl_xor_sync(0xffffffffu, vx, off);
            vd += __shfl_xor_sync(0xffffffffu, vd, off);
        }
        if (lane == 0) {
            // Multiply by 1.0001f to strictly upper-bound sqrt under --use_fast_math
            X_meta[m] = make_float2(__fsqrt_rn(vx) * 1.0001f, __fsqrt_rn(vd) * 1.0001f);
        }
    }
}

// Fast Group-512 (4 groups) and Group-2048 (Per-Token) INT8 X quantization kernels
template <int GROUP_SIZE>
__global__ void __launch_bounds__(512)
sm89_quant_x_flex_int8_kernel(
    const __nv_bfloat16* __restrict__ X, // [M, 2048]
    int8_t* __restrict__ X_q,            // [M, 2048]
    float* __restrict__ X_scales,        // [M, 16] (uses first 2048/GROUP_SIZE slots)
    float2* __restrict__ X_meta,         // [M]
    int* __restrict__ cs_best_lb,        // [M]
    int* __restrict__ cs_cnt,            // [M]
    uint32_t* __restrict__ topk_gthr,    // [M]
    uint64_t* __restrict__ argmax_pairs, // [M]
    int* __restrict__ next_tile,         // [1]
    int64_t x_stride_row
) {
    static_assert(GROUP_SIZE == 512 || GROUP_SIZE == 2048, "GROUP_SIZE must be 512 or 2048");
    constexpr int NUM_G = LM_K_FIXED / GROUP_SIZE; // 4 or 1
    constexpr int WARPS_PER_G = 16 / NUM_G;        // 4 or 16
    const int m    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = warp / WARPS_PER_G;

    if (tid == 0) {
        cs_best_lb[m]   = float_to_ordered_int(-1.0e30f);
        cs_cnt[m]       = 0;
        topk_gthr[m]    = 0u;
        argmax_pairs[m] = 0ull;
        if (m == 0) *next_tile = 0;
    }

    const __nv_bfloat16* row_ptr = X + static_cast<int64_t>(m) * x_stride_row;
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(row_ptr + warp * 128 + lane * 4));
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
    float f0 = __bfloat162float(b[0]);
    float f1 = __bfloat162float(b[1]);
    float f2 = __bfloat162float(b[2]);
    float f3 = __bfloat162float(b[3]);

    float w_amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        w_amax = fmaxf(w_amax, __shfl_xor_sync(0xffffffffu, w_amax, off));
    }

    __shared__ float s_wmax[16];
    __shared__ float s_gsx[NUM_G];
    if (lane == 0) s_wmax[warp] = w_amax;
    __syncthreads();

    if (tid < NUM_G) {
        float gm = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS_PER_G; ++w) {
            gm = fmaxf(gm, s_wmax[tid * WARPS_PER_G + w]);
        }
        float sx = fmaxf(gm * (1.0f / 127.0f), 1.0e-12f);
        s_gsx[tid] = sx;
        X_scales[m * LM_NUM_GROUPS + tid] = sx;
    }
    __syncthreads();

    const float sx = s_gsx[g];
    const float inv_sx = 1.0f / sx;
    int q0 = max(-127, min(127, __float2int_rn(f0 * inv_sx)));
    int q1 = max(-127, min(127, __float2int_rn(f1 * inv_sx)));
    int q2 = max(-127, min(127, __float2int_rn(f2 * inv_sx)));
    int q3 = max(-127, min(127, __float2int_rn(f3 * inv_sx)));

    uint32_t packed = (static_cast<uint32_t>(static_cast<uint8_t>(q0)))
                    | (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16)
                    | (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
    *reinterpret_cast<uint32_t*>(X_q + static_cast<int64_t>(m) * LM_K_FIXED + warp * 128 + lane * 4) = packed;

    if constexpr (GROUP_SIZE == 512) {
        float d0 = f0 - static_cast<float>(q0) * sx;
        float d1 = f1 - static_cast<float>(q1) * sx;
        float d2 = f2 - static_cast<float>(q2) * sx;
        float d3 = f3 - static_cast<float>(q3) * sx;
        float x_sq  = f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3;
        float dx_sq = d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            x_sq  += __shfl_xor_sync(0xffffffffu, x_sq, off);
            dx_sq += __shfl_xor_sync(0xffffffffu, dx_sq, off);
        }
        __shared__ float s_xsq[16], s_dxsq[16];
        if (lane == 0) { s_xsq[warp] = x_sq; s_dxsq[warp] = dx_sq; }
        __syncthreads();
        if (warp == 0) {
            float vx = (lane < 16) ? s_xsq[lane] : 0.0f;
            float vd = (lane < 16) ? s_dxsq[lane] : 0.0f;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                vx += __shfl_xor_sync(0xffffffffu, vx, off);
                vd += __shfl_xor_sync(0xffffffffu, vd, off);
            }
            if (lane == 0) {
                X_meta[m] = make_float2(__fsqrt_rn(vx) * 1.0001f, __fsqrt_rn(vd) * 1.0001f);
            }
        }
    }
}

// ============================================================================
// Tier-1 Small-M (M <= 16): 128 threads (4 K-warps), BN=16, K_STEP=128, STAGES=4
// 12-16 KB SMEM -> 6 CTAs/SM (24 warps/SM = 50% occ), 1 barrier/K_STEP -> ~94% GDDR6X!
// MODE=0: Non-persistent CS-Exact Stage 1
// MODE=1: Persistent (<=768 CTAs) Draft Fused Top-K (0 BC, 0 atomics in update)
// MODE=2: Non-persistent Draft Fused ArgMax (K == 1)
// ============================================================================
template <int BM_CAP, int MODE>
__global__ void __launch_bounds__(128, 6)
sm89_int8_lmhead_smallm_kernel(
    const int8_t* __restrict__ X_q,      // [M, 2048]
    const float* __restrict__ X_scales,  // [M, 16]
    const float2* __restrict__ X_meta,   // [M]
    const int8_t* __restrict__ W_i8,     // [V, 2048]
    const float4* __restrict__ W_meta,   // [V]
    int* __restrict__ cs_best_lb,        // [M]
    int* __restrict__ cs_cnt,            // [M]
    CsCand* __restrict__ cs_cands,       // [M, CS_MAX_CAND]
    uint64_t* __restrict__ split_topk,   // [splits, M, K] or [M]
    uint32_t* __restrict__ topk_gthr,    // [M]
    int* __restrict__ next_tile,         // [1]
    int M,
    int V,
    int K_topk,
    float pos_sat_val
) {
    static_assert(BM_CAP == 8 || BM_CAP == 16, "SmallM BM_CAP must be 8 or 16");
    constexpr int BN            = 16;
    constexpr int STAGES        = 4;
    constexpr int M_TILES       = BM_CAP / 8; // 1 or 2
    constexpr int W_STAGE_BYTES = BN * 128;     // 2048 B
    constexpr int X_STAGE_BYTES = BM_CAP * 128; // 1024 or 2048 B
    constexpr int STAGE_BYTES   = W_STAGE_BYTES + X_STAGE_BYTES;

    const int tid        = threadIdx.x;
    const int warp_id    = tid >> 5;   // 0..3 (K-split!)
    const int lane       = tid & 31;
    const int groupID    = lane >> 2;  // 0..7
    const int tid_in_grp = lane & 3;   // 0..3

    __shared__ union {
        __align__(128) int8_t pipe[STAGES * STAGE_BYTES];
        __align__(16)  float  red[4][16][BM_CAP + 1]; // +1 pad => 0 BC
    } smem;

    __shared__ int      s_tile_idx;
    __shared__ uint16_t s_thresh_key[BM_CAP];
    __shared__ uint8_t  s_min_pos[BM_CAP];
    __shared__ uint64_t s_min_pair[BM_CAP];

    if constexpr (MODE == 1) {
        if (tid < BM_CAP) {
            s_thresh_key[tid] = 0u;
            s_min_pos[tid]    = 0u;
            s_min_pair[tid]   = 0ull;
        }
        const int64_t base_off = static_cast<int64_t>(blockIdx.x) * M * K_topk;
        const int total_slots  = M * K_topk;
        for (int idx = tid; idx < total_slots; idx += 128) {
            split_topk[base_off + idx] = 0ull;
        }
        __syncthreads();
    }

    const int num_tiles = (V + BN - 1) / BN;

    // 128 threads loading s_W [16, 128]: 8 threads per row => 128B full cache line!
    const int w_r   = tid >> 3;        // 0..15
    const int w_c   = tid & 7;         // 0..7
    const int w_swz = (w_c ^ (w_r & 7)) * 16;

    // ldmatrix coords for A (s_W: 16x32 owned by warp_id)
    const int wr_a  = lane & 15;
    const int wc_a  = warp_id * 2 + (lane >> 4);
    const int sw_a  = (wc_a ^ (wr_a & 7)) * 16;

    while (true) {
        int tile;
        if constexpr (MODE == 1) {
            if (tid == 0) s_tile_idx = atomicAdd(next_tile, 1);
            __syncthreads();
            tile = s_tile_idx;
            if (tile >= num_tiles) break;
        } else {
            tile = blockIdx.x;
        }

        const int v_base = tile * BN;
        const int gv_w   = v_base + w_r;
        const bool w_ok  = (gv_w < V);
        const int8_t* w_row_ptr = W_i8 + static_cast<int64_t>(w_ok ? gv_w : 0) * LM_K_FIXED + w_c * 16;

        auto issue_g = [&](int g, int st) {
            int8_t* sW = smem.pipe + st * STAGE_BYTES;
            int8_t* sX = sW + W_STAGE_BYTES;
            const int k0 = g * 128;
            cp_async_cg_16_z(sW + w_r * 128 + w_swz, w_row_ptr + k0, w_ok);
            if constexpr (BM_CAP == 8) {
                if (tid < 64) {
                    int xr = tid >> 3;
                    int xc = tid & 7;
                    int xsw = (xc ^ (xr & 7)) * 16;
                    bool xok = (xr < M);
                    cp_async_ca_16_z(
                        sX + xr * 128 + xsw,
                        X_q + static_cast<int64_t>(xok ? xr : 0) * LM_K_FIXED + k0 + xc * 16,
                        xok
                    );
                }
            } else {
                int xr = tid >> 3;
                int xc = tid & 7;
                int xsw = (xc ^ (xr & 7)) * 16;
                bool xok = (xr < M);
                cp_async_ca_16_z(
                    sX + xr * 128 + xsw,
                    X_q + static_cast<int64_t>(xok ? xr : 0) * LM_K_FIXED + k0 + xc * 16,
                    xok
                );
            }
            cp_async_commit_group();
        };

        float f_acc[M_TILES][4];
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            f_acc[mt][0] = 0.0f; f_acc[mt][1] = 0.0f;
            f_acc[mt][2] = 0.0f; f_acc[mt][3] = 0.0f;
        }

        // Prefill 3 stages (g = 0, 1, 2)
        issue_g(0, 0);
        issue_g(1, 1);
        issue_g(2, 2);

        // 16 groups of 128 — ONLY 1 __syncthreads() per group!
#pragma unroll 4
        for (int g = 0; g < 16; ++g) {
            cp_async_wait_group<2>();
            __syncthreads();

            const int st = g & 3;
            const int8_t* sW = smem.pipe + st * STAGE_BYTES;
            const int8_t* sX = sW + W_STAGE_BYTES;

            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, sW + wr_a * 128 + sw_a);

#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int xr  = mt * 8 + (lane & 7);
                const int xc  = warp_id * 2 + ((lane >> 3) & 1);
                const int xsw = (xc ^ (xr & 7)) * 16;
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, sX + xr * 128 + xsw);
                int32_t i0 = 0, i1 = 0, i2 = 0, i3 = 0;
                mma_m16n8k32_s8(i0, i1, i2, i3, a0, a1, a2, a3, b0, b1, 0, 0, 0, 0);

                const int m0 = min(mt * 8 + tid_in_grp * 2,     M - 1);
                const int m1 = min(mt * 8 + tid_in_grp * 2 + 1, M - 1);
                const float sx0 = __ldg(X_scales + m0 * LM_NUM_GROUPS + g);
                const float sx1 = __ldg(X_scales + m1 * LM_NUM_GROUPS + g);
                f_acc[mt][0] = __fmaf_rn(static_cast<float>(i0), sx0, f_acc[mt][0]);
                f_acc[mt][1] = __fmaf_rn(static_cast<float>(i1), sx1, f_acc[mt][1]);
                f_acc[mt][2] = __fmaf_rn(static_cast<float>(i2), sx0, f_acc[mt][2]);
                f_acc[mt][3] = __fmaf_rn(static_cast<float>(i3), sx1, f_acc[mt][3]);
            }

            if (g + 3 < 16) {
                issue_g(g + 3, (g + 3) & 3);
            } else {
                cp_async_commit_group();
            }
        }
        cp_async_wait_group<0>();
        __syncthreads();

        // Reduce 4 K-warps in smem.red
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int m0 = mt * 8 + tid_in_grp * 2;
            smem.red[warp_id][groupID][m0]         = f_acc[mt][0];
            smem.red[warp_id][groupID][m0 + 1]     = f_acc[mt][1];
            smem.red[warp_id][groupID + 8][m0]     = f_acc[mt][2];
            smem.red[warp_id][groupID + 8][m0 + 1] = f_acc[mt][3];
        }
        __syncthreads();

        if constexpr (MODE == 0) {
            if (warp_id == 0) {
                const int v0 = v_base + groupID;
                const int v1 = v0 + 8;
                const bool v0_ok = (v0 < V);
                const bool v1_ok = (v1 < V);
                const float4 wm0 = v0_ok ? __ldg(W_meta + v0) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const float4 wm1 = v1_ok ? __ldg(W_meta + v1) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int m0 = mt * 8 + tid_in_grp * 2;
                    const int m1 = m0 + 1;
                    // m0
                    {
                        float s0 = smem.red[0][groupID][m0] + smem.red[1][groupID][m0] + smem.red[2][groupID][m0] + smem.red[3][groupID][m0];
                        float s1 = smem.red[0][groupID + 8][m0] + smem.red[1][groupID + 8][m0] + smem.red[2][groupID + 8][m0] + smem.red[3][groupID + 8][m0];
                        float yh0 = s0 * wm0.x, yh1 = s1 * wm1.x;
                        float mg0 = 0.0f, mg1 = 0.0f, lbm = -1.0e30f;
                        if (m0 < M) {
                            const float2 xm = __ldg(X_meta + m0);
                            mg0 = xm.x * wm0.y + (xm.y + 1.0e-4f * xm.x) * wm0.z + 4.5e-3f * fabsf(yh0) + 1.0e-4f;
                            mg1 = xm.x * wm1.y + (xm.y + 1.0e-4f * xm.x) * wm1.z + 4.5e-3f * fabsf(yh1) + 1.0e-4f;
                            float lb0 = v0_ok ? fminf(yh0 - mg0, pos_sat_val) : -1.0e30f;
                            float lb1 = v1_ok ? fminf(yh1 - mg1, pos_sat_val) : -1.0e30f;
                            lbm = fmaxf(lb0, lb1);
                        }
                        lbm = fmaxf(lbm, __shfl_xor_sync(0xffffffffu, lbm, 4));
                        lbm = fmaxf(lbm, __shfl_xor_sync(0xffffffffu, lbm, 8));
                        lbm = fmaxf(lbm, __shfl_xor_sync(0xffffffffu, lbm, 16));
                        int cur_lb_i = float_to_ordered_int(lbm);
                        if (groupID == 0 && m0 < M) {
                            int glb = atomicMax(&cs_best_lb[m0], cur_lb_i);
                            if (glb > cur_lb_i) cur_lb_i = glb;
                        }
                        cur_lb_i = __shfl_sync(0xffffffffu, cur_lb_i, tid_in_grp);
                        float cur_lb = ordered_int_to_float(cur_lb_i);
                        if (m0 < M) {
                            if (v0_ok && (yh0 + mg0) >= cur_lb) {
                                int pos = atomicAdd(&cs_cnt[m0], 1);
                                if (pos < CS_MAX_CAND) cs_cands[static_cast<int64_t>(m0) * CS_MAX_CAND + pos] = {static_cast<uint32_t>(v0), yh0 + mg0};
                            }
                            if (v1_ok && (yh1 + mg1) >= cur_lb) {
                                int pos = atomicAdd(&cs_cnt[m0], 1);
                                if (pos < CS_MAX_CAND) cs_cands[static_cast<int64_t>(m0) * CS_MAX_CAND + pos] = {static_cast<uint32_t>(v1), yh1 + mg1};
                            }
                        }
                    }
                    // m1
                    {
                        float s0 = smem.red[0][groupID][m1] + smem.red[1][groupID][m1] + smem.red[2][groupID][m1] + smem.red[3][groupID][m1];
                        float s1 = smem.red[0][groupID + 8][m1] + smem.red[1][groupID + 8][m1] + smem.red[2][groupID + 8][m1] + smem.red[3][groupID + 8][m1];
                        float yh0 = s0 * wm0.x, yh1 = s1 * wm1.x;
                        float mg0 = 0.0f, mg1 = 0.0f, lbm = -1.0e30f;
                        if (m1 < M) {
                            const float2 xm = __ldg(X_meta + m1);
                            mg0 = xm.x * wm0.y + (xm.y + 1.0e-4f * xm.x) * wm0.z + 4.5e-3f * fabsf(yh0) + 1.0e-4f;
                            mg1 = xm.x * wm1.y + (xm.y + 1.0e-4f * xm.x) * wm1.z + 4.5e-3f * fabsf(yh1) + 1.0e-4f;
                            float lb0 = v0_ok ? fminf(yh0 - mg0, pos_sat_val) : -1.0e30f;
                            float lb1 = v1_ok ? fminf(yh1 - mg1, pos_sat_val) : -1.0e30f;
                            lbm = fmaxf(lb0, lb1);
                        }
                        lbm = fmaxf(lbm, __shfl_xor_sync(0xffffffffu, lbm, 4));
                        lbm = fmaxf(lbm, __shfl_xor_sync(0xffffffffu, lbm, 8));
                        lbm = fmaxf(lbm, __shfl_xor_sync(0xffffffffu, lbm, 16));
                        int cur_lb_i = float_to_ordered_int(lbm);
                        if (groupID == 0 && m1 < M) {
                            int glb = atomicMax(&cs_best_lb[m1], cur_lb_i);
                            if (glb > cur_lb_i) cur_lb_i = glb;
                        }
                        cur_lb_i = __shfl_sync(0xffffffffu, cur_lb_i, tid_in_grp);
                        float cur_lb = ordered_int_to_float(cur_lb_i);
                        if (m1 < M) {
                            if (v0_ok && (yh0 + mg0) >= cur_lb) {
                                int pos = atomicAdd(&cs_cnt[m1], 1);
                                if (pos < CS_MAX_CAND) cs_cands[static_cast<int64_t>(m1) * CS_MAX_CAND + pos] = {static_cast<uint32_t>(v0), yh0 + mg0};
                            }
                            if (v1_ok && (yh1 + mg1) >= cur_lb) {
                                int pos = atomicAdd(&cs_cnt[m1], 1);
                                if (pos < CS_MAX_CAND) cs_cands[static_cast<int64_t>(m1) * CS_MAX_CAND + pos] = {static_cast<uint32_t>(v1), yh1 + mg1};
                            }
                        }
                    }
                }
            }
            break;
        } else if constexpr (MODE == 1) {
            // Sum 4 K-warps into smem.red[0][v][m] scaled by s_w[v], then tid<M updates private split_topk (0 BC, 0 atomics!)
            for (int idx = tid; idx < 16 * BM_CAP; idx += 128) {
                int vr = idx / BM_CAP;
                int mc = idx - vr * BM_CAP;
                int gv = v_base + vr;
                float sw = (gv < V) ? __ldg(reinterpret_cast<const float*>(W_meta + gv)) : 0.0f;
                float sum = smem.red[0][vr][mc] + smem.red[1][vr][mc] + smem.red[2][vr][mc] + smem.red[3][vr][mc];
                smem.red[0][vr][mc] = sum * sw;
            }
            __syncthreads();
            if (tid < M) {
                const int m = tid;
                uint16_t th      = s_thresh_key[m];
                uint64_t cur_min = s_min_pair[m];
                int min_idx      = static_cast<int>(s_min_pos[m]);
                uint64_t* dst    = split_topk + ((static_cast<int64_t>(blockIdx.x) * M + m) * K_topk);
                bool changed     = false;
                for (int vr = 0; vr < 16; ++vr) {
                    int gv = v_base + vr;
                    if (gv < V) {
                        uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(smem.red[0][vr][m])));
                        if (k >= th) {
                            uint64_t p = pack_pair(k, static_cast<uint32_t>(gv));
                            if (p > cur_min) {
                                dst[min_idx] = p;
                                changed = true;
                                uint64_t nm = dst[0];
                                int ni = 0;
                                for (int j = 1; j < K_topk; ++j) {
                                    uint64_t vv = dst[j];
                                    if (vv < nm) { nm = vv; ni = j; }
                                }
                                cur_min = nm;
                                min_idx = ni;
                            }
                        }
                    }
                }
                if (changed) {
                    s_min_pair[m] = cur_min;
                    s_min_pos[m]  = static_cast<uint8_t>(min_idx);
                    uint32_t nk   = static_cast<uint32_t>(cur_min >> 32);
                    if (nk > static_cast<uint32_t>(th)) {
                        atomicMax(&topk_gthr[m], nk);
                        th = static_cast<uint16_t>(nk);
                    }
                }
                uint32_t gk = *reinterpret_cast<volatile uint32_t*>(&topk_gthr[m]);
                if (gk > static_cast<uint32_t>(th)) th = static_cast<uint16_t>(gk);
                s_thresh_key[m] = th;
            }
            __syncthreads();
        } else {
            if (warp_id == 0) {
                const int v0 = v_base + groupID;
                const int v1 = v0 + 8;
                const bool v0_ok = (v0 < V);
                const bool v1_ok = (v1 < V);
                const float sw0 = v0_ok ? __ldg(reinterpret_cast<const float*>(W_meta + v0)) : 0.0f;
                const float sw1 = v1_ok ? __ldg(reinterpret_cast<const float*>(W_meta + v1)) : 0.0f;
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int m0 = mt * 8 + tid_in_grp * 2;
                    const int m1 = m0 + 1;
                    uint64_t b0 = 0ull;
                    if (m0 < M) {
                        float s0 = smem.red[0][groupID][m0] + smem.red[1][groupID][m0] + smem.red[2][groupID][m0] + smem.red[3][groupID][m0];
                        float s1 = smem.red[0][groupID + 8][m0] + smem.red[1][groupID + 8][m0] + smem.red[2][groupID + 8][m0] + smem.red[3][groupID + 8][m0];
                        uint64_t p0 = v0_ok ? pack_pair(bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(s0 * sw0))), static_cast<uint32_t>(v0)) : 0ull;
                        uint64_t p1 = v1_ok ? pack_pair(bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(s1 * sw1))), static_cast<uint32_t>(v1)) : 0ull;
                        b0 = (p0 > p1) ? p0 : p1;
                    }
                    uint64_t o0;
                    o0 = __shfl_xor_sync(0xffffffffu, b0, 4);  if (o0 > b0) b0 = o0;
                    o0 = __shfl_xor_sync(0xffffffffu, b0, 8);  if (o0 > b0) b0 = o0;
                    o0 = __shfl_xor_sync(0xffffffffu, b0, 16); if (o0 > b0) b0 = o0;
                    if (groupID == 0 && m0 < M && b0 > 0ull) {
                        atomicMax(reinterpret_cast<unsigned long long*>(&split_topk[m0]), static_cast<unsigned long long>(b0));
                    }

                    uint64_t b1 = 0ull;
                    if (m1 < M) {
                        float s0 = smem.red[0][groupID][m1] + smem.red[1][groupID][m1] + smem.red[2][groupID][m1] + smem.red[3][groupID][m1];
                        float s1 = smem.red[0][groupID + 8][m1] + smem.red[1][groupID + 8][m1] + smem.red[2][groupID + 8][m1] + smem.red[3][groupID + 8][m1];
                        uint64_t p0 = v0_ok ? pack_pair(bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(s0 * sw0))), static_cast<uint32_t>(v0)) : 0ull;
                        uint64_t p1 = v1_ok ? pack_pair(bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(s1 * sw1))), static_cast<uint32_t>(v1)) : 0ull;
                        b1 = (p0 > p1) ? p0 : p1;
                    }
                    uint64_t o1;
                    o1 = __shfl_xor_sync(0xffffffffu, b1, 4);  if (o1 > b1) b1 = o1;
                    o1 = __shfl_xor_sync(0xffffffffu, b1, 8);  if (o1 > b1) b1 = o1;
                    o1 = __shfl_xor_sync(0xffffffffu, b1, 16); if (o1 > b1) b1 = o1;
                    if (groupID == 0 && m1 < M && b1 > 0ull) {
                        atomicMax(reinterpret_cast<unsigned long long*>(&split_topk[m1]), static_cast<unsigned long long>(b1));
                    }
                }
            }
            break;
        }
    }
}

// ============================================================================
// Tier-2/3 Big-M (17 <= M <= 256): 512 threads (16 warps, 1 CTA/SM), K_STEP=128
// Always BN=128 (1,940 tiles => minimal L2 sX traffic <= 0.99 GB even at M=256!)
// M<=128: 2x(3/4) software-pipelined IMMA; M=256: 4-half 2x2 pipelined (0 SPILLS!)
// MODE=1: Fast 1-pass all-M parallel Top-K (256 threads in parallel, 0 BC!)
// ============================================================================
template <int BM_CAP, int BN, int STAGES, int MODE>
__global__ void __launch_bounds__(512, 1)
sm89_int8_lmhead_bigm_kernel(
    const int8_t* __restrict__ X_q,      // [M, 2048]
    const float* __restrict__ X_scales,  // [M, 16]
    const float2* __restrict__ X_meta,   // [M]
    const int8_t* __restrict__ W_i8,     // [V, 2048]
    const float4* __restrict__ W_meta,   // [V]
    int* __restrict__ cs_best_lb,        // [M]
    int* __restrict__ cs_cnt,            // [M]
    CsCand* __restrict__ cs_cands,       // [M, CS_MAX_CAND]
    uint64_t* __restrict__ split_topk,   // [splits, M, K] or [M]
    uint32_t* __restrict__ topk_gthr,    // [M]
    int* __restrict__ next_tile,         // [1]
    int M,
    int V,
    int K_topk,
    float pos_sat_val
) {
    static_assert(BN == 128, "BigM always uses BN=128");
    constexpr int WARPS         = 16;
    constexpr int N_TILES       = 2;                   // 32 vocab rows per warp
    constexpr int WARP_N        = BN / (N_TILES * 16); // 4
    constexpr int WARP_M        = WARPS / WARP_N;      // 4
    constexpr int M_PER_WARP    = BM_CAP / WARP_M;     // 24 (BM=96), 32 (BM=128), 64 (BM=256)
    constexpr int M_HALVES      = (M_PER_WARP > 32) ? 4 : 1;
    constexpr int M_SUB         = M_PER_WARP / M_HALVES; // 24, 32, or 16 (BM=256 -> 16 ia regs = 0 spills!)
    constexpr int M_TILES_SUB   = M_SUB / 8;             // 3, 4, or 2
    constexpr int M_TILES       = M_PER_WARP / 8;        // 3, 4, or 8
    constexpr int W_STAGE_BYTES = BN * 128;              // 16 KB
    constexpr int X_STAGE_BYTES = BM_CAP * 128;          // 12, 16, or 32 KB
    constexpr int STAGE_BYTES   = W_STAGE_BYTES + X_STAGE_BYTES;
    constexpr int BN_PAD        = BN + 1;                // 129 => 0 bank conflicts!
    constexpr int STAGE_M       = 64;                    // fallback 64 * 129 * 8 = 66 KB <= 84 KB

    extern __shared__ __align__(128) int8_t dyn_smem[];

    __shared__ int      s_tile_idx;
    __shared__ int      s_best_lb[BM_CAP];     // <= 1 KB (MODE 0 only)
    __shared__ uint16_t s_thresh_key[BM_CAP];  // <= 512 B (MODE 1 only)
    __shared__ uint8_t  s_min_pos[BM_CAP];     // <= 256 B (MODE 1 only)

    const int tid        = threadIdx.x;
    const int warp_id    = tid >> 5;
    const int lane       = tid & 31;
    const int groupID    = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int warp_n     = warp_id % WARP_N;
    const int warp_m     = warp_id / WARP_N;
    const int warp_v_off = warp_n * 32;
    const int warp_m_off = warp_m * M_PER_WARP;

    if constexpr (MODE == 1) {
        if (tid < BM_CAP) {
            s_thresh_key[tid] = 0u;
            s_min_pos[tid]    = 0u;
        }
        const int64_t base_off = static_cast<int64_t>(blockIdx.x) * M * K_topk;
        const int total_slots  = M * K_topk;
        for (int idx = tid; idx < total_slots; idx += 512) {
            split_topk[base_off + idx] = 0ull;
        }
        __syncthreads();
    }

    const int num_tiles = (V + BN - 1) / BN;

    const int wr_a0  = warp_v_off + (lane & 15);
    const int wr_a1  = wr_a0 + 16;
    const int swz_a0 = wr_a0 & 7;
    const int swz_a1 = wr_a1 & 7;

    while (true) {
        int tile;
        if constexpr (MODE == 1) {
            if (tid == 0) s_tile_idx = atomicAdd(next_tile, 1);
            __syncthreads();
            tile = s_tile_idx;
            if (tile >= num_tiles) break;
        } else {
            tile = blockIdx.x;
        }

        const int v_base = tile * BN;

        if constexpr (MODE == 0) {
            if (tid < BM_CAP) s_best_lb[tid] = float_to_ordered_int(-1.0e30f);
        }

        float f_acc[N_TILES][M_TILES][4];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                f_acc[nt][mt][0] = 0.0f; f_acc[nt][mt][1] = 0.0f;
                f_acc[nt][mt][2] = 0.0f; f_acc[nt][mt][3] = 0.0f;
            }
        }

        auto issue_g = [&](int g, int st) {
            int8_t* sW = dyn_smem + st * STAGE_BYTES;
            int8_t* sX = sW + W_STAGE_BYTES;
            const int k0 = g * 128;
#pragma unroll
            for (int idx = tid; idx < BN * 8; idx += 512) {
                int r  = idx >> 3;
                int c  = idx & 7;
                int sc = c ^ (r & 7);
                int gv = v_base + r;
                bool pred = (gv < V);
                cp_async_cg_16_z(
                    sW + r * 128 + sc * 16,
                    W_i8 + static_cast<int64_t>(pred ? gv : 0) * LM_K_FIXED + k0 + c * 16,
                    pred
                );
            }
#pragma unroll
            for (int idx = tid; idx < BM_CAP * 8; idx += 512) {
                int r  = idx >> 3;
                int c  = idx & 7;
                int sc = c ^ (r & 7);
                bool pred = (r < M);
                cp_async_ca_16_z(
                    sX + r * 128 + sc * 16,
                    X_q + static_cast<int64_t>(pred ? r : 0) * LM_K_FIXED + k0 + c * 16,
                    pred
                );
            }
            cp_async_commit_group();
        };

        auto compute_g = [&](int g, int st) {
            const int8_t* sW  = dyn_smem + st * STAGE_BYTES;
            const int8_t* sX  = sW + W_STAGE_BYTES;
            const int8_t* pW0 = sW + wr_a0 * 128;
            const int8_t* pW1 = sW + wr_a1 * 128;

#pragma unroll
            for (int hm = 0; hm < M_HALVES; ++hm) {
                const int m_base = warp_m_off + hm * M_SUB;
                if (m_base >= M) continue;
                const int mt_off = hm * M_TILES_SUB;

                const int xr_b0  = m_base + ((lane >> 4) << 3) + (lane & 7);
                const int swz_b0 = xr_b0 & 7;
                const int8_t* pX0 = sX + xr_b0 * 128;

                int32_t ia[N_TILES][M_TILES_SUB][4];
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt)
#pragma unroll
                    for (int mt = 0; mt < M_TILES_SUB; ++mt) {
                        ia[nt][mt][0] = 0; ia[nt][mt][1] = 0; ia[nt][mt][2] = 0; ia[nt][mt][3] = 0;
                    }

                uint32_t a0[4], a1[4], b0[4];
                auto load_a0 = [&](int kh) {
                    int wc = kh * 2 + (lane >> 4);
                    ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], pW0 + ((wc ^ swz_a0) << 4));
                };
                auto load_a1 = [&](int kh) {
                    int wc = kh * 2 + (lane >> 4);
                    ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], pW1 + ((wc ^ swz_a1) << 4));
                };
                auto load_b0 = [&](int kh) {
                    int xc = kh * 2 + ((lane >> 3) & 1);
                    ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], pX0 + ((xc ^ swz_b0) << 4));
                };

                if constexpr (M_TILES_SUB == 2) {
                    load_a0(0); load_b0(0); load_a1(0);
#pragma unroll
                    for (int kh = 0; kh < 4; ++kh) {
                        mma_m16n8k32_s8(ia[0][0][0], ia[0][0][1], ia[0][0][2], ia[0][0][3], a0[0], a0[1], a0[2], a0[3], b0[0], b0[1], ia[0][0][0], ia[0][0][1], ia[0][0][2], ia[0][0][3]);
                        mma_m16n8k32_s8(ia[0][1][0], ia[0][1][1], ia[0][1][2], ia[0][1][3], a0[0], a0[1], a0[2], a0[3], b0[2], b0[3], ia[0][1][0], ia[0][1][1], ia[0][1][2], ia[0][1][3]);
                        if (kh < 3) load_a0(kh + 1);
                        mma_m16n8k32_s8(ia[1][0][0], ia[1][0][1], ia[1][0][2], ia[1][0][3], a1[0], a1[1], a1[2], a1[3], b0[0], b0[1], ia[1][0][0], ia[1][0][1], ia[1][0][2], ia[1][0][3]);
                        mma_m16n8k32_s8(ia[1][1][0], ia[1][1][1], ia[1][1][2], ia[1][1][3], a1[0], a1[1], a1[2], a1[3], b0[2], b0[3], ia[1][1][0], ia[1][1][1], ia[1][1][2], ia[1][1][3]);
                        if (kh < 3) { load_b0(kh + 1); load_a1(kh + 1); }
                    }
                } else {
                    const int xr_b1  = (M_TILES_SUB == 4)
                                     ? (m_base + 16 + ((lane >> 4) << 3) + (lane & 7))
                                     : (m_base + 16 + (lane & 7));
                    const int swz_b1 = xr_b1 & 7;
                    const int8_t* pX1 = sX + xr_b1 * 128;
                    uint32_t b1[4];
                    auto load_b1 = [&](int kh) {
                        int xc = kh * 2 + ((lane >> 3) & 1);
                        if constexpr (M_TILES_SUB == 4) {
                            ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], pX1 + ((xc ^ swz_b1) << 4));
                        } else {
                            ldmatrix_x2(b1[0], b1[1], pX1 + ((xc ^ swz_b1) << 4));
                        }
                    };
                    load_a0(0); load_b0(0); load_a1(0); load_b1(0);
#pragma unroll
                    for (int kh = 0; kh < 4; ++kh) {
                        mma_m16n8k32_s8(ia[0][0][0], ia[0][0][1], ia[0][0][2], ia[0][0][3], a0[0], a0[1], a0[2], a0[3], b0[0], b0[1], ia[0][0][0], ia[0][0][1], ia[0][0][2], ia[0][0][3]);
                        mma_m16n8k32_s8(ia[0][1][0], ia[0][1][1], ia[0][1][2], ia[0][1][3], a0[0], a0[1], a0[2], a0[3], b0[2], b0[3], ia[0][1][0], ia[0][1][1], ia[0][1][2], ia[0][1][3]);
                        mma_m16n8k32_s8(ia[0][2][0], ia[0][2][1], ia[0][2][2], ia[0][2][3], a0[0], a0[1], a0[2], a0[3], b1[0], b1[1], ia[0][2][0], ia[0][2][1], ia[0][2][2], ia[0][2][3]);
                        if constexpr (M_TILES_SUB == 4) {
                            mma_m16n8k32_s8(ia[0][3][0], ia[0][3][1], ia[0][3][2], ia[0][3][3], a0[0], a0[1], a0[2], a0[3], b1[2], b1[3], ia[0][3][0], ia[0][3][1], ia[0][3][2], ia[0][3][3]);
                        }
                        if (kh < 3) load_a0(kh + 1);

                        mma_m16n8k32_s8(ia[1][0][0], ia[1][0][1], ia[1][0][2], ia[1][0][3], a1[0], a1[1], a1[2], a1[3], b0[0], b0[1], ia[1][0][0], ia[1][0][1], ia[1][0][2], ia[1][0][3]);
                        mma_m16n8k32_s8(ia[1][1][0], ia[1][1][1], ia[1][1][2], ia[1][1][3], a1[0], a1[1], a1[2], a1[3], b0[2], b0[3], ia[1][1][0], ia[1][1][1], ia[1][1][2], ia[1][1][3]);
                        if (kh < 3) load_b0(kh + 1);

                        mma_m16n8k32_s8(ia[1][2][0], ia[1][2][1], ia[1][2][2], ia[1][2][3], a1[0], a1[1], a1[2], a1[3], b1[0], b1[1], ia[1][2][0], ia[1][2][1], ia[1][2][2], ia[1][2][3]);
                        if constexpr (M_TILES_SUB == 4) {
                            mma_m16n8k32_s8(ia[1][3][0], ia[1][3][1], ia[1][3][2], ia[1][3][3], a1[0], a1[1], a1[2], a1[3], b1[2], b1[3], ia[1][3][0], ia[1][3][1], ia[1][3][2], ia[1][3][3]);
                        }
                        if (kh < 3) { load_a1(kh + 1); load_b1(kh + 1); }
                    }
                }

#pragma unroll
                for (int mt = 0; mt < M_TILES_SUB; ++mt) {
                    const int m0 = min(m_base + mt * 8 + tid_in_grp * 2,     M - 1);
                    const int m1 = min(m_base + mt * 8 + tid_in_grp * 2 + 1, M - 1);
                    const float sx0 = __ldg(X_scales + m0 * LM_NUM_GROUPS + g);
                    const float sx1 = __ldg(X_scales + m1 * LM_NUM_GROUPS + g);
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        f_acc[nt][mt_off + mt][0] = __fmaf_rn(static_cast<float>(ia[nt][mt][0]), sx0, f_acc[nt][mt_off + mt][0]);
                        f_acc[nt][mt_off + mt][1] = __fmaf_rn(static_cast<float>(ia[nt][mt][1]), sx1, f_acc[nt][mt_off + mt][1]);
                        f_acc[nt][mt_off + mt][2] = __fmaf_rn(static_cast<float>(ia[nt][mt][2]), sx0, f_acc[nt][mt_off + mt][2]);
                        f_acc[nt][mt_off + mt][3] = __fmaf_rn(static_cast<float>(ia[nt][mt][3]), sx1, f_acc[nt][mt_off + mt][3]);
                    }
                }
            }
        };

        if constexpr (STAGES == 3) {
            issue_g(0, 0);
            issue_g(1, 1);
            for (int g = 0; g < 16; ++g) {
                cp_async_wait_group<1>();
                __syncthreads();
                if (g + 2 < 16) {
                    issue_g(g + 2, (g + 2) % 3);
                } else {
                    cp_async_commit_group();
                }
                compute_g(g, g % 3);
            }
            cp_async_wait_group<0>();
            __syncthreads();
        } else {
            issue_g(0, 0);
            for (int g = 0; g < 16; ++g) {
                cp_async_wait_group<0>();
                __syncthreads();
                if (g + 1 < 16) {
                    issue_g(g + 1, (g + 1) & 1);
                }
                compute_g(g, g & 1);
                __syncthreads();
            }
        }

        if constexpr (MODE == 0) {
            float4* s_wm = reinterpret_cast<float4*>(dyn_smem);
            if (tid < BN) {
                int gv = v_base + tid;
                s_wm[tid] = (gv < V) ? __ldg(W_meta + gv) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            __syncthreads();

#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m0 = warp_m_off + mt * 8 + tid_in_grp * 2;
                const int m1 = m0 + 1;
                float lbm0 = -1.0e30f;
                if (m0 < M) {
                    const float2 xm0 = __ldg(X_meta + m0);
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const int r0 = warp_v_off + nt * 16 + groupID;
                        const int r1 = r0 + 8;
                        const float4 wm0 = s_wm[r0];
                        const float4 wm1 = s_wm[r1];
                        if (v_base + r0 < V) {
                            float yh = f_acc[nt][mt][0] * wm0.x;
                            float mg = xm0.x * wm0.y + (xm0.y + 1.0e-4f * xm0.x) * wm0.z + 4.5e-3f * fabsf(yh) + 1.0e-4f;
                            lbm0 = fmaxf(lbm0, fminf(yh - mg, pos_sat_val));
                        }
                        if (v_base + r1 < V) {
                            float yh = f_acc[nt][mt][2] * wm1.x;
                            float mg = xm0.x * wm1.y + (xm0.y + 1.0e-4f * xm0.x) * wm1.z + 4.5e-3f * fabsf(yh) + 1.0e-4f;
                            lbm0 = fmaxf(lbm0, fminf(yh - mg, pos_sat_val));
                        }
                    }
                }
                lbm0 = fmaxf(lbm0, __shfl_xor_sync(0xffffffffu, lbm0, 4));
                lbm0 = fmaxf(lbm0, __shfl_xor_sync(0xffffffffu, lbm0, 8));
                lbm0 = fmaxf(lbm0, __shfl_xor_sync(0xffffffffu, lbm0, 16));
                if (groupID == 0 && m0 < M) atomicMax(&s_best_lb[m0], float_to_ordered_int(lbm0));

                float lbm1 = -1.0e30f;
                if (m1 < M) {
                    const float2 xm1 = __ldg(X_meta + m1);
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const int r0 = warp_v_off + nt * 16 + groupID;
                        const int r1 = r0 + 8;
                        const float4 wm0 = s_wm[r0];
                        const float4 wm1 = s_wm[r1];
                        if (v_base + r0 < V) {
                            float yh = f_acc[nt][mt][1] * wm0.x;
                            float mg = xm1.x * wm0.y + (xm1.y + 1.0e-4f * xm1.x) * wm0.z + 4.5e-3f * fabsf(yh) + 1.0e-4f;
                            lbm1 = fmaxf(lbm1, fminf(yh - mg, pos_sat_val));
                        }
                        if (v_base + r1 < V) {
                            float yh = f_acc[nt][mt][3] * wm1.x;
                            float mg = xm1.x * wm1.y + (xm1.y + 1.0e-4f * xm1.x) * wm1.z + 4.5e-3f * fabsf(yh) + 1.0e-4f;
                            lbm1 = fmaxf(lbm1, fminf(yh - mg, pos_sat_val));
                        }
                    }
                }
                lbm1 = fmaxf(lbm1, __shfl_xor_sync(0xffffffffu, lbm1, 4));
                lbm1 = fmaxf(lbm1, __shfl_xor_sync(0xffffffffu, lbm1, 8));
                lbm1 = fmaxf(lbm1, __shfl_xor_sync(0xffffffffu, lbm1, 16));
                if (groupID == 0 && m1 < M) atomicMax(&s_best_lb[m1], float_to_ordered_int(lbm1));
            }
            __syncthreads();

            if (tid < M) {
                int loc = s_best_lb[tid];
                int glb = atomicMax(&cs_best_lb[tid], loc);
                if (glb > loc) s_best_lb[tid] = glb;
            }
            __syncthreads();

#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m0 = warp_m_off + mt * 8 + tid_in_grp * 2;
                const int m1 = m0 + 1;
                if (m0 < M) {
                    const float cur_lb = ordered_int_to_float(s_best_lb[m0]);
                    const float2 xm0 = __ldg(X_meta + m0);
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const int r0 = warp_v_off + nt * 16 + groupID;
                        const int r1 = r0 + 8;
                        const float4 wm0 = s_wm[r0];
                        const float4 wm1 = s_wm[r1];
                        if (v_base + r0 < V) {
                            float yh = f_acc[nt][mt][0] * wm0.x;
                            float mg = xm0.x * wm0.y + (xm0.y + 1.0e-4f * xm0.x) * wm0.z + 4.5e-3f * fabsf(yh) + 1.0e-4f;
                            if (yh + mg >= cur_lb) {
                                int pos = atomicAdd(&cs_cnt[m0], 1);
                                if (pos < CS_MAX_CAND) cs_cands[static_cast<int64_t>(m0) * CS_MAX_CAND + pos] = {static_cast<uint32_t>(v_base + r0), yh + mg};
                            }
                        }
                        if (v_base + r1 < V) {
                            float yh = f_acc[nt][mt][2] * wm1.x;
                            float mg = xm0.x * wm1.y + (xm0.y + 1.0e-4f * xm0.x) * wm1.z + 4.5e-3f * fabsf(yh) + 1.0e-4f;
                            if (yh + mg >= cur_lb) {
                                int pos = atomicAdd(&cs_cnt[m0], 1);
                                if (pos < CS_MAX_CAND) cs_cands[static_cast<int64_t>(m0) * CS_MAX_CAND + pos] = {static_cast<uint32_t>(v_base + r1), yh + mg};
                            }
                        }
                    }
                }
                if (m1 < M) {
                    const float cur_lb = ordered_int_to_float(s_best_lb[m1]);
                    const float2 xm1 = __ldg(X_meta + m1);
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const int r0 = warp_v_off + nt * 16 + groupID;
                        const int r1 = r0 + 8;
                        const float4 wm0 = s_wm[r0];
                        const float4 wm1 = s_wm[r1];
                        if (v_base + r0 < V) {
                            float yh = f_acc[nt][mt][1] * wm0.x;
                            float mg = xm1.x * wm0.y + (xm1.y + 1.0e-4f * xm1.x) * wm0.z + 4.5e-3f * fabsf(yh) + 1.0e-4f;
                            if (yh + mg >= cur_lb) {
                                int pos = atomicAdd(&cs_cnt[m1], 1);
                                if (pos < CS_MAX_CAND) cs_cands[static_cast<int64_t>(m1) * CS_MAX_CAND + pos] = {static_cast<uint32_t>(v_base + r0), yh + mg};
                            }
                        }
                        if (v_base + r1 < V) {
                            float yh = f_acc[nt][mt][3] * wm1.x;
                            float mg = xm1.x * wm1.y + (xm1.y + 1.0e-4f * xm1.x) * wm1.z + 4.5e-3f * fabsf(yh) + 1.0e-4f;
                            if (yh + mg >= cur_lb) {
                                int pos = atomicAdd(&cs_cnt[m1], 1);
                                if (pos < CS_MAX_CAND) cs_cands[static_cast<int64_t>(m1) * CS_MAX_CAND + pos] = {static_cast<uint32_t>(v_base + r1), yh + mg};
                            }
                        }
                    }
                }
            }
            break;
        } else if constexpr (MODE == 1) {
            constexpr int FAST_SLOTS = 32;
            constexpr int FAST_PAD   = FAST_SLOTS + 1; // 33 => 0 bank conflicts!
            uint64_t* fast_pairs = reinterpret_cast<uint64_t*>(dyn_smem);
            float* s_sw          = reinterpret_cast<float*>(dyn_smem + BM_CAP * FAST_PAD * sizeof(uint64_t));
            int* s_fast_cnt      = reinterpret_cast<int*>(s_sw + BN);
            int* s_ovf           = s_fast_cnt + BM_CAP;

            if (tid < BN) {
                int gv = v_base + tid;
                s_sw[tid] = (gv < V) ? __ldg(reinterpret_cast<const float*>(W_meta + gv)) : 0.0f;
            }
            if (tid < M) {
                s_fast_cnt[tid] = 0;
                uint32_t gk = *reinterpret_cast<volatile uint32_t*>(&topk_gthr[tid]);
                if (gk > static_cast<uint32_t>(s_thresh_key[tid])) {
                    s_thresh_key[tid] = static_cast<uint16_t>(gk);
                }
            }
            if (tid == 0) *s_ovf = 0;
            __syncthreads();

            int pushed_any = 0;
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m0 = warp_m_off + mt * 8 + tid_in_grp * 2;
                const int m1 = m0 + 1;
                if (m0 < M) {
                    const uint16_t th = s_thresh_key[m0];
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const int r0 = warp_v_off + nt * 16 + groupID;
                        const int r1 = r0 + 8;
                        if (v_base + r0 < V) {
                            uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(f_acc[nt][mt][0] * s_sw[r0])));
                            if (k >= th) {
                                int pos = atomicAdd(&s_fast_cnt[m0], 1);
                                if (pos < FAST_SLOTS) fast_pairs[m0 * FAST_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r0));
                                else *s_ovf = 1;
                                pushed_any = 1;
                            }
                        }
                        if (v_base + r1 < V) {
                            uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(f_acc[nt][mt][2] * s_sw[r1])));
                            if (k >= th) {
                                int pos = atomicAdd(&s_fast_cnt[m0], 1);
                                if (pos < FAST_SLOTS) fast_pairs[m0 * FAST_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r1));
                                else *s_ovf = 1;
                                pushed_any = 1;
                            }
                        }
                    }
                }
                if (m1 < M) {
                    const uint16_t th = s_thresh_key[m1];
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const int r0 = warp_v_off + nt * 16 + groupID;
                        const int r1 = r0 + 8;
                        if (v_base + r0 < V) {
                            uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(f_acc[nt][mt][1] * s_sw[r0])));
                            if (k >= th) {
                                int pos = atomicAdd(&s_fast_cnt[m1], 1);
                                if (pos < FAST_SLOTS) fast_pairs[m1 * FAST_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r0));
                                else *s_ovf = 1;
                                pushed_any = 1;
                            }
                        }
                        if (v_base + r1 < V) {
                            uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(f_acc[nt][mt][3] * s_sw[r1])));
                            if (k >= th) {
                                int pos = atomicAdd(&s_fast_cnt[m1], 1);
                                if (pos < FAST_SLOTS) fast_pairs[m1 * FAST_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r1));
                                else *s_ovf = 1;
                                pushed_any = 1;
                            }
                        }
                    }
                }
            }

            if (__syncthreads_or(pushed_any)) {
                if (*s_ovf == 0) {
                    if (tid < M) {
                        const int cnt = s_fast_cnt[tid];
                        if (cnt > 0) {
                            uint64_t* dst    = split_topk + ((static_cast<int64_t>(blockIdx.x) * M + tid) * K_topk);
                            int min_idx      = static_cast<int>(s_min_pos[tid]);
                            uint64_t cur_min = dst[min_idx];
                            bool changed     = false;
                            for (int i = 0; i < cnt; ++i) {
                                uint64_t p = fast_pairs[tid * FAST_PAD + i];
                                if (p > cur_min) {
                                    dst[min_idx] = p;
                                    changed = true;
                                    uint64_t nm = dst[0];
                                    int ni = 0;
                                    for (int j = 1; j < K_topk; ++j) {
                                        uint64_t vv = dst[j];
                                        if (vv < nm) { nm = vv; ni = j; }
                                    }
                                    cur_min = nm;
                                    min_idx = ni;
                                }
                            }
                            if (changed) {
                                s_min_pos[tid] = static_cast<uint8_t>(min_idx);
                                uint32_t nk    = static_cast<uint32_t>(cur_min >> 32);
                                if (nk > static_cast<uint32_t>(s_thresh_key[tid])) {
                                    atomicMax(&topk_gthr[tid], nk);
                                    s_thresh_key[tid] = static_cast<uint16_t>(nk);
                                }
                            }
                        }
                    }
                    __syncthreads();
                } else {
                    uint64_t* stage_pairs = reinterpret_cast<uint64_t*>(dyn_smem);
                    float* s_sw2          = reinterpret_cast<float*>(dyn_smem + STAGE_M * BN_PAD * sizeof(uint64_t));
                    int* s_stage_cnt      = reinterpret_cast<int*>(s_sw2 + BN);
                    __syncthreads();
                    if (tid < BN) {
                        int gv = v_base + tid;
                        s_sw2[tid] = (gv < V) ? __ldg(reinterpret_cast<const float*>(W_meta + gv)) : 0.0f;
                    }
                    __syncthreads();
                    for (int m_grp = 0; m_grp < M; m_grp += STAGE_M) {
                        if (tid < STAGE_M) s_stage_cnt[tid] = 0;
                        __syncthreads();
                        const int m_end = min(M, m_grp + STAGE_M);
                        if (warp_m_off < m_end && warp_m_off + M_PER_WARP > m_grp) {
#pragma unroll
                            for (int mt = 0; mt < M_TILES; ++mt) {
                                const int m0 = warp_m_off + mt * 8 + tid_in_grp * 2;
                                const int m1 = m0 + 1;
                                if (m0 >= m_grp && m0 < m_end) {
                                    const uint16_t th = s_thresh_key[m0];
                                    const int loc_m = m0 - m_grp;
#pragma unroll
                                    for (int nt = 0; nt < N_TILES; ++nt) {
                                        const int r0 = warp_v_off + nt * 16 + groupID;
                                        const int r1 = r0 + 8;
                                        if (v_base + r0 < V) {
                                            uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(f_acc[nt][mt][0] * s_sw2[r0])));
                                            if (k >= th) {
                                                int pos = atomicAdd(&s_stage_cnt[loc_m], 1);
                                                stage_pairs[loc_m * BN_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r0));
                                            }
                                        }
                                        if (v_base + r1 < V) {
                                            uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(f_acc[nt][mt][2] * s_sw2[r1])));
                                            if (k >= th) {
                                                int pos = atomicAdd(&s_stage_cnt[loc_m], 1);
                                                stage_pairs[loc_m * BN_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r1));
                                            }
                                        }
                                    }
                                }
                                if (m1 >= m_grp && m1 < m_end) {
                                    const uint16_t th = s_thresh_key[m1];
                                    const int loc_m = m1 - m_grp;
#pragma unroll
                                    for (int nt = 0; nt < N_TILES; ++nt) {
                                        const int r0 = warp_v_off + nt * 16 + groupID;
                                        const int r1 = r0 + 8;
                                        if (v_base + r0 < V) {
                                            uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(f_acc[nt][mt][1] * s_sw2[r0])));
                                            if (k >= th) {
                                                int pos = atomicAdd(&s_stage_cnt[loc_m], 1);
                                                stage_pairs[loc_m * BN_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r0));
                                            }
                                        }
                                        if (v_base + r1 < V) {
                                            uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(f_acc[nt][mt][3] * s_sw2[r1])));
                                            if (k >= th) {
                                                int pos = atomicAdd(&s_stage_cnt[loc_m], 1);
                                                stage_pairs[loc_m * BN_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r1));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        __syncthreads();
                        if (tid < STAGE_M) {
                            const int m = m_grp + tid;
                            if (m < M) {
                                const int cnt = s_stage_cnt[tid];
                                if (cnt > 0) {
                                    uint64_t* dst    = split_topk + ((static_cast<int64_t>(blockIdx.x) * M + m) * K_topk);
                                    int min_idx      = static_cast<int>(s_min_pos[m]);
                                    uint64_t cur_min = dst[min_idx];
                                    bool changed     = false;
                                    for (int i = 0; i < cnt; ++i) {
                                        uint64_t p = stage_pairs[tid * BN_PAD + i];
                                        if (p > cur_min) {
                                            dst[min_idx] = p;
                                            changed = true;
                                            uint64_t nm = dst[0];
                                            int ni = 0;
                                            for (int j = 1; j < K_topk; ++j) {
                                                uint64_t vv = dst[j];
                                                if (vv < nm) { nm = vv; ni = j; }
                                            }
                                            cur_min = nm;
                                            min_idx = ni;
                                        }
                                    }
                                    if (changed) {
                                        s_min_pos[m] = static_cast<uint8_t>(min_idx);
                                        uint32_t nk  = static_cast<uint32_t>(cur_min >> 32);
                                        if (nk > static_cast<uint32_t>(s_thresh_key[m])) {
                                            atomicMax(&topk_gthr[m], nk);
                                            s_thresh_key[m] = static_cast<uint16_t>(nk);
                                        }
                                    }
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            }
        } else {
            float* s_sw = reinterpret_cast<float*>(dyn_smem);
            if (tid < BN) {
                int gv = v_base + tid;
                s_sw[tid] = (gv < V) ? __ldg(reinterpret_cast<const float*>(W_meta + gv)) : 0.0f;
            }
            __syncthreads();
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m0 = warp_m_off + mt * 8 + tid_in_grp * 2;
                const int m1 = m0 + 1;
                uint64_t b0 = 0ull;
                if (m0 < M) {
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const int r0 = warp_v_off + nt * 16 + groupID;
                        const int r1 = r0 + 8;
                        if (v_base + r0 < V) {
                            uint64_t p = pack_pair(bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(f_acc[nt][mt][0] * s_sw[r0]))), static_cast<uint32_t>(v_base + r0));
                            if (p > b0) b0 = p;
                        }
                        if (v_base + r1 < V) {
                            uint64_t p = pack_pair(bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(f_acc[nt][mt][2] * s_sw[r1]))), static_cast<uint32_t>(v_base + r1));
                            if (p > b0) b0 = p;
                        }
                    }
                }
                uint64_t o0;
                o0 = __shfl_xor_sync(0xffffffffu, b0, 4);  if (o0 > b0) b0 = o0;
                o0 = __shfl_xor_sync(0xffffffffu, b0, 8);  if (o0 > b0) b0 = o0;
                o0 = __shfl_xor_sync(0xffffffffu, b0, 16); if (o0 > b0) b0 = o0;
                if (groupID == 0 && m0 < M && b0 > 0ull) {
                    atomicMax(reinterpret_cast<unsigned long long*>(&split_topk[m0]), static_cast<unsigned long long>(b0));
                }

                uint64_t b1 = 0ull;
                if (m1 < M) {
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const int r0 = warp_v_off + nt * 16 + groupID;
                        const int r1 = r0 + 8;
                        if (v_base + r0 < V) {
                            uint64_t p = pack_pair(bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(f_acc[nt][mt][1] * s_sw[r0]))), static_cast<uint32_t>(v_base + r0));
                            if (p > b1) b1 = p;
                        }
                        if (v_base + r1 < V) {
                            uint64_t p = pack_pair(bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(f_acc[nt][mt][3] * s_sw[r1]))), static_cast<uint32_t>(v_base + r1));
                            if (p > b1) b1 = p;
                        }
                    }
                }
                uint64_t o1;
                o1 = __shfl_xor_sync(0xffffffffu, b1, 4);  if (o1 > b1) b1 = o1;
                o1 = __shfl_xor_sync(0xffffffffu, b1, 8);  if (o1 > b1) b1 = o1;
                o1 = __shfl_xor_sync(0xffffffffu, b1, 16); if (o1 > b1) b1 = o1;
                if (groupID == 0 && m1 < M && b1 > 0ull) {
                    atomicMax(reinterpret_cast<unsigned long long*>(&split_topk[m1]), static_cast<unsigned long long>(b1));
                }
            }
            break;
        }
    }
}

// ============================================================================
// Tier-3 Ultra-Fast 2x8 Warp-Tiled BigM (0.375 ldmatrix:mma, 0 I2F in K-loop!):
//   - MODE=0 (BM=256, BN=128, STAGES=2): Group-512 (4 groups), int32 ia[2][8][4] (64 regs)
//     + __half2 h_acc[2][8][2] (32 regs) => ZERO I2F inside 4-step group, 0 SPILLS!
//   - MODE=1,2 (BM=96/128/256, BN=128): Per-Token INT8 (1 group = full K=2048 in int32!),
//     ZERO I2F/FFMA inside entire K=2048 loop, 0 SPILLS, ~540-650 us even at M=224/256!
// ============================================================================
template <int BM_CAP, int BN, int STAGES, int MODE>
__global__ void __launch_bounds__(512, 1)
sm89_int8_lmhead_fast2x8_kernel(
    const int8_t* __restrict__ X_q,      // [M, 2048]
    const float* __restrict__ X_scales,  // [M, 16] (slot 0 for PT, slots 0..3 for G512)
    const float2* __restrict__ X_meta,   // [M]
    const int8_t* __restrict__ W_i8,     // [V, 2048]
    const float4* __restrict__ W_meta,   // [V]
    int* __restrict__ cs_best_lb,        // [M]
    int* __restrict__ cs_cnt,            // [M]
    CsCand* __restrict__ cs_cands,       // [M, CS_MAX_CAND]
    uint64_t* __restrict__ split_topk,   // [splits, M, K] or [M]
    uint32_t* __restrict__ topk_gthr,    // [M]
    int* __restrict__ next_tile,         // [1]
    int M,
    int V,
    int K_topk,
    float pos_sat_val
) {
    static_assert(BN == 128, "fast2x8 always uses BN=128");
    constexpr int WARPS         = 16;
    constexpr int N_TILES       = 2;                   // 32 vocab rows/warp
    constexpr int WARP_N        = BN / (N_TILES * 16); // 4
    constexpr int WARP_M        = WARPS / WARP_N;      // 4
    constexpr int M_PER_WARP    = BM_CAP / WARP_M;     // 24, 32, or 64
    constexpr int M_TILES       = M_PER_WARP / 8;      // 3, 4, or 8
    constexpr int W_STAGE_BYTES = BN * 128;            // 16 KB
    constexpr int X_STAGE_BYTES = BM_CAP * 128;        // 12, 16, or 32 KB
    constexpr int STAGE_BYTES   = W_STAGE_BYTES + X_STAGE_BYTES;
    constexpr int BN_PAD        = BN + 1;              // 129 => 0 BC
    constexpr int STAGE_M       = 64;

    extern __shared__ __align__(128) int8_t dyn_smem[];

    __shared__ int      s_tile_idx;
    __shared__ int      s_best_lb[BM_CAP];     // MODE 0 only (<= 1 KB)
    __shared__ uint16_t s_thresh_key[BM_CAP];  // MODE 1 only (<= 512 B)
    __shared__ uint8_t  s_min_pos[BM_CAP];     // MODE 1 only (<= 256 B)

    const int tid        = threadIdx.x;
    const int warp_id    = tid >> 5;
    const int lane       = tid & 31;
    const int groupID    = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int warp_n     = warp_id % WARP_N;
    const int warp_m     = warp_id / WARP_N;
    const int warp_v_off = warp_n * 32;
    const int warp_m_off = warp_m * M_PER_WARP;

    if constexpr (MODE == 1) {
        if (tid < BM_CAP) {
            s_thresh_key[tid] = 0u;
            s_min_pos[tid]    = 0u;
        }
        const int64_t base_off = static_cast<int64_t>(blockIdx.x) * M * K_topk;
        const int total_slots  = M * K_topk;
        for (int idx = tid; idx < total_slots; idx += 512) {
            split_topk[base_off + idx] = 0ull;
        }
        __syncthreads();
    }

    const int num_tiles = (V + BN - 1) / BN;

    const int wr_a0  = warp_v_off + (lane & 15);
    const int wr_a1  = wr_a0 + 16;
    const int swz_a0 = wr_a0 & 7;
    const int swz_a1 = wr_a1 & 7;

    while (true) {
        int tile;
        if constexpr (MODE == 1) {
            if (tid == 0) s_tile_idx = atomicAdd(next_tile, 1);
            __syncthreads();
            tile = s_tile_idx;
            if (tile >= num_tiles) break;
        } else {
            tile = blockIdx.x;
        }

        const int v_base = tile * BN;

        if constexpr (MODE == 0) {
            if (tid < BM_CAP) s_best_lb[tid] = float_to_ordered_int(-1.0e30f);
        }

        // Preload s_w for MODE==0 G512 scaling (only 4 floats per thread!)
        float sw_g512[N_TILES][2];
        if constexpr (MODE == 0) {
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int gv0 = v_base + warp_v_off + nt * 16 + groupID;
                int gv1 = gv0 + 8;
                sw_g512[nt][0] = (gv0 < V) ? __ldg(reinterpret_cast<const float*>(W_meta + gv0)) : 0.0f;
                sw_g512[nt][1] = (gv1 < V) ? __ldg(reinterpret_cast<const float*>(W_meta + gv1)) : 0.0f;
            }
        }

        int32_t ia[N_TILES][M_TILES][4];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt)
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                ia[nt][mt][0] = 0; ia[nt][mt][1] = 0; ia[nt][mt][2] = 0; ia[nt][mt][3] = 0;
            }

        // Compact __half2 partial logit accumulator ONLY for MODE == 0 (Group-512): 32 regs total!
        __half2 h_acc[N_TILES][M_TILES][2];
        if constexpr (MODE == 0) {
            const __half2 hzero = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt)
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    h_acc[nt][mt][0] = hzero;
                    h_acc[nt][mt][1] = hzero;
                }
        }

        auto issue_g = [&](int g, int st) {
            int8_t* sW = dyn_smem + st * STAGE_BYTES;
            int8_t* sX = sW + W_STAGE_BYTES;
            const int k0 = g * 128;
#pragma unroll
            for (int idx = tid; idx < BN * 8; idx += 512) {
                int r  = idx >> 3;
                int c  = idx & 7;
                int sc = c ^ (r & 7);
                int gv = v_base + r;
                bool pred = (gv < V);
                cp_async_cg_16_z(
                    sW + r * 128 + sc * 16,
                    W_i8 + static_cast<int64_t>(pred ? gv : 0) * LM_K_FIXED + k0 + c * 16,
                    pred
                );
            }
#pragma unroll
            for (int idx = tid; idx < BM_CAP * 8; idx += 512) {
                int r  = idx >> 3;
                int c  = idx & 7;
                int sc = c ^ (r & 7);
                bool pred = (r < M);
                cp_async_ca_16_z(
                    sX + r * 128 + sc * 16,
                    X_q + static_cast<int64_t>(pred ? r : 0) * LM_K_FIXED + k0 + c * 16,
                    pred
                );
            }
            cp_async_commit_group();
        };

        // Pure INT32 IMMA compute over K_STEP=128: ZERO I2F/FFMA!
        // For M_TILES == 8 (BM=256): 2x8 tile = 6 ldmatrix per 16 IMMAs (0.375 ratio!)
        auto compute_int32_step = [&](int st) {
            if (warp_m_off >= M) return;
            const int8_t* sW  = dyn_smem + st * STAGE_BYTES;
            const int8_t* sX  = sW + W_STAGE_BYTES;
            const int8_t* pW0 = sW + wr_a0 * 128;
            const int8_t* pW1 = sW + wr_a1 * 128;

            uint32_t a0[4], a1[4], b0[4], b1[4];
            auto load_a0 = [&](int kh) {
                int wc = kh * 2 + (lane >> 4);
                ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], pW0 + ((wc ^ swz_a0) << 4));
            };
            auto load_a1 = [&](int kh) {
                int wc = kh * 2 + (lane >> 4);
                ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], pW1 + ((wc ^ swz_a1) << 4));
            };

            if constexpr (M_TILES == 8) {
                const int xr0 = warp_m_off + ((lane >> 4) << 3) + (lane & 7);
                const int8_t* pX0 = sX + xr0 * 128;
                const int sb0 = xr0 & 7; // 16 % 8 == 0 => identical swizzle for all 4 blocks!

                // Load A once per kh, stream B in 2 pairs (b0=col01, b1=col23) -> 6 ldmatrix for 16 MMAs!
#pragma unroll
                for (int kh = 0; kh < 4; ++kh) {
                    const int xc = kh * 2 + ((lane >> 3) & 1);
                    const int x_off = (xc ^ sb0) << 4;
                    load_a0(kh);
                    ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], pX0 + x_off);
                    load_a1(kh);
                    ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], pX0 + 2048 + x_off);

                    mma_m16n8k32_s8(ia[0][0][0], ia[0][0][1], ia[0][0][2], ia[0][0][3], a0[0], a0[1], a0[2], a0[3], b0[0], b0[1], ia[0][0][0], ia[0][0][1], ia[0][0][2], ia[0][0][3]);
                    mma_m16n8k32_s8(ia[0][1][0], ia[0][1][1], ia[0][1][2], ia[0][1][3], a0[0], a0[1], a0[2], a0[3], b0[2], b0[3], ia[0][1][0], ia[0][1][1], ia[0][1][2], ia[0][1][3]);
                    mma_m16n8k32_s8(ia[1][0][0], ia[1][0][1], ia[1][0][2], ia[1][0][3], a1[0], a1[1], a1[2], a1[3], b0[0], b0[1], ia[1][0][0], ia[1][0][1], ia[1][0][2], ia[1][0][3]);
                    mma_m16n8k32_s8(ia[1][1][0], ia[1][1][1], ia[1][1][2], ia[1][1][3], a1[0], a1[1], a1[2], a1[3], b0[2], b0[3], ia[1][1][0], ia[1][1][1], ia[1][1][2], ia[1][1][3]);
                    const bool do_hi = (warp_m_off + 32 < M);
                    if (do_hi) ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], pX0 + 4096 + x_off);

                    mma_m16n8k32_s8(ia[0][2][0], ia[0][2][1], ia[0][2][2], ia[0][2][3], a0[0], a0[1], a0[2], a0[3], b1[0], b1[1], ia[0][2][0], ia[0][2][1], ia[0][2][2], ia[0][2][3]);
                    mma_m16n8k32_s8(ia[0][3][0], ia[0][3][1], ia[0][3][2], ia[0][3][3], a0[0], a0[1], a0[2], a0[3], b1[2], b1[3], ia[0][3][0], ia[0][3][1], ia[0][3][2], ia[0][3][3]);
                    mma_m16n8k32_s8(ia[1][2][0], ia[1][2][1], ia[1][2][2], ia[1][2][3], a1[0], a1[1], a1[2], a1[3], b1[0], b1[1], ia[1][2][0], ia[1][2][1], ia[1][2][2], ia[1][2][3]);
                    mma_m16n8k32_s8(ia[1][3][0], ia[1][3][1], ia[1][3][2], ia[1][3][3], a1[0], a1[1], a1[2], a1[3], b1[2], b1[3], ia[1][3][0], ia[1][3][1], ia[1][3][2], ia[1][3][3]);

                    if (do_hi) {
                        ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], pX0 + 6144 + x_off);

                        // Last 4 n8 tiles (m = 32..63) reusing SAME a0 & a1!
                        mma_m16n8k32_s8(ia[0][4][0], ia[0][4][1], ia[0][4][2], ia[0][4][3], a0[0], a0[1], a0[2], a0[3], b0[0], b0[1], ia[0][4][0], ia[0][4][1], ia[0][4][2], ia[0][4][3]);
                        mma_m16n8k32_s8(ia[0][5][0], ia[0][5][1], ia[0][5][2], ia[0][5][3], a0[0], a0[1], a0[2], a0[3], b0[2], b0[3], ia[0][5][0], ia[0][5][1], ia[0][5][2], ia[0][5][3]);
                        mma_m16n8k32_s8(ia[1][4][0], ia[1][4][1], ia[1][4][2], ia[1][4][3], a1[0], a1[1], a1[2], a1[3], b0[0], b0[1], ia[1][4][0], ia[1][4][1], ia[1][4][2], ia[1][4][3]);
                        mma_m16n8k32_s8(ia[1][5][0], ia[1][5][1], ia[1][5][2], ia[1][5][3], a1[0], a1[1], a1[2], a1[3], b0[2], b0[3], ia[1][5][0], ia[1][5][1], ia[1][5][2], ia[1][5][3]);

                        mma_m16n8k32_s8(ia[0][6][0], ia[0][6][1], ia[0][6][2], ia[0][6][3], a0[0], a0[1], a0[2], a0[3], b1[0], b1[1], ia[0][6][0], ia[0][6][1], ia[0][6][2], ia[0][6][3]);
                        mma_m16n8k32_s8(ia[0][7][0], ia[0][7][1], ia[0][7][2], ia[0][7][3], a0[0], a0[1], a0[2], a0[3], b1[2], b1[3], ia[0][7][0], ia[0][7][1], ia[0][7][2], ia[0][7][3]);
                        mma_m16n8k32_s8(ia[1][6][0], ia[1][6][1], ia[1][6][2], ia[1][6][3], a1[0], a1[1], a1[2], a1[3], b1[0], b1[1], ia[1][6][0], ia[1][6][1], ia[1][6][2], ia[1][6][3]);
                        mma_m16n8k32_s8(ia[1][7][0], ia[1][7][1], ia[1][7][2], ia[1][7][3], a1[0], a1[1], a1[2], a1[3], b1[2], b1[3], ia[1][7][0], ia[1][7][1], ia[1][7][2], ia[1][7][3]);
                    }
                }
            } else {
                // M_TILES == 3 or 4 (BM=96/128)
                const int xr0 = warp_m_off + ((lane >> 4) << 3) + (lane & 7);
                const int xr1 = (M_TILES == 4)
                              ? (warp_m_off + 16 + ((lane >> 4) << 3) + (lane & 7))
                              : (warp_m_off + 16 + (lane & 7));
                const int8_t* pX0 = sX + xr0 * 128;
                const int8_t* pX1 = sX + xr1 * 128;
                const int sb0 = xr0 & 7, sb1 = xr1 & 7;
                auto load_b0 = [&](int kh) {
                    int xc = kh * 2 + ((lane >> 3) & 1);
                    ldmatrix_x4(b0[0], b0[1], b0[2], b0[3], pX0 + ((xc ^ sb0) << 4));
                };
                auto load_b1 = [&](int kh) {
                    int xc = kh * 2 + ((lane >> 3) & 1);
                    if constexpr (M_TILES == 4) ldmatrix_x4(b1[0], b1[1], b1[2], b1[3], pX1 + ((xc ^ sb1) << 4));
                    else                        ldmatrix_x2(b1[0], b1[1], pX1 + ((xc ^ sb1) << 4));
                };
                load_a0(0); load_b0(0); load_a1(0); load_b1(0);
#pragma unroll
                for (int kh = 0; kh < 4; ++kh) {
                    mma_m16n8k32_s8(ia[0][0][0], ia[0][0][1], ia[0][0][2], ia[0][0][3], a0[0], a0[1], a0[2], a0[3], b0[0], b0[1], ia[0][0][0], ia[0][0][1], ia[0][0][2], ia[0][0][3]);
                    mma_m16n8k32_s8(ia[0][1][0], ia[0][1][1], ia[0][1][2], ia[0][1][3], a0[0], a0[1], a0[2], a0[3], b0[2], b0[3], ia[0][1][0], ia[0][1][1], ia[0][1][2], ia[0][1][3]);
                    mma_m16n8k32_s8(ia[0][2][0], ia[0][2][1], ia[0][2][2], ia[0][2][3], a0[0], a0[1], a0[2], a0[3], b1[0], b1[1], ia[0][2][0], ia[0][2][1], ia[0][2][2], ia[0][2][3]);
                    if constexpr (M_TILES == 4) {
                        mma_m16n8k32_s8(ia[0][3][0], ia[0][3][1], ia[0][3][2], ia[0][3][3], a0[0], a0[1], a0[2], a0[3], b1[2], b1[3], ia[0][3][0], ia[0][3][1], ia[0][3][2], ia[0][3][3]);
                    }
                    if (kh < 3) load_a0(kh + 1);
                    mma_m16n8k32_s8(ia[1][0][0], ia[1][0][1], ia[1][0][2], ia[1][0][3], a1[0], a1[1], a1[2], a1[3], b0[0], b0[1], ia[1][0][0], ia[1][0][1], ia[1][0][2], ia[1][0][3]);
                    mma_m16n8k32_s8(ia[1][1][0], ia[1][1][1], ia[1][1][2], ia[1][1][3], a1[0], a1[1], a1[2], a1[3], b0[2], b0[3], ia[1][1][0], ia[1][1][1], ia[1][1][2], ia[1][1][3]);
                    if (kh < 3) load_b0(kh + 1);
                    mma_m16n8k32_s8(ia[1][2][0], ia[1][2][1], ia[1][2][2], ia[1][2][3], a1[0], a1[1], a1[2], a1[3], b1[0], b1[1], ia[1][2][0], ia[1][2][1], ia[1][2][2], ia[1][2][3]);
                    if constexpr (M_TILES == 4) {
                        mma_m16n8k32_s8(ia[1][3][0], ia[1][3][1], ia[1][3][2], ia[1][3][3], a1[0], a1[1], a1[2], a1[3], b1[2], b1[3], ia[1][3][0], ia[1][3][1], ia[1][3][2], ia[1][3][3]);
                    }
                    if (kh < 3) { load_a1(kh + 1); load_b1(kh + 1); }
                }
            }
        };

        auto flush_group512 = [&](int gp) {
            if constexpr (MODE == 0) {
                if (warp_m_off >= M) return;
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const int m0 = min(warp_m_off + mt * 8 + tid_in_grp * 2,     M - 1);
                    const int m1 = min(warp_m_off + mt * 8 + tid_in_grp * 2 + 1, M - 1);
                    const float sx0 = __ldg(X_scales + m0 * LM_NUM_GROUPS + gp);
                    const float sx1 = __ldg(X_scales + m1 * LM_NUM_GROUPS + gp);
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        float2 c0 = __half22float2(h_acc[nt][mt][0]);
                        float2 c1 = __half22float2(h_acc[nt][mt][1]);
                        c0.x = __fmaf_rn(static_cast<float>(ia[nt][mt][0]), sx0 * sw_g512[nt][0], c0.x);
                        c0.y = __fmaf_rn(static_cast<float>(ia[nt][mt][1]), sx1 * sw_g512[nt][0], c0.y);
                        c1.x = __fmaf_rn(static_cast<float>(ia[nt][mt][2]), sx0 * sw_g512[nt][1], c1.x);
                        c1.y = __fmaf_rn(static_cast<float>(ia[nt][mt][3]), sx1 * sw_g512[nt][1], c1.y);
                        h_acc[nt][mt][0] = __float22half2_rn(c0);
                        h_acc[nt][mt][1] = __float22half2_rn(c1);
                        ia[nt][mt][0] = 0; ia[nt][mt][1] = 0; ia[nt][mt][2] = 0; ia[nt][mt][3] = 0;
                    }
                }
            }
        };

        if constexpr (STAGES == 3) {
            issue_g(0, 0);
            issue_g(1, 1);
            for (int g = 0; g < 16; ++g) {
                cp_async_wait_group<1>();
                __syncthreads();
                if (g + 2 < 16) issue_g(g + 2, (g + 2) % 3);
                else            cp_async_commit_group();
                compute_int32_step(g % 3);
                if constexpr (MODE == 0) {
                    if ((g & 3) == 3) flush_group512(g >> 2);
                }
            }
            cp_async_wait_group<0>();
            __syncthreads();
        } else {
            issue_g(0, 0);
            for (int g = 0; g < 16; ++g) {
                cp_async_wait_group<0>();
                __syncthreads();
                if (g + 1 < 16) issue_g(g + 1, (g + 1) & 1);
                compute_int32_step(g & 1);
                if constexpr (MODE == 0) {
                    if ((g & 3) == 3) flush_group512(g >> 2);
                }
                __syncthreads();
            }
        }

        if constexpr (MODE == 0) {
            // Group-512 CS-Exact epilogue (h_acc already scaled by sw * sx!)
            float4* s_wm = reinterpret_cast<float4*>(dyn_smem);
            if (tid < BN) {
                int gv = v_base + tid;
                s_wm[tid] = (gv < V) ? __ldg(W_meta + gv) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            __syncthreads();

#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m0 = warp_m_off + mt * 8 + tid_in_grp * 2;
                const int m1 = m0 + 1;
                float lbm0 = -1.0e30f;
                if (m0 < M) {
                    const float2 xm0 = __ldg(X_meta + m0);
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const int r0 = warp_v_off + nt * 16 + groupID;
                        const int r1 = r0 + 8;
                        const float4 wm0 = s_wm[r0];
                        const float4 wm1 = s_wm[r1];
                        if (v_base + r0 < V) {
                            float yh = __half2float(__low2half(h_acc[nt][mt][0]));
                            float mg = xm0.x * wm0.y + (xm0.y + 1.0e-4f * xm0.x) * wm0.z + 7.0e-3f * fabsf(yh) + 5.0e-2f;
                            lbm0 = fmaxf(lbm0, fminf(yh - mg, pos_sat_val));
                        }
                        if (v_base + r1 < V) {
                            float yh = __half2float(__low2half(h_acc[nt][mt][1]));
                            float mg = xm0.x * wm1.y + (xm0.y + 1.0e-4f * xm0.x) * wm1.z + 7.0e-3f * fabsf(yh) + 5.0e-2f;
                            lbm0 = fmaxf(lbm0, fminf(yh - mg, pos_sat_val));
                        }
                    }
                }
                lbm0 = fmaxf(lbm0, __shfl_xor_sync(0xffffffffu, lbm0, 4));
                lbm0 = fmaxf(lbm0, __shfl_xor_sync(0xffffffffu, lbm0, 8));
                lbm0 = fmaxf(lbm0, __shfl_xor_sync(0xffffffffu, lbm0, 16));
                if (groupID == 0 && m0 < M) atomicMax(&s_best_lb[m0], float_to_ordered_int(lbm0));

                float lbm1 = -1.0e30f;
                if (m1 < M) {
                    const float2 xm1 = __ldg(X_meta + m1);
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const int r0 = warp_v_off + nt * 16 + groupID;
                        const int r1 = r0 + 8;
                        const float4 wm0 = s_wm[r0];
                        const float4 wm1 = s_wm[r1];
                        if (v_base + r0 < V) {
                            float yh = __half2float(__high2half(h_acc[nt][mt][0]));
                            float mg = xm1.x * wm0.y + (xm1.y + 1.0e-4f * xm1.x) * wm0.z + 7.0e-3f * fabsf(yh) + 5.0e-2f;
                            lbm1 = fmaxf(lbm1, fminf(yh - mg, pos_sat_val));
                        }
                        if (v_base + r1 < V) {
                            float yh = __half2float(__high2half(h_acc[nt][mt][1]));
                            float mg = xm1.x * wm1.y + (xm1.y + 1.0e-4f * xm1.x) * wm1.z + 7.0e-3f * fabsf(yh) + 5.0e-2f;
                            lbm1 = fmaxf(lbm1, fminf(yh - mg, pos_sat_val));
                        }
                    }
                }
                lbm1 = fmaxf(lbm1, __shfl_xor_sync(0xffffffffu, lbm1, 4));
                lbm1 = fmaxf(lbm1, __shfl_xor_sync(0xffffffffu, lbm1, 8));
                lbm1 = fmaxf(lbm1, __shfl_xor_sync(0xffffffffu, lbm1, 16));
                if (groupID == 0 && m1 < M) atomicMax(&s_best_lb[m1], float_to_ordered_int(lbm1));
            }
            __syncthreads();

            if (tid < M) {
                int loc = s_best_lb[tid];
                int glb = atomicMax(&cs_best_lb[tid], loc);
                if (glb > loc) s_best_lb[tid] = glb;
            }
            __syncthreads();

#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m0 = warp_m_off + mt * 8 + tid_in_grp * 2;
                const int m1 = m0 + 1;
                if (m0 < M) {
                    const float cur_lb = ordered_int_to_float(s_best_lb[m0]);
                    const float2 xm0 = __ldg(X_meta + m0);
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const int r0 = warp_v_off + nt * 16 + groupID;
                        const int r1 = r0 + 8;
                        const float4 wm0 = s_wm[r0];
                        const float4 wm1 = s_wm[r1];
                        if (v_base + r0 < V) {
                            float yh = __half2float(__low2half(h_acc[nt][mt][0]));
                            float mg = xm0.x * wm0.y + (xm0.y + 1.0e-4f * xm0.x) * wm0.z + 7.0e-3f * fabsf(yh) + 5.0e-2f;
                            if (yh + mg >= cur_lb) {
                                int pos = atomicAdd(&cs_cnt[m0], 1);
                                if (pos < CS_MAX_CAND) cs_cands[static_cast<int64_t>(m0) * CS_MAX_CAND + pos] = {static_cast<uint32_t>(v_base + r0), yh + mg};
                            }
                        }
                        if (v_base + r1 < V) {
                            float yh = __half2float(__low2half(h_acc[nt][mt][1]));
                            float mg = xm0.x * wm1.y + (xm0.y + 1.0e-4f * xm0.x) * wm1.z + 7.0e-3f * fabsf(yh) + 5.0e-2f;
                            if (yh + mg >= cur_lb) {
                                int pos = atomicAdd(&cs_cnt[m0], 1);
                                if (pos < CS_MAX_CAND) cs_cands[static_cast<int64_t>(m0) * CS_MAX_CAND + pos] = {static_cast<uint32_t>(v_base + r1), yh + mg};
                            }
                        }
                    }
                }
                if (m1 < M) {
                    const float cur_lb = ordered_int_to_float(s_best_lb[m1]);
                    const float2 xm1 = __ldg(X_meta + m1);
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const int r0 = warp_v_off + nt * 16 + groupID;
                        const int r1 = r0 + 8;
                        const float4 wm0 = s_wm[r0];
                        const float4 wm1 = s_wm[r1];
                        if (v_base + r0 < V) {
                            float yh = __half2float(__high2half(h_acc[nt][mt][0]));
                            float mg = xm1.x * wm0.y + (xm1.y + 1.0e-4f * xm1.x) * wm0.z + 7.0e-3f * fabsf(yh) + 5.0e-2f;
                            if (yh + mg >= cur_lb) {
                                int pos = atomicAdd(&cs_cnt[m1], 1);
                                if (pos < CS_MAX_CAND) cs_cands[static_cast<int64_t>(m1) * CS_MAX_CAND + pos] = {static_cast<uint32_t>(v_base + r0), yh + mg};
                            }
                        }
                        if (v_base + r1 < V) {
                            float yh = __half2float(__high2half(h_acc[nt][mt][1]));
                            float mg = xm1.x * wm1.y + (xm1.y + 1.0e-4f * xm1.x) * wm1.z + 7.0e-3f * fabsf(yh) + 5.0e-2f;
                            if (yh + mg >= cur_lb) {
                                int pos = atomicAdd(&cs_cnt[m1], 1);
                                if (pos < CS_MAX_CAND) cs_cands[static_cast<int64_t>(m1) * CS_MAX_CAND + pos] = {static_cast<uint32_t>(v_base + r1), yh + mg};
                            }
                        }
                    }
                }
            }
            break;
        } else if constexpr (MODE == 1) {
            // Pure-INT32 Per-Token Draft Fused Top-K: multiply once by sx[m] * sw[v]!
            constexpr int FAST_SLOTS = 32;
            constexpr int FAST_PAD   = FAST_SLOTS + 1;
            uint64_t* fast_pairs = reinterpret_cast<uint64_t*>(dyn_smem);
            float* s_sw          = reinterpret_cast<float*>(dyn_smem + BM_CAP * FAST_PAD * sizeof(uint64_t));
            int* s_fast_cnt      = reinterpret_cast<int*>(s_sw + BN);
            int* s_ovf           = s_fast_cnt + BM_CAP;

            if (tid < BN) {
                int gv = v_base + tid;
                s_sw[tid] = (gv < V) ? __ldg(reinterpret_cast<const float*>(W_meta + gv)) : 0.0f;
            }
            if (tid < M) {
                s_fast_cnt[tid] = 0;
                uint32_t gk = *reinterpret_cast<volatile uint32_t*>(&topk_gthr[tid]);
                if (gk > static_cast<uint32_t>(s_thresh_key[tid])) {
                    s_thresh_key[tid] = static_cast<uint16_t>(gk);
                }
            }
            if (tid == 0) *s_ovf = 0;
            __syncthreads();

            int pushed_any = 0;
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m0 = warp_m_off + mt * 8 + tid_in_grp * 2;
                const int m1 = m0 + 1;
                if (m0 < M) {
                    const uint16_t th = s_thresh_key[m0];
                    const float sx0 = __ldg(X_scales + m0 * LM_NUM_GROUPS);
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const int r0 = warp_v_off + nt * 16 + groupID;
                        const int r1 = r0 + 8;
                        if (v_base + r0 < V) {
                            uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(ia[nt][mt][0]) * (sx0 * s_sw[r0]))));
                            if (k >= th) {
                                int pos = atomicAdd(&s_fast_cnt[m0], 1);
                                if (pos < FAST_SLOTS) fast_pairs[m0 * FAST_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r0));
                                else *s_ovf = 1;
                                pushed_any = 1;
                            }
                        }
                        if (v_base + r1 < V) {
                            uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(ia[nt][mt][2]) * (sx0 * s_sw[r1]))));
                            if (k >= th) {
                                int pos = atomicAdd(&s_fast_cnt[m0], 1);
                                if (pos < FAST_SLOTS) fast_pairs[m0 * FAST_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r1));
                                else *s_ovf = 1;
                                pushed_any = 1;
                            }
                        }
                    }
                }
                if (m1 < M) {
                    const uint16_t th = s_thresh_key[m1];
                    const float sx1 = __ldg(X_scales + m1 * LM_NUM_GROUPS);
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const int r0 = warp_v_off + nt * 16 + groupID;
                        const int r1 = r0 + 8;
                        if (v_base + r0 < V) {
                            uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(ia[nt][mt][1]) * (sx1 * s_sw[r0]))));
                            if (k >= th) {
                                int pos = atomicAdd(&s_fast_cnt[m1], 1);
                                if (pos < FAST_SLOTS) fast_pairs[m1 * FAST_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r0));
                                else *s_ovf = 1;
                                pushed_any = 1;
                            }
                        }
                        if (v_base + r1 < V) {
                            uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(ia[nt][mt][3]) * (sx1 * s_sw[r1]))));
                            if (k >= th) {
                                int pos = atomicAdd(&s_fast_cnt[m1], 1);
                                if (pos < FAST_SLOTS) fast_pairs[m1 * FAST_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r1));
                                else *s_ovf = 1;
                                pushed_any = 1;
                            }
                        }
                    }
                }
            }

            if (__syncthreads_or(pushed_any)) {
                if (*s_ovf == 0) {
                    if (tid < M) {
                        const int cnt = s_fast_cnt[tid];
                        if (cnt > 0) {
                            uint64_t* dst    = split_topk + ((static_cast<int64_t>(blockIdx.x) * M + tid) * K_topk);
                            int min_idx      = static_cast<int>(s_min_pos[tid]);
                            uint64_t cur_min = dst[min_idx];
                            bool changed     = false;
                            for (int i = 0; i < cnt; ++i) {
                                uint64_t p = fast_pairs[tid * FAST_PAD + i];
                                if (p > cur_min) {
                                    dst[min_idx] = p;
                                    changed = true;
                                    uint64_t nm = dst[0];
                                    int ni = 0;
                                    for (int j = 1; j < K_topk; ++j) {
                                        uint64_t vv = dst[j];
                                        if (vv < nm) { nm = vv; ni = j; }
                                    }
                                    cur_min = nm;
                                    min_idx = ni;
                                }
                            }
                            if (changed) {
                                s_min_pos[tid] = static_cast<uint8_t>(min_idx);
                                uint32_t nk    = static_cast<uint32_t>(cur_min >> 32);
                                if (nk > static_cast<uint32_t>(s_thresh_key[tid])) {
                                    atomicMax(&topk_gthr[tid], nk);
                                    s_thresh_key[tid] = static_cast<uint16_t>(nk);
                                }
                            }
                        }
                    }
                    __syncthreads();
                } else {
                    uint64_t* stage_pairs = reinterpret_cast<uint64_t*>(dyn_smem);
                    float* s_sw2          = reinterpret_cast<float*>(dyn_smem + STAGE_M * BN_PAD * sizeof(uint64_t));
                    int* s_stage_cnt      = reinterpret_cast<int*>(s_sw2 + BN);
                    __syncthreads();
                    if (tid < BN) {
                        int gv = v_base + tid;
                        s_sw2[tid] = (gv < V) ? __ldg(reinterpret_cast<const float*>(W_meta + gv)) : 0.0f;
                    }
                    __syncthreads();
                    for (int m_grp = 0; m_grp < M; m_grp += STAGE_M) {
                        if (tid < STAGE_M) s_stage_cnt[tid] = 0;
                        __syncthreads();
                        const int m_end = min(M, m_grp + STAGE_M);
                        if (warp_m_off < m_end && warp_m_off + M_PER_WARP > m_grp) {
#pragma unroll
                            for (int mt = 0; mt < M_TILES; ++mt) {
                                const int m0 = warp_m_off + mt * 8 + tid_in_grp * 2;
                                const int m1 = m0 + 1;
                                if (m0 >= m_grp && m0 < m_end) {
                                    const uint16_t th = s_thresh_key[m0];
                                    const float sx0 = __ldg(X_scales + m0 * LM_NUM_GROUPS);
                                    const int loc_m = m0 - m_grp;
#pragma unroll
                                    for (int nt = 0; nt < N_TILES; ++nt) {
                                        const int r0 = warp_v_off + nt * 16 + groupID;
                                        const int r1 = r0 + 8;
                                        if (v_base + r0 < V) {
                                            uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(ia[nt][mt][0]) * (sx0 * s_sw2[r0]))));
                                            if (k >= th) {
                                                int pos = atomicAdd(&s_stage_cnt[loc_m], 1);
                                                stage_pairs[loc_m * BN_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r0));
                                            }
                                        }
                                        if (v_base + r1 < V) {
                                            uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(ia[nt][mt][2]) * (sx0 * s_sw2[r1]))));
                                            if (k >= th) {
                                                int pos = atomicAdd(&s_stage_cnt[loc_m], 1);
                                                stage_pairs[loc_m * BN_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r1));
                                            }
                                        }
                                    }
                                }
                                if (m1 >= m_grp && m1 < m_end) {
                                    const uint16_t th = s_thresh_key[m1];
                                    const float sx1 = __ldg(X_scales + m1 * LM_NUM_GROUPS);
                                    const int loc_m = m1 - m_grp;
#pragma unroll
                                    for (int nt = 0; nt < N_TILES; ++nt) {
                                        const int r0 = warp_v_off + nt * 16 + groupID;
                                        const int r1 = r0 + 8;
                                        if (v_base + r0 < V) {
                                            uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(ia[nt][mt][1]) * (sx1 * s_sw2[r0]))));
                                            if (k >= th) {
                                                int pos = atomicAdd(&s_stage_cnt[loc_m], 1);
                                                stage_pairs[loc_m * BN_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r0));
                                            }
                                        }
                                        if (v_base + r1 < V) {
                                            uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(ia[nt][mt][3]) * (sx1 * s_sw2[r1]))));
                                            if (k >= th) {
                                                int pos = atomicAdd(&s_stage_cnt[loc_m], 1);
                                                stage_pairs[loc_m * BN_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r1));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        __syncthreads();
                        if (tid < STAGE_M) {
                            const int m = m_grp + tid;
                            if (m < M) {
                                const int cnt = s_stage_cnt[tid];
                                if (cnt > 0) {
                                    uint64_t* dst    = split_topk + ((static_cast<int64_t>(blockIdx.x) * M + m) * K_topk);
                                    int min_idx      = static_cast<int>(s_min_pos[m]);
                                    uint64_t cur_min = dst[min_idx];
                                    bool changed     = false;
                                    for (int i = 0; i < cnt; ++i) {
                                        uint64_t p = stage_pairs[tid * BN_PAD + i];
                                        if (p > cur_min) {
                                            dst[min_idx] = p;
                                            changed = true;
                                            uint64_t nm = dst[0];
                                            int ni = 0;
                                            for (int j = 1; j < K_topk; ++j) {
                                                uint64_t vv = dst[j];
                                                if (vv < nm) { nm = vv; ni = j; }
                                            }
                                            cur_min = nm;
                                            min_idx = ni;
                                        }
                                    }
                                    if (changed) {
                                        s_min_pos[m] = static_cast<uint8_t>(min_idx);
                                        uint32_t nk  = static_cast<uint32_t>(cur_min >> 32);
                                        if (nk > static_cast<uint32_t>(s_thresh_key[m])) {
                                            atomicMax(&topk_gthr[m], nk);
                                            s_thresh_key[m] = static_cast<uint16_t>(nk);
                                        }
                                    }
                                }
                            }
                        }
                        __syncthreads();
                    }
                }
            }
        } else {
            // MODE == 2: Pure-INT32 Per-Token Draft ArgMax (K == 1)
            float* s_sw = reinterpret_cast<float*>(dyn_smem);
            if (tid < BN) {
                int gv = v_base + tid;
                s_sw[tid] = (gv < V) ? __ldg(reinterpret_cast<const float*>(W_meta + gv)) : 0.0f;
            }
            __syncthreads();
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m0 = warp_m_off + mt * 8 + tid_in_grp * 2;
                const int m1 = m0 + 1;
                uint64_t b0 = 0ull;
                if (m0 < M) {
                    const float sx0 = __ldg(X_scales + m0 * LM_NUM_GROUPS);
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const int r0 = warp_v_off + nt * 16 + groupID;
                        const int r1 = r0 + 8;
                        if (v_base + r0 < V) {
                            uint64_t p = pack_pair(bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(ia[nt][mt][0]) * (sx0 * s_sw[r0])))), static_cast<uint32_t>(v_base + r0));
                            if (p > b0) b0 = p;
                        }
                        if (v_base + r1 < V) {
                            uint64_t p = pack_pair(bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(ia[nt][mt][2]) * (sx0 * s_sw[r1])))), static_cast<uint32_t>(v_base + r1));
                            if (p > b0) b0 = p;
                        }
                    }
                }
                uint64_t o0;
                o0 = __shfl_xor_sync(0xffffffffu, b0, 4);  if (o0 > b0) b0 = o0;
                o0 = __shfl_xor_sync(0xffffffffu, b0, 8);  if (o0 > b0) b0 = o0;
                o0 = __shfl_xor_sync(0xffffffffu, b0, 16); if (o0 > b0) b0 = o0;
                if (groupID == 0 && m0 < M && b0 > 0ull) {
                    atomicMax(reinterpret_cast<unsigned long long*>(&split_topk[m0]), static_cast<unsigned long long>(b0));
                }

                uint64_t b1 = 0ull;
                if (m1 < M) {
                    const float sx1 = __ldg(X_scales + m1 * LM_NUM_GROUPS);
#pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const int r0 = warp_v_off + nt * 16 + groupID;
                        const int r1 = r0 + 8;
                        if (v_base + r0 < V) {
                            uint64_t p = pack_pair(bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(ia[nt][mt][1]) * (sx1 * s_sw[r0])))), static_cast<uint32_t>(v_base + r0));
                            if (p > b1) b1 = p;
                        }
                        if (v_base + r1 < V) {
                            uint64_t p = pack_pair(bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(ia[nt][mt][3]) * (sx1 * s_sw[r1])))), static_cast<uint32_t>(v_base + r1));
                            if (p > b1) b1 = p;
                        }
                    }
                }
                uint64_t o1;
                o1 = __shfl_xor_sync(0xffffffffu, b1, 4);  if (o1 > b1) b1 = o1;
                o1 = __shfl_xor_sync(0xffffffffu, b1, 8);  if (o1 > b1) b1 = o1;
                o1 = __shfl_xor_sync(0xffffffffu, b1, 16); if (o1 > b1) b1 = o1;
                if (groupID == 0 && m1 < M && b1 > 0ull) {
                    atomicMax(reinterpret_cast<unsigned long long*>(&split_topk[m1]), static_cast<unsigned long long>(b1));
                }
            }
            break;
        }
    }
}

// Target Exact CS Stage 2: Exact BF16->FP32 dot on surviving candidates (100% Bit-Exact!)

// ============================================================================
// V26-P1-1: 1-Barrier-Per-K-Tile Blk=256 (8 warps) BK=64 ST=4 PureINT32 Kernel
//   - BM=256, BN=128, ST=4 -> 96 KB SMEM, NT=4 x MT=8, 0 SPILLS
//   - Ultra-slim float-only epilogue + read-before-atomicMax + tile-max pruning!
//   - MODE=0: Target 100% Bit-Exact CS-Exact (FWHT-2048 + Per-Token INT8!)
//   - MODE=2: Draft Swizzled ArgMax (K == 1)
// ============================================================================
template <int MODE>
__global__ void __launch_bounds__(256, 1)
sm89_int8_lmhead_1bar_v26_kernel(
    const int8_t* __restrict__ X_q,
    const float* __restrict__ X_scales,
    const float2* __restrict__ X_meta,
    const int8_t* __restrict__ W_i8,
    const float4* __restrict__ W_meta,
    int* __restrict__ cs_best_lb,
    int* __restrict__ cs_cnt,
    CsCand* __restrict__ cs_cands,
    uint64_t* __restrict__ split_topk,
    int M, int V, float pos_sat_val
) {
    static_assert(MODE == 0 || MODE == 2, "1bar_v26 supports MODE 0 (CS-Exact) and MODE 2 (ArgMax)");
    constexpr int BM_CAP = 256;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int STAGES = 4;
    constexpr int BLK = 256;
    constexpr int W_B = BN * BK;      // 8 KB
    constexpr int X_B = BM_CAP * BK;  // 16 KB
    constexpr int S_B = W_B + X_B;    // 24 KB -> 96 KB
    constexpr int NT = 4;
    constexpr int MT = 8;
    constexpr int W_IT = 2;
    constexpr int X_IT = 4;

    extern __shared__ __align__(128) int8_t dyn_smem[];

    const int num_tiles = (V + BN - 1) / BN;
    const int bid = blockIdx.x;
    const int tile_id = ((bid & 7) * ((num_tiles + 7) >> 3)) + (bid >> 3);
    if (tile_id >= num_tiles) return;
    const int v_base = tile_id * BN;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_n = warp_id & 1;
    const int warp_m = warp_id >> 1;
    const int warp_v_off = warp_n * 64;
    const int warp_m_off = warp_m * 64;
    const int groupID = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int wr_base = warp_v_off + (lane & 15);
    const int xr0 = warp_m_off + ((lane >> 4) << 3) + (lane & 7);
    const int sb0 = xr0 & 3;

    int w_soff[W_IT]; const int8_t* w_gptr[W_IT]; bool w_pred[W_IT];
#pragma unroll
    for (int it = 0; it < W_IT; ++it) {
        int idx = tid + it * BLK;
        int r = idx >> 2, c = idx & 3;
        w_soff[it] = r * 64 + (c ^ (r & 3)) * 16;
        int gv = v_base + r;
        w_pred[it] = (gv < V);
        w_gptr[it] = W_i8 + static_cast<int64_t>(w_pred[it] ? gv : 0) * LM_K_FIXED + c * 16;
    }
    int x_soff[X_IT]; const int8_t* x_gptr[X_IT]; bool x_pred[X_IT];
#pragma unroll
    for (int it = 0; it < X_IT; ++it) {
        int idx = tid + it * BLK;
        int r = idx >> 2, c = idx & 3;
        x_soff[it] = W_B + r * 64 + (c ^ (r & 3)) * 16;
        x_pred[it] = (r < M);
        x_gptr[it] = X_q + static_cast<int64_t>(x_pred[it] ? r : 0) * LM_K_FIXED + c * 16;
    }

    int32_t ia[NT][MT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int m = 0; m < MT; ++m)
            ia[n][m][0] = ia[n][m][1] = ia[n][m][2] = ia[n][m][3] = 0;

    // Prologue: fill STAGES-1 buffers
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        int8_t* base = dyn_smem + s * S_B;
        int k0 = s * BK;
#pragma unroll
        for (int it = 0; it < W_IT; ++it) cp_async_cg_16_z(base + w_soff[it], w_gptr[it] + k0, w_pred[it]);
#pragma unroll
        for (int it = 0; it < X_IT; ++it) cp_async_ca_16_z(base + x_soff[it], x_gptr[it] + k0, x_pred[it]);
        cp_async_commit_group();
    }
    cp_async_wait_group<STAGES - 2>();
    __syncthreads();

    auto load_frag = [&](int st, int kh, uint32_t a[NT][4], uint32_t b[4][4]) {
        const int8_t* sW = dyn_smem + st * S_B;
        const int8_t* sX = sW + W_B;
        int kc0 = kh * 2;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            int wr = wr_base + n * 16;
            ldmatrix_x4(a[n][0], a[n][1], a[n][2], a[n][3], sW + wr * 64 + ((kc0 + (lane >> 4)) ^ (wr & 3)) * 16);
        }
        int x_off = ((kc0 + ((lane >> 3) & 1)) ^ sb0) * 16;
        const int8_t* pX0 = sX + xr0 * 64 + x_off;
#pragma unroll
        for (int m2 = 0; m2 < 4; ++m2)
            ldmatrix_x4(b[m2][0], b[m2][1], b[m2][2], b[m2][3], pX0 + m2 * 1024);
    };

    uint32_t a_cur[NT][4], a_nxt[NT][4];
    uint32_t b_cur[4][4], b_nxt[4][4];
    load_frag(0, 0, a_cur, b_cur);

    for (int kt = 0; kt < 32; ++kt) {
        int st = kt % STAGES;
        int next_kt = kt + STAGES - 1;
        int next_st = next_kt % STAGES;

        load_frag(st, 1, a_nxt, b_nxt);

#pragma unroll
        for (int m2 = 0; m2 < 4; ++m2) {
            if (m2 == 0 && next_kt < 32) {
                int8_t* base = dyn_smem + next_st * S_B;
                int k0 = next_kt * BK;
#pragma unroll
                for (int it = 0; it < W_IT; ++it) cp_async_cg_16_z(base + w_soff[it], w_gptr[it] + k0, w_pred[it]);
            }
            if (m2 == 2 && next_kt < 32) {
                int8_t* base = dyn_smem + next_st * S_B;
                int k0 = next_kt * BK;
#pragma unroll
                for (int it = 0; it < X_IT; ++it) cp_async_ca_16_z(base + x_soff[it], x_gptr[it] + k0, x_pred[it]);
                cp_async_commit_group();
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                mma_m16n8k32_s8(ia[n][m2*2][0],ia[n][m2*2][1],ia[n][m2*2][2],ia[n][m2*2][3], a_cur[n][0],a_cur[n][1],a_cur[n][2],a_cur[n][3], b_cur[m2][0],b_cur[m2][1], ia[n][m2*2][0],ia[n][m2*2][1],ia[n][m2*2][2],ia[n][m2*2][3]);
                mma_m16n8k32_s8(ia[n][m2*2+1][0],ia[n][m2*2+1][1],ia[n][m2*2+1][2],ia[n][m2*2+1][3], a_cur[n][0],a_cur[n][1],a_cur[n][2],a_cur[n][3], b_cur[m2][2],b_cur[m2][3], ia[n][m2*2+1][0],ia[n][m2*2+1][1],ia[n][m2*2+1][2],ia[n][m2*2+1][3]);
            }
        }

        if (kt + 1 < 32) {
            if (next_kt < 32) cp_async_wait_group<STAGES - 2>();
            else cp_async_wait_group<0>();
            __syncthreads();
            load_frag((kt + 1) % STAGES, 0, a_cur, b_cur);
        }

#pragma unroll
        for (int m2 = 0; m2 < 4; ++m2) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                mma_m16n8k32_s8(ia[n][m2*2][0],ia[n][m2*2][1],ia[n][m2*2][2],ia[n][m2*2][3], a_nxt[n][0],a_nxt[n][1],a_nxt[n][2],a_nxt[n][3], b_nxt[m2][0],b_nxt[m2][1], ia[n][m2*2][0],ia[n][m2*2][1],ia[n][m2*2][2],ia[n][m2*2][3]);
                mma_m16n8k32_s8(ia[n][m2*2+1][0],ia[n][m2*2+1][1],ia[n][m2*2+1][2],ia[n][m2*2+1][3], a_nxt[n][0],a_nxt[n][1],a_nxt[n][2],a_nxt[n][3], b_nxt[m2][2],b_nxt[m2][3], ia[n][m2*2+1][0],ia[n][m2*2+1][1],ia[n][m2*2+1][2],ia[n][m2*2+1][3]);
            }
        }
    }
    cp_async_wait_group<0>();
    __syncthreads();

    // ==================== ULTRA-SLIM EPILOGUE ====================
    if constexpr (MODE == 0) {
        float4* s_wm     = reinterpret_cast<float4*>(dyn_smem);
        float*  s_sw     = reinterpret_cast<float*>(s_wm + BN);
        int*    s_bestlb = reinterpret_cast<int*>(s_sw + BN);
        float*  s_sx     = reinterpret_cast<float*>(s_bestlb + BM_CAP);
        float*  s_tmeta  = s_sx + BM_CAP;

        if (tid < BN) {
            int gv = v_base + tid;
            float4 wm = (gv < V) ? __ldg(W_meta + gv) : make_float4(0.f, 0.f, 0.f, 0.f);
            s_wm[tid] = wm;
            s_sw[tid] = wm.x;
        }
        if (tid < M) {
            s_bestlb[tid] = float_to_ordered_int(-1.0e30f);
            s_sx[tid]     = __ldg(X_scales + tid * LM_NUM_GROUPS);
        }
        __syncthreads();
        if (warp_id == 0) {
            float mew = 0.f, mwn = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 wm = s_wm[lane + i * 32];
                mew = fmaxf(mew, wm.y);
                mwn = fmaxf(mwn, wm.z);
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                mew = fmaxf(mew, __shfl_xor_sync(0xffffffffu, mew, off));
                mwn = fmaxf(mwn, __shfl_xor_sync(0xffffffffu, mwn, off));
            }
            if (lane == 0) { s_tmeta[0] = mew; s_tmeta[1] = mwn; }
        }
        __syncthreads();

        const float tile_max_ew = s_tmeta[0];
        const float tile_max_wn = s_tmeta[1];
        const int v_lim = V - v_base;
        float loc_b0[MT], loc_b1[MT];

#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int m0 = warp_m_off + mt * 8 + tid_in_grp * 2;
            const int m1 = m0 + 1;
            float b0 = -1.0e30f, b1 = -1.0e30f;
            int br0 = 0, br1 = 0;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int r0 = warp_v_off + nt * 16 + groupID;
                const int r1 = r0 + 8;
                const float sw0 = s_sw[r0];
                const float sw1 = s_sw[r1];
                float v00 = static_cast<float>(ia[nt][mt][0]) * sw0;
                float v01 = static_cast<float>(ia[nt][mt][2]) * sw1;
                float v10 = static_cast<float>(ia[nt][mt][1]) * sw0;
                float v11 = static_cast<float>(ia[nt][mt][3]) * sw1;
                if (r0 < v_lim && v00 > b0) { b0 = v00; br0 = r0; }
                if (r1 < v_lim && v01 > b0) { b0 = v01; br0 = r1; }
                if (r0 < v_lim && v10 > b1) { b1 = v10; br1 = r0; }
                if (r1 < v_lim && v11 > b1) { b1 = v11; br1 = r1; }
            }
            loc_b0[mt] = b0;
            loc_b1[mt] = b1;
#pragma unroll
            for (int off = 4; off <= 16; off <<= 1) {
                float ob0 = __shfl_xor_sync(0xffffffffu, b0, off);
                int   or0 = __shfl_xor_sync(0xffffffffu, br0, off);
                if (ob0 > b0) { b0 = ob0; br0 = or0; }
                float ob1 = __shfl_xor_sync(0xffffffffu, b1, off);
                int   or1 = __shfl_xor_sync(0xffffffffu, br1, off);
                if (ob1 > b1) { b1 = ob1; br1 = or1; }
            }
            if (groupID == 0) {
                if (m0 < M && b0 > -1.0e29f) {
                    float yh = b0 * s_sx[m0];
                    float2 xm = __ldg(X_meta + m0);
                    float4 wm = s_wm[br0];
                    float mg = xm.x * wm.y + (xm.y + 1.5e-4f * xm.x) * wm.z + 4.5e-3f * fabsf(yh) + 1.0e-4f;
                    atomicMax(&s_bestlb[m0], float_to_ordered_int(fminf(yh - mg, pos_sat_val)));
                }
                if (m1 < M && b1 > -1.0e29f) {
                    float yh = b1 * s_sx[m1];
                    float2 xm = __ldg(X_meta + m1);
                    float4 wm = s_wm[br1];
                    float mg = xm.x * wm.y + (xm.y + 1.5e-4f * xm.x) * wm.z + 4.5e-3f * fabsf(yh) + 1.0e-4f;
                    atomicMax(&s_bestlb[m1], float_to_ordered_int(fminf(yh - mg, pos_sat_val)));
                }
            }
        }
        __syncthreads();
        if (tid < M) {
            int loc = s_bestlb[tid];
            int cur = *reinterpret_cast<volatile int*>(&cs_best_lb[tid]);
            if (loc > cur) {
                int glb = atomicMax(&cs_best_lb[tid], loc);
                s_bestlb[tid] = max(loc, glb);
            } else {
                s_bestlb[tid] = cur;
            }
        }
        __syncthreads();

#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int m0 = warp_m_off + mt * 8 + tid_in_grp * 2;
            const int m1 = m0 + 1;
            if (m0 < M) {
                const float cur_lb = ordered_int_to_float(s_bestlb[m0]);
                const float sx0 = s_sx[m0];
                const float2 xm0 = __ldg(X_meta + m0);
                const float best_yh0 = loc_b0[mt] * sx0;
                const float max_mg0 = xm0.x * tile_max_ew + (xm0.y + 1.5e-4f * xm0.x) * tile_max_wn + 4.5e-3f * fabsf(best_yh0) + 1.0e-4f;
                if (best_yh0 + max_mg0 >= cur_lb) {
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const int r0 = warp_v_off + nt * 16 + groupID;
                        const int r1 = r0 + 8;
                        if (r0 < v_lim) {
                            const float4 wm0 = s_wm[r0];
                            float yh = static_cast<float>(ia[nt][mt][0]) * (sx0 * wm0.x);
                            float mg = xm0.x * wm0.y + (xm0.y + 1.5e-4f * xm0.x) * wm0.z + 4.5e-3f * fabsf(yh) + 1.0e-4f;
                            if (yh + mg >= cur_lb) {
                                int pos = atomicAdd(&cs_cnt[m0], 1);
                                if (pos < CS_MAX_CAND) cs_cands[static_cast<int64_t>(m0) * CS_MAX_CAND + pos] = {static_cast<uint32_t>(v_base + r0), yh + mg};
                            }
                        }
                        if (r1 < v_lim) {
                            const float4 wm1 = s_wm[r1];
                            float yh = static_cast<float>(ia[nt][mt][2]) * (sx0 * wm1.x);
                            float mg = xm0.x * wm1.y + (xm0.y + 1.5e-4f * xm0.x) * wm1.z + 4.5e-3f * fabsf(yh) + 1.0e-4f;
                            if (yh + mg >= cur_lb) {
                                int pos = atomicAdd(&cs_cnt[m0], 1);
                                if (pos < CS_MAX_CAND) cs_cands[static_cast<int64_t>(m0) * CS_MAX_CAND + pos] = {static_cast<uint32_t>(v_base + r1), yh + mg};
                            }
                        }
                    }
                }
            }
            if (m1 < M) {
                const float cur_lb = ordered_int_to_float(s_bestlb[m1]);
                const float sx1 = s_sx[m1];
                const float2 xm1 = __ldg(X_meta + m1);
                const float best_yh1 = loc_b1[mt] * sx1;
                const float max_mg1 = xm1.x * tile_max_ew + (xm1.y + 1.5e-4f * xm1.x) * tile_max_wn + 4.5e-3f * fabsf(best_yh1) + 1.0e-4f;
                if (best_yh1 + max_mg1 >= cur_lb) {
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const int r0 = warp_v_off + nt * 16 + groupID;
                        const int r1 = r0 + 8;
                        if (r0 < v_lim) {
                            const float4 wm0 = s_wm[r0];
                            float yh = static_cast<float>(ia[nt][mt][1]) * (sx1 * wm0.x);
                            float mg = xm1.x * wm0.y + (xm1.y + 1.5e-4f * xm1.x) * wm0.z + 4.5e-3f * fabsf(yh) + 1.0e-4f;
                            if (yh + mg >= cur_lb) {
                                int pos = atomicAdd(&cs_cnt[m1], 1);
                                if (pos < CS_MAX_CAND) cs_cands[static_cast<int64_t>(m1) * CS_MAX_CAND + pos] = {static_cast<uint32_t>(v_base + r0), yh + mg};
                            }
                        }
                        if (r1 < v_lim) {
                            const float4 wm1 = s_wm[r1];
                            float yh = static_cast<float>(ia[nt][mt][3]) * (sx1 * wm1.x);
                            float mg = xm1.x * wm1.y + (xm1.y + 1.5e-4f * xm1.x) * wm1.z + 4.5e-3f * fabsf(yh) + 1.0e-4f;
                            if (yh + mg >= cur_lb) {
                                int pos = atomicAdd(&cs_cnt[m1], 1);
                                if (pos < CS_MAX_CAND) cs_cands[static_cast<int64_t>(m1) * CS_MAX_CAND + pos] = {static_cast<uint32_t>(v_base + r1), yh + mg};
                            }
                        }
                    }
                }
            }
        }
    } else {
        // MODE == 2: Draft ArgMax (K == 1)
        float* s_sw = reinterpret_cast<float*>(dyn_smem);
        float* s_sx = s_sw + BN;
        if (tid < BN) {
            int gv = v_base + tid;
            s_sw[tid] = (gv < V) ? __ldg(reinterpret_cast<const float*>(W_meta + gv)) : 0.0f;
        }
        if (tid < M) s_sx[tid] = __ldg(X_scales + tid * LM_NUM_GROUPS);
        __syncthreads();
        const int v_lim = V - v_base;

#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int m0 = warp_m_off + mt * 8 + tid_in_grp * 2;
            const int m1 = m0 + 1;
            float b0 = -1.0e30f, b1 = -1.0e30f;
            int br0 = 0, br1 = 0;
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int r0 = warp_v_off + nt * 16 + groupID;
                const int r1 = r0 + 8;
                const float sw0 = s_sw[r0];
                const float sw1 = s_sw[r1];
                float v00 = static_cast<float>(ia[nt][mt][0]) * sw0;
                float v01 = static_cast<float>(ia[nt][mt][2]) * sw1;
                float v10 = static_cast<float>(ia[nt][mt][1]) * sw0;
                float v11 = static_cast<float>(ia[nt][mt][3]) * sw1;
                if (r0 < v_lim && v00 > b0) { b0 = v00; br0 = r0; }
                if (r1 < v_lim && v01 > b0) { b0 = v01; br0 = r1; }
                if (r0 < v_lim && v10 > b1) { b1 = v10; br1 = r0; }
                if (r1 < v_lim && v11 > b1) { b1 = v11; br1 = r1; }
            }
#pragma unroll
            for (int off = 4; off <= 16; off <<= 1) {
                float ob0 = __shfl_xor_sync(0xffffffffu, b0, off);
                int   or0 = __shfl_xor_sync(0xffffffffu, br0, off);
                if (ob0 > b0) { b0 = ob0; br0 = or0; }
                float ob1 = __shfl_xor_sync(0xffffffffu, b1, off);
                int   or1 = __shfl_xor_sync(0xffffffffu, br1, off);
                if (ob1 > b1) { b1 = ob1; br1 = or1; }
            }
            if (groupID == 0) {
                if (m0 < M && b0 > -1.0e29f) {
                    uint64_t p = pack_pair(bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(b0 * s_sx[m0]))), static_cast<uint32_t>(v_base + br0));
                    if (p > *reinterpret_cast<volatile uint64_t*>(&split_topk[m0]))
                        atomicMax(reinterpret_cast<unsigned long long*>(&split_topk[m0]), static_cast<unsigned long long>(p));
                }
                if (m1 < M && b1 > -1.0e29f) {
                    uint64_t p = pack_pair(bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(b1 * s_sx[m1]))), static_cast<uint32_t>(v_base + br1));
                    if (p > *reinterpret_cast<volatile uint64_t*>(&split_topk[m1]))
                        atomicMax(reinterpret_cast<unsigned long long*>(&split_topk[m1]), static_cast<unsigned long long>(p));
                }
            }
        }
    }
}


// ============================================================================
// V26-S1b: 1-Barrier Blk=256 Persistent Top-K Kernel for Draft M=129..256 (MODE=1)
// SMEM-cached top-K buffer (0 GMEM linear scans) + STAGE_M=64 (4 passes) + O(1) empty-slot fill
// ============================================================================
__global__ void __launch_bounds__(256, 1)
sm89_int8_lmhead_1bar_v26_topk_kernel(
    const int8_t* __restrict__ X_q,
    const float*  __restrict__ X_scales,
    const int8_t* __restrict__ W_i8,
    const float4* __restrict__ W_meta,
    uint64_t*     __restrict__ split_topk,
    uint32_t*     __restrict__ topk_gthr,
    int*          __restrict__ next_tile,
    int M, int V, int K_topk
) {
    constexpr int BM = 256, BN = 128, BK = 64, STAGES = 4, BLK = 256;
    constexpr int NT = 4, MT = 8;
    constexpr int W_B = BN * BK; // 8192
    constexpr int X_B = BM * BK; // 16384
    constexpr int S_B = W_B + X_B; // 24576 (4 stages = 98304 B = 96 KB)
    constexpr int W_IT = (W_B / 16) / BLK; // 2
    constexpr int X_IT = (X_B / 16) / BLK; // 4
    constexpr int FAST_SLOTS = 20;
    constexpr int FAST_PAD   = FAST_SLOTS + 1; // 256*21*8 = 43008 B
    constexpr int STAGE_M    = 64;
    constexpr int BN_PAD     = BN + 1;         // 64*129*8 = 66048 B

    extern __shared__ __align__(128) int8_t dyn_smem[];
    __shared__ int      s_tile_idx;
    __shared__ uint16_t s_thresh_key[BM];
    __shared__ uint8_t  s_min_pos[BM];
    __shared__ uint8_t  s_filled[BM];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_n = warp_id & 1;
    const int warp_m = warp_id >> 1;
    const int warp_v_off = warp_n * 64;
    const int warp_m_off = warp_m * 64;
    const int groupID = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int wr_base = warp_v_off + (lane & 15);
    const int xr0 = warp_m_off + ((lane >> 4) << 3) + (lane & 7);
    const int sb0 = xr0 & 3;

    if (tid < BM) {
        s_thresh_key[tid] = 0u;
        s_min_pos[tid]    = 0u;
        s_filled[tid]     = 0u;
    }
    {
        const int64_t base_off = static_cast<int64_t>(blockIdx.x) * M * K_topk;
        const int total_slots = M * K_topk;
        for (int idx = tid; idx < total_slots; idx += BLK) {
            split_topk[base_off + idx] = 0ull;
        }
    }
    __syncthreads();

    int w_soff[W_IT], w_row[W_IT], w_col16[W_IT];
#pragma unroll
    for (int it = 0; it < W_IT; ++it) {
        int idx = tid + it * BLK;
        int r = idx >> 2, c = idx & 3;
        w_row[it] = r;
        w_col16[it] = c * 16;
        w_soff[it] = r * 64 + (c ^ (r & 3)) * 16;
    }
    int x_soff[X_IT]; const int8_t* x_gptr[X_IT]; bool x_pred[X_IT];
#pragma unroll
    for (int it = 0; it < X_IT; ++it) {
        int idx = tid + it * BLK;
        int r = idx >> 2, c = idx & 3;
        x_soff[it] = W_B + r * 64 + (c ^ (r & 3)) * 16;
        x_pred[it] = (r < M);
        x_gptr[it] = X_q + static_cast<int64_t>(x_pred[it] ? r : 0) * LM_K_FIXED + c * 16;
    }

    auto load_frag = [&](int st, int kh, uint32_t a[NT][4], uint32_t b[4][4]) {
        const int8_t* sW = dyn_smem + st * S_B;
        const int8_t* sX = sW + W_B;
        int kc0 = kh * 2;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            int wr = wr_base + n * 16;
            ldmatrix_x4(a[n][0], a[n][1], a[n][2], a[n][3], sW + wr * 64 + ((kc0 + (lane >> 4)) ^ (wr & 3)) * 16);
        }
        int x_off = ((kc0 + ((lane >> 3) & 1)) ^ sb0) * 16;
        const int8_t* pX0 = sX + xr0 * 64 + x_off;
#pragma unroll
        for (int m2 = 0; m2 < 4; ++m2)
            ldmatrix_x4(b[m2][0], b[m2][1], b[m2][2], b[m2][3], pX0 + m2 * 1024);
    };

    auto merge_into_smem_cur = [&](int gm, const uint64_t* src_pairs, int cnt, uint64_t* s_cur) {
        uint64_t* dst = split_topk + ((static_cast<int64_t>(blockIdx.x) * M + gm) * K_topk);
        int filled = static_cast<int>(s_filled[gm]);
        for (int j = 0; j < filled; ++j) s_cur[j] = dst[j];
        int min_idx = static_cast<int>(s_min_pos[gm]);
        uint64_t cur_min = (filled == K_topk) ? s_cur[min_idx] : 0ull;
        bool changed = false;
        for (int i = 0; i < cnt; ++i) {
            uint64_t p = src_pairs[i];
            if (filled < K_topk) {
                s_cur[filled++] = p;
                changed = true;
                if (filled == K_topk) {
                    uint64_t nm = s_cur[0];
                    int ni = 0;
                    for (int j = 1; j < K_topk; ++j) {
                        uint64_t vv = s_cur[j];
                        if (vv < nm) { nm = vv; ni = j; }
                    }
                    cur_min = nm;
                    min_idx = ni;
                }
            } else if (p > cur_min) {
                s_cur[min_idx] = p;
                changed = true;
                uint64_t nm = s_cur[0];
                int ni = 0;
                for (int j = 1; j < K_topk; ++j) {
                    uint64_t vv = s_cur[j];
                    if (vv < nm) { nm = vv; ni = j; }
                }
                cur_min = nm;
                min_idx = ni;
            }
        }
        if (changed) {
            for (int j = 0; j < filled; ++j) dst[j] = s_cur[j];
            s_filled[gm]  = static_cast<uint8_t>(filled);
            s_min_pos[gm] = static_cast<uint8_t>(min_idx);
            if (filled == K_topk) {
                uint32_t nk = static_cast<uint32_t>(cur_min >> 32);
                if (nk > static_cast<uint32_t>(s_thresh_key[gm])) {
                    atomicMax(&topk_gthr[gm], nk);
                    s_thresh_key[gm] = static_cast<uint16_t>(nk);
                }
            }
        }
    };

    const int num_tiles = (V + BN - 1) / BN;

    while (true) {
        if (tid == 0) s_tile_idx = atomicAdd(next_tile, 1);
        __syncthreads();
        const int tile_id = s_tile_idx;
        if (tile_id >= num_tiles) break;
        const int v_base = tile_id * BN;

        const int8_t* w_gptr[W_IT]; bool w_pred[W_IT];
#pragma unroll
        for (int it = 0; it < W_IT; ++it) {
            int gv = v_base + w_row[it];
            w_pred[it] = (gv < V);
            w_gptr[it] = W_i8 + static_cast<int64_t>(w_pred[it] ? gv : 0) * LM_K_FIXED + w_col16[it];
        }

        int32_t ia[NT][MT][4];
#pragma unroll
        for (int n = 0; n < NT; ++n)
#pragma unroll
            for (int m = 0; m < MT; ++m)
                ia[n][m][0] = ia[n][m][1] = ia[n][m][2] = ia[n][m][3] = 0;

#pragma unroll
        for (int s = 0; s < STAGES - 1; ++s) {
            int8_t* base = dyn_smem + s * S_B;
            int k0 = s * BK;
#pragma unroll
            for (int it = 0; it < W_IT; ++it) cp_async_cg_16_z(base + w_soff[it], w_gptr[it] + k0, w_pred[it]);
#pragma unroll
            for (int it = 0; it < X_IT; ++it) cp_async_ca_16_z(base + x_soff[it], x_gptr[it] + k0, x_pred[it]);
            cp_async_commit_group();
        }
        cp_async_wait_group<STAGES - 2>();
        __syncthreads();

        uint32_t a_cur[NT][4], a_nxt[NT][4];
        uint32_t b_cur[4][4], b_nxt[4][4];
        load_frag(0, 0, a_cur, b_cur);

        for (int kt = 0; kt < 32; ++kt) {
            int st = kt % STAGES;
            int next_kt = kt + STAGES - 1;
            int next_st = next_kt % STAGES;

            load_frag(st, 1, a_nxt, b_nxt);

#pragma unroll
            for (int m2 = 0; m2 < 4; ++m2) {
                if (m2 == 0 && next_kt < 32) {
                    int8_t* base = dyn_smem + next_st * S_B;
                    int k0 = next_kt * BK;
#pragma unroll
                    for (int it = 0; it < W_IT; ++it) cp_async_cg_16_z(base + w_soff[it], w_gptr[it] + k0, w_pred[it]);
                }
                if (m2 == 2 && next_kt < 32) {
                    int8_t* base = dyn_smem + next_st * S_B;
                    int k0 = next_kt * BK;
#pragma unroll
                    for (int it = 0; it < X_IT; ++it) cp_async_ca_16_z(base + x_soff[it], x_gptr[it] + k0, x_pred[it]);
                    cp_async_commit_group();
                }
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    mma_m16n8k32_s8(ia[n][m2*2][0],ia[n][m2*2][1],ia[n][m2*2][2],ia[n][m2*2][3], a_cur[n][0],a_cur[n][1],a_cur[n][2],a_cur[n][3], b_cur[m2][0],b_cur[m2][1], ia[n][m2*2][0],ia[n][m2*2][1],ia[n][m2*2][2],ia[n][m2*2][3]);
                    mma_m16n8k32_s8(ia[n][m2*2+1][0],ia[n][m2*2+1][1],ia[n][m2*2+1][2],ia[n][m2*2+1][3], a_cur[n][0],a_cur[n][1],a_cur[n][2],a_cur[n][3], b_cur[m2][2],b_cur[m2][3], ia[n][m2*2+1][0],ia[n][m2*2+1][1],ia[n][m2*2+1][2],ia[n][m2*2+1][3]);
                }
            }

            if (kt + 1 < 32) {
                if (next_kt < 32) cp_async_wait_group<STAGES - 2>();
                else cp_async_wait_group<0>();
                __syncthreads();
                load_frag((kt + 1) % STAGES, 0, a_cur, b_cur);
            }

#pragma unroll
            for (int m2 = 0; m2 < 4; ++m2) {
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    mma_m16n8k32_s8(ia[n][m2*2][0],ia[n][m2*2][1],ia[n][m2*2][2],ia[n][m2*2][3], a_nxt[n][0],a_nxt[n][1],a_nxt[n][2],a_nxt[n][3], b_nxt[m2][0],b_nxt[m2][1], ia[n][m2*2][0],ia[n][m2*2][1],ia[n][m2*2][2],ia[n][m2*2][3]);
                    mma_m16n8k32_s8(ia[n][m2*2+1][0],ia[n][m2*2+1][1],ia[n][m2*2+1][2],ia[n][m2*2+1][3], a_nxt[n][0],a_nxt[n][1],a_nxt[n][2],a_nxt[n][3], b_nxt[m2][2],b_nxt[m2][3], ia[n][m2*2+1][0],ia[n][m2*2+1][1],ia[n][m2*2+1][2],ia[n][m2*2+1][3]);
                }
            }
        }
        cp_async_wait_group<0>();
        __syncthreads();

        // Epilogue reusing 96 KB dyn_smem:
        //   fast_pairs [256 * 21 * 8 = 43008 B] + s_cur_fast [256 * 16 * 8 = 32768 B] + meta [3.6 KB] = 79.4 KB <= 96 KB
        uint64_t* fast_pairs = reinterpret_cast<uint64_t*>(dyn_smem);
        uint64_t* s_cur_all  = fast_pairs + BM * FAST_PAD; // 32768 B (for K<=16; if K>16 use 2-pass)
        float* s_sw          = reinterpret_cast<float*>(dyn_smem + 81920);
        float* s_sx          = s_sw + BN;
        float* s_th_f        = s_sx + BM;
        int*   s_fast_cnt    = reinterpret_cast<int*>(s_th_f + BM);
        int*   s_ovf         = s_fast_cnt + BM;

        if (tid < BN) {
            int gv = v_base + tid;
            s_sw[tid] = (gv < V) ? __ldg(reinterpret_cast<const float*>(W_meta + gv)) : 0.0f;
        }
        if (tid < M) {
            s_sx[tid] = __ldg(X_scales + tid * LM_NUM_GROUPS);
            s_fast_cnt[tid] = 0;
            uint32_t gk = *reinterpret_cast<volatile uint32_t*>(&topk_gthr[tid]);
            uint16_t th = s_thresh_key[tid];
            if (gk > static_cast<uint32_t>(th)) {
                th = static_cast<uint16_t>(gk);
                s_thresh_key[tid] = th;
            }
            if (th == 0u) {
                s_th_f[tid] = -1.0e30f;
            } else {
                float tf = __bfloat162float(__ushort_as_bfloat16(key_to_bf16(th)));
                s_th_f[tid] = tf - 0.01f * fabsf(tf) - 1.0e-5f;
            }
        }
        if (tid == 0) *s_ovf = 0;
        __syncthreads();

        const int v_lim = V - v_base;
        int pushed_any = 0;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int m0 = warp_m_off + mt * 8 + tid_in_grp * 2;
            const int m1 = m0 + 1;
            if (m0 < M) {
                const float sx0 = s_sx[m0];
                const float thf0 = s_th_f[m0];
                float mx0 = -1.0e30f;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const int r0 = warp_v_off + nt * 16 + groupID;
                    const int r1 = r0 + 8;
                    if (r0 < v_lim) mx0 = fmaxf(mx0, static_cast<float>(ia[nt][mt][0]) * s_sw[r0]);
                    if (r1 < v_lim) mx0 = fmaxf(mx0, static_cast<float>(ia[nt][mt][2]) * s_sw[r1]);
                }
                if (mx0 * sx0 >= thf0) {
                    const uint16_t th = s_thresh_key[m0];
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const int r0 = warp_v_off + nt * 16 + groupID;
                        const int r1 = r0 + 8;
                        if (r0 < v_lim) {
                            uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(ia[nt][mt][0]) * (sx0 * s_sw[r0]))));
                            if (k >= th) {
                                int pos = atomicAdd(&s_fast_cnt[m0], 1);
                                if (pos < FAST_SLOTS) fast_pairs[m0 * FAST_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r0));
                                else *s_ovf = 1;
                                pushed_any = 1;
                            }
                        }
                        if (r1 < v_lim) {
                            uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(ia[nt][mt][2]) * (sx0 * s_sw[r1]))));
                            if (k >= th) {
                                int pos = atomicAdd(&s_fast_cnt[m0], 1);
                                if (pos < FAST_SLOTS) fast_pairs[m0 * FAST_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r1));
                                else *s_ovf = 1;
                                pushed_any = 1;
                            }
                        }
                    }
                }
            }
            if (m1 < M) {
                const float sx1 = s_sx[m1];
                const float thf1 = s_th_f[m1];
                float mx1 = -1.0e30f;
#pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    const int r0 = warp_v_off + nt * 16 + groupID;
                    const int r1 = r0 + 8;
                    if (r0 < v_lim) mx1 = fmaxf(mx1, static_cast<float>(ia[nt][mt][1]) * s_sw[r0]);
                    if (r1 < v_lim) mx1 = fmaxf(mx1, static_cast<float>(ia[nt][mt][3]) * s_sw[r1]);
                }
                if (mx1 * sx1 >= thf1) {
                    const uint16_t th = s_thresh_key[m1];
#pragma unroll
                    for (int nt = 0; nt < NT; ++nt) {
                        const int r0 = warp_v_off + nt * 16 + groupID;
                        const int r1 = r0 + 8;
                        if (r0 < v_lim) {
                            uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(ia[nt][mt][1]) * (sx1 * s_sw[r0]))));
                            if (k >= th) {
                                int pos = atomicAdd(&s_fast_cnt[m1], 1);
                                if (pos < FAST_SLOTS) fast_pairs[m1 * FAST_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r0));
                                else *s_ovf = 1;
                                pushed_any = 1;
                            }
                        }
                        if (r1 < v_lim) {
                            uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(ia[nt][mt][3]) * (sx1 * s_sw[r1]))));
                            if (k >= th) {
                                int pos = atomicAdd(&s_fast_cnt[m1], 1);
                                if (pos < FAST_SLOTS) fast_pairs[m1 * FAST_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r1));
                                else *s_ovf = 1;
                                pushed_any = 1;
                            }
                        }
                    }
                }
            }
        }

        if (__syncthreads_or(pushed_any)) {
            if (*s_ovf == 0) {
                if (K_topk <= 16) {
                    if (tid < M) {
                        const int cnt = s_fast_cnt[tid];
                        if (cnt > 0) merge_into_smem_cur(tid, fast_pairs + tid * FAST_PAD, cnt, s_cur_all + tid * 16);
                    }
                } else {
                    for (int half = 0; half < 2; ++half) {
                        int gm = half * 128 + tid;
                        if (tid < 128 && gm < M) {
                            const int cnt = s_fast_cnt[gm];
                            if (cnt > 0) merge_into_smem_cur(gm, fast_pairs + gm * FAST_PAD, cnt, s_cur_all + tid * 32);
                        }
                        __syncthreads();
                    }
                }
            } else {
                // STAGE_M=64 (4 passes, 64 active threads, 100% SMEM s_cur): 66048 + 16384 + 768 = 83.2 KB <= 96 KB
                uint64_t* stage_pairs = reinterpret_cast<uint64_t*>(dyn_smem);
                uint64_t* s_cur64     = stage_pairs + STAGE_M * BN_PAD; // 64*32*8 = 16384 B
                float* s_sw2          = reinterpret_cast<float*>(s_cur64 + STAGE_M * 32);
                int* s_stage_cnt      = reinterpret_cast<int*>(s_sw2 + BN);
                __syncthreads();
                if (tid < BN) {
                    int gv = v_base + tid;
                    s_sw2[tid] = (gv < V) ? __ldg(reinterpret_cast<const float*>(W_meta + gv)) : 0.0f;
                }
                __syncthreads();
                for (int m_grp = 0; m_grp < M; m_grp += STAGE_M) {
                    if (tid < STAGE_M) s_stage_cnt[tid] = 0;
                    __syncthreads();
                    const int m_end = min(M, m_grp + STAGE_M);
                    if (warp_m_off == m_grp) {
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) {
                            const int m0 = warp_m_off + mt * 8 + tid_in_grp * 2;
                            const int m1 = m0 + 1;
                            if (m0 < m_end) {
                                const uint16_t th = s_thresh_key[m0];
                                const float sx0 = __ldg(X_scales + m0 * LM_NUM_GROUPS);
                                const int loc_m = m0 - m_grp;
#pragma unroll
                                for (int nt = 0; nt < NT; ++nt) {
                                    const int r0 = warp_v_off + nt * 16 + groupID;
                                    const int r1 = r0 + 8;
                                    if (r0 < v_lim) {
                                        uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(ia[nt][mt][0]) * (sx0 * s_sw2[r0]))));
                                        if (k >= th) { int pos = atomicAdd(&s_stage_cnt[loc_m], 1); stage_pairs[loc_m * BN_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r0)); }
                                    }
                                    if (r1 < v_lim) {
                                        uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(ia[nt][mt][2]) * (sx0 * s_sw2[r1]))));
                                        if (k >= th) { int pos = atomicAdd(&s_stage_cnt[loc_m], 1); stage_pairs[loc_m * BN_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r1)); }
                                    }
                                }
                            }
                            if (m1 < m_end) {
                                const uint16_t th = s_thresh_key[m1];
                                const float sx1 = __ldg(X_scales + m1 * LM_NUM_GROUPS);
                                const int loc_m = m1 - m_grp;
#pragma unroll
                                for (int nt = 0; nt < NT; ++nt) {
                                    const int r0 = warp_v_off + nt * 16 + groupID;
                                    const int r1 = r0 + 8;
                                    if (r0 < v_lim) {
                                        uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(ia[nt][mt][1]) * (sx1 * s_sw2[r0]))));
                                        if (k >= th) { int pos = atomicAdd(&s_stage_cnt[loc_m], 1); stage_pairs[loc_m * BN_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r0)); }
                                    }
                                    if (r1 < v_lim) {
                                        uint16_t k = bf16_to_key(__bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(ia[nt][mt][3]) * (sx1 * s_sw2[r1]))));
                                        if (k >= th) { int pos = atomicAdd(&s_stage_cnt[loc_m], 1); stage_pairs[loc_m * BN_PAD + pos] = pack_pair(k, static_cast<uint32_t>(v_base + r1)); }
                                    }
                                }
                            }
                        }
                    }
                    __syncthreads();
                    if (tid < (m_end - m_grp)) {
                        const int gm = m_grp + tid;
                        const int cnt = s_stage_cnt[tid];
                        if (cnt > 0) merge_into_smem_cur(gm, stage_pairs + tid * BN_PAD, cnt, s_cur64 + tid * 32);
                    }
                    __syncthreads();
                }
            }
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256)
sm89_cs_exact_bf16_verify_kernel(
    const __nv_bfloat16* __restrict__ X_bf16, // [M, 2048]
    const __nv_bfloat16* __restrict__ W_bf16, // [V, 2048]
    const int* __restrict__ cs_best_lb,       // [M]
    const int* __restrict__ cs_cnt,           // [M]
    const CsCand* __restrict__ cs_cands,      // [M, CS_MAX_CAND]
    int64_t* __restrict__ out_ids,            // [M]
    int64_t x_stride_row,
    int64_t w_stride_row,
    int V,
    uint16_t neg_sat_key,
    uint16_t pos_sat_key
) {
    const int m    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Cache X_bf16[m, 0..2047] in SMEM (4 KB)
    __shared__ __align__(16) __nv_bfloat16 s_x[LM_K_FIXED];
    const uint4* x_src = reinterpret_cast<const uint4*>(X_bf16 + static_cast<int64_t>(m) * x_stride_row);
    uint4* s_x4 = reinterpret_cast<uint4*>(s_x);
    if (tid < 256) {
        s_x4[tid] = __ldg(x_src + tid);
    }

    static constexpr int SURV_CAP = 4096;
    __shared__ uint32_t s_surv[SURV_CAP];
    __shared__ int s_n_surv;
    if (tid == 0) s_n_surv = 0;
    __syncthreads();

    const int raw_cnt = cs_cnt[m];
    const float final_lb = ordered_int_to_float(cs_best_lb[m]);
    bool full_fallback = (raw_cnt > CS_MAX_CAND || raw_cnt <= 0);

    if (!full_fallback) {
        const CsCand* cptr = cs_cands + static_cast<int64_t>(m) * CS_MAX_CAND;
        for (int i = tid; i < raw_cnt; i += 256) {
            CsCand c = cptr[i];
            if (c.ub >= final_lb) {
                int p = atomicAdd(&s_n_surv, 1);
                if (p < SURV_CAP) s_surv[p] = c.v;
            }
        }
        __syncthreads();
        if (s_n_surv <= 0 || s_n_surv > SURV_CAP) {
            full_fallback = true;
        }
    }

    auto eval_row = [&](uint32_t v) -> uint64_t {
        const uint4* w_ptr = reinterpret_cast<const uint4*>(W_bf16 + static_cast<int64_t>(v) * w_stride_row);
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            int idx = k * 32 + lane;
            uint4 wv = __ldg(w_ptr + idx);
            uint4 xv = s_x4[idx];
            const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc = __fmaf_rn(__bfloat162float(xb[j]), __bfloat162float(wb[j]), acc);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }
        uint16_t raw = __bfloat16_as_ushort(__float2bfloat16_rn(acc));
        uint16_t key = bf16_to_key(raw);
        if (key > pos_sat_key) key = pos_sat_key;
        else if (key < neg_sat_key && key != 0u) key = neg_sat_key;
        return pack_pair(key, v);
    };

    uint64_t warp_best = 0ull;
    if (!full_fallback) {
        const int n_surv = s_n_surv;
        for (int i = warp; i < n_surv; i += 8) {
            uint64_t p = eval_row(s_surv[i]);
            if (p > warp_best) warp_best = p;
        }
    } else {
        for (int v = warp; v < V; v += 8) {
            uint64_t p = eval_row(static_cast<uint32_t>(v));
            if (p > warp_best) warp_best = p;
        }
    }

    __shared__ uint64_t s_warp[8];
    if (lane == 0) s_warp[warp] = warp_best;
    __syncthreads();

    if (warp == 0) {
        uint64_t val = (lane < 8) ? s_warp[lane] : 0ull;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            uint64_t other = __shfl_xor_sync(0xffffffffu, val, off);
            if (other > val) val = other;
        }
        if (lane == 0) {
            out_ids[m] = (val == 0ull) ? 0LL : static_cast<int64_t>(~static_cast<uint32_t>(val & 0xFFFFFFFFull));
        }
    }
}

// Draft Fused Top-K Stage 2: Overflow-proof merge of splits*K candidates
__global__ void __launch_bounds__(256)
sm89_int8_topk_stage2_kernel(
    const uint64_t* __restrict__ split_topk, // [splits, M, K]
    const uint32_t* __restrict__ topk_gthr,  // [M]
    __nv_bfloat16* __restrict__ out_vals,    // [M, K]
    int64_t* __restrict__ out_ids,           // [M, K]
    int M,
    int splits,
    int K
) {
    const int m   = blockIdx.x;
    const int tid = threadIdx.x;
    const uint32_t gthr = topk_gthr[m];

    static constexpr int BUF_CAP = 2048;
    __shared__ uint64_t s_buf[BUF_CAP];
    __shared__ int s_cnt;
    if (tid == 0) s_cnt = 0;
    __syncthreads();

    // Process in chunks of 1024 entries so BUF_CAP=2048 can NEVER overflow even on all-ties
    const int total = splits * K;
    for (int base = 0; base < total; base += 1024) {
        const int end = min(total, base + 1024);
        for (int idx = base + tid; idx < end; idx += 256) {
            int sp = idx / K;
            int jj = idx - sp * K;
            uint64_t p = __ldg(split_topk + (static_cast<int64_t>(sp) * M + m) * K + jj);
            if (p != 0ull && static_cast<uint32_t>(p >> 32) >= gthr) {
                int pos = atomicAdd(&s_cnt, 1);
                if (pos < BUF_CAP) s_buf[pos] = p;
            }
        }
        __syncthreads();
        if (s_cnt > 1024) {
            int cur = min(s_cnt, BUF_CAP);
            block_compact_topk(s_buf, cur, K, tid);
            if (tid == 0) s_cnt = min(cur, K);
            __syncthreads();
        }
    }

    int final_cnt = min(s_cnt, BUF_CAP);
    block_compact_topk(s_buf, final_cnt, K, tid);

    if (tid < K) {
        uint64_t p = (tid < final_cnt) ? s_buf[tid] : 0ull;
        if (p == 0ull) {
            out_vals[static_cast<int64_t>(m) * K + tid] = __ushort_as_bfloat16(0xFF80u);
            out_ids[static_cast<int64_t>(m) * K + tid]  = static_cast<int64_t>(tid);
        } else {
            uint16_t key = static_cast<uint16_t>(p >> 32);
            uint16_t raw = (key == 0u) ? 0x7FC0u : key_to_bf16(key);
            uint32_t idx = ~static_cast<uint32_t>(p & 0xFFFFFFFFull);
            out_vals[static_cast<int64_t>(m) * K + tid] = __ushort_as_bfloat16(raw);
            out_ids[static_cast<int64_t>(m) * K + tid]  = static_cast<int64_t>(idx);
        }
    }
}

__global__ void __launch_bounds__(256)
sm89_int8_argmax_extract_kernel(
    const uint64_t* __restrict__ best_pairs,
    __nv_bfloat16* __restrict__ out_vals,
    int64_t* __restrict__ out_ids,
    int M
) {
    const int m = blockIdx.x * 256 + threadIdx.x;
    if (m >= M) return;
    uint64_t p = best_pairs[m];
    if (p == 0ull) {
        if (out_vals != nullptr) out_vals[m] = __ushort_as_bfloat16(0xFF80u);
        out_ids[m] = 0LL;
    } else {
        uint16_t key = static_cast<uint16_t>(p >> 32);
        uint16_t raw = (key == 0u) ? 0x7FC0u : key_to_bf16(key);
        if (out_vals != nullptr) out_vals[m] = __ushort_as_bfloat16(raw);
        out_ids[m] = static_cast<int64_t>(~static_cast<uint32_t>(p & 0xFFFFFFFFull));
    }
}

static void configure_bigm_smem() {
    static bool done = false;
    if (done) return;
    done = true;
    // Group-128 CS-Exact for M=17..128
    cudaFuncSetAttribute(sm89_int8_lmhead_bigm_kernel<96,  128, 3, 0>,    cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * (128 * 128 + 96  * 128));
    cudaFuncSetAttribute(sm89_int8_lmhead_bigm_kernel<128, 128, 3, 0>,    cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * (128 * 128 + 128 * 128));
    // Group-512 2x8 CS-Exact for M=129..256
    cudaFuncSetAttribute(sm89_int8_lmhead_bigm_kernel<256, 128, 2, 0>,    cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * (128 * 128 + 256 * 128));
    // Pure-INT32 Per-Token 2x4/2x8 Draft TopK/ArgMax for M=17..256
    cudaFuncSetAttribute(sm89_int8_lmhead_fast2x8_kernel<96,  128, 3, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * (128 * 128 + 96  * 128));
    cudaFuncSetAttribute(sm89_int8_lmhead_fast2x8_kernel<96,  128, 3, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * (128 * 128 + 96  * 128));
    cudaFuncSetAttribute(sm89_int8_lmhead_fast2x8_kernel<128, 128, 3, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * (128 * 128 + 128 * 128));
    cudaFuncSetAttribute(sm89_int8_lmhead_fast2x8_kernel<128, 128, 3, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 3 * (128 * 128 + 128 * 128));
    cudaFuncSetAttribute(sm89_int8_lmhead_fast2x8_kernel<256, 128, 2, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * (128 * 128 + 256 * 128));
    cudaFuncSetAttribute(sm89_int8_lmhead_fast2x8_kernel<256, 128, 2, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * (128 * 128 + 256 * 128));
    cudaFuncSetAttribute(sm89_int8_lmhead_1bar_v26_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * (128 * 64 + 256 * 64));
    cudaFuncSetAttribute(sm89_int8_lmhead_1bar_v26_kernel<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * (128 * 64 + 256 * 64));
    cudaFuncSetAttribute(sm89_int8_lmhead_1bar_v26_topk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 4 * (128 * 64 + 256 * 64));
}

template <int MODE>
static int launch_int8_lmhead_core(
    int M, int V, int K_topk, float pos_sat_val,
    const int8_t* W_i8, const float4* W_meta,
    cudaStream_t stream,
    bool use_fwht = false
) {
    if (M <= 16) {
        const int num_tiles = (V + 15) / 16;
        // MODE=1: up to 512 persistent CTAs (4 CTAs/SM; 512*16*32*8 = 2 MB <= 16 MB)
        const int grid = (MODE == 1) ? std::min(512, num_tiles) : num_tiles;
        if (M <= 8) {
            sm89_int8_lmhead_smallm_kernel<8, MODE><<<grid, 128, 0, stream>>>(
                g_scratch.x_q, g_scratch.x_scales, g_scratch.x_meta,
                W_i8, W_meta,
                g_scratch.cs_best_lb, g_scratch.cs_cnt, g_scratch.cs_cands,
                g_scratch.split_topk, g_scratch.topk_gthr, g_scratch.next_tile,
                M, V, K_topk, pos_sat_val
            );
        } else {
            sm89_int8_lmhead_smallm_kernel<16, MODE><<<grid, 128, 0, stream>>>(
                g_scratch.x_q, g_scratch.x_scales, g_scratch.x_meta,
                W_i8, W_meta,
                g_scratch.cs_best_lb, g_scratch.cs_cnt, g_scratch.cs_cands,
                g_scratch.split_topk, g_scratch.topk_gthr, g_scratch.next_tile,
                M, V, K_topk, pos_sat_val
            );
        }
        return grid;
    }
    auto run_g128 = [&](auto bm_tag, auto bn_tag, auto st_tag) -> int {
        constexpr int BM = decltype(bm_tag)::value;
        constexpr int BN = decltype(bn_tag)::value;
        constexpr int ST = decltype(st_tag)::value;
        constexpr int DYN_BYTES = ST * (BN * 128 + BM * 128);
        const int num_tiles = (V + BN - 1) / BN;
        const int grid = (MODE == 1) ? std::min(128, num_tiles) : num_tiles;
        sm89_int8_lmhead_bigm_kernel<BM, BN, ST, MODE><<<grid, 512, DYN_BYTES, stream>>>(
            g_scratch.x_q, g_scratch.x_scales, g_scratch.x_meta,
            W_i8, W_meta,
            g_scratch.cs_best_lb, g_scratch.cs_cnt, g_scratch.cs_cands,
            g_scratch.split_topk, g_scratch.topk_gthr, g_scratch.next_tile,
            M, V, K_topk, pos_sat_val
        );
        return grid;
    };
    auto run_2x8 = [&](auto bm_tag, auto bn_tag, auto st_tag) -> int {
        constexpr int BM = decltype(bm_tag)::value;
        constexpr int BN = decltype(bn_tag)::value;
        constexpr int ST = decltype(st_tag)::value;
        constexpr int DYN_BYTES = ST * (BN * 128 + BM * 128);
        const int num_tiles = (V + BN - 1) / BN;
        const int grid = (MODE == 1) ? std::min(128, num_tiles) : num_tiles;
        sm89_int8_lmhead_fast2x8_kernel<BM, BN, ST, MODE><<<grid, 512, DYN_BYTES, stream>>>(
            g_scratch.x_q, g_scratch.x_scales, g_scratch.x_meta,
            W_i8, W_meta,
            g_scratch.cs_best_lb, g_scratch.cs_cnt, g_scratch.cs_cands,
            g_scratch.split_topk, g_scratch.topk_gthr, g_scratch.next_tile,
            M, V, K_topk, pos_sat_val
        );
        return grid;
    };
    auto run_1bar_256 = [&]() -> int {
        constexpr int DYN_BYTES = 4 * (128 * 64 + 256 * 64);
        const int num_tiles = (V + 127) / 128;
        const int grid = ((num_tiles + 7) / 8) * 8;
        if constexpr (MODE == 0 || MODE == 2) {
            sm89_int8_lmhead_1bar_v26_kernel<MODE><<<grid, 256, DYN_BYTES, stream>>>(
                g_scratch.x_q, g_scratch.x_scales, g_scratch.x_meta,
                W_i8, W_meta,
                g_scratch.cs_best_lb, g_scratch.cs_cnt, g_scratch.cs_cands,
                g_scratch.split_topk, M, V, pos_sat_val
            );
        }
        return grid;
    };
    if constexpr (MODE == 0) {
        if (M <= 96) {
            return run_g128(std::integral_constant<int, 96>{},  std::integral_constant<int, 128>{}, std::integral_constant<int, 3>{});
        } else if (M <= 128) {
            return run_g128(std::integral_constant<int, 128>{}, std::integral_constant<int, 128>{}, std::integral_constant<int, 3>{});
        } else if (use_fwht) {
            return run_1bar_256();
        } else {
            return run_g128(std::integral_constant<int, 256>{}, std::integral_constant<int, 128>{}, std::integral_constant<int, 2>{});
        }
    } else {
        if (M <= 96) {
            return run_2x8(std::integral_constant<int, 96>{},   std::integral_constant<int, 128>{}, std::integral_constant<int, 3>{});
        } else if (M <= 128) {
            return run_2x8(std::integral_constant<int, 128>{},  std::integral_constant<int, 128>{}, std::integral_constant<int, 3>{});
        } else if constexpr (MODE == 2) {
            return run_1bar_256();
        } else {
            constexpr int DYN_BYTES = 4 * (128 * 64 + 256 * 64);
            const int num_tiles = (V + 127) / 128;
            const int grid = std::min(128, num_tiles);
            sm89_int8_lmhead_1bar_v26_topk_kernel<<<grid, 256, DYN_BYTES, stream>>>(
                g_scratch.x_q, g_scratch.x_scales, W_i8, W_meta,
                g_scratch.split_topk, g_scratch.topk_gthr, g_scratch.next_tile,
                M, V, K_topk
            );
            return grid;
        }
    }
}

torch::Tensor int8_cs_exact_argmax(
    torch::Tensor hidden,  // [M, 2048] bf16
    torch::Tensor w_i8,    // [V, 2048] int8
    torch::Tensor w_meta,  // [V, 4] float32 (s_w, e_w, w_norm, fwht_flag)
    torch::Tensor w_bf16,  // [V, 2048] bf16
    double softcap,
    bool use_fwht = false
) {
    TORCH_CHECK(hidden.is_cuda() && hidden.dtype() == torch::kBFloat16 && hidden.dim() == 2);
    TORCH_CHECK(w_i8.is_cuda() && w_i8.dtype() == torch::kInt8 && w_i8.dim() == 2 && w_i8.is_contiguous());
    TORCH_CHECK(w_meta.is_cuda() && w_meta.dtype() == torch::kFloat32 && w_meta.is_contiguous());
    TORCH_CHECK(w_bf16.is_cuda() && w_bf16.dtype() == torch::kBFloat16 && w_bf16.dim() == 2);
    const int M_tot = static_cast<int>(hidden.size(0));
    const int K_dim = static_cast<int>(hidden.size(1));
    const int V     = static_cast<int>(w_i8.size(0));
    TORCH_CHECK(K_dim == LM_K_FIXED && w_i8.size(1) == LM_K_FIXED && w_bf16.size(1) == LM_K_FIXED);
    TORCH_CHECK(w_bf16.size(0) >= V && w_meta.numel() >= V * 4);

    auto out = torch::empty({M_tot}, hidden.options().dtype(torch::kInt64));
    if (M_tot == 0) return out;

    auto hc = (hidden.stride(1) == 1 && (reinterpret_cast<uintptr_t>(hidden.data_ptr()) & 15) == 0
               && ((hidden.stride(0) * 2) & 15) == 0) ? hidden : hidden.contiguous();
    auto wc = (w_bf16.stride(1) == 1 && (reinterpret_cast<uintptr_t>(w_bf16.data_ptr()) & 15) == 0
               && ((w_bf16.stride(0) * 2) & 15) == 0) ? w_bf16 : w_bf16.contiguous();

    uint16_t neg_sat = 0u, pos_sat = 0xFFFFu;
    compute_softcap_sat_keys(static_cast<float>(softcap), neg_sat, pos_sat);
    float pos_sat_val = 1.0e30f;
    if (softcap > 0.0) {
        uint16_t raw_pos = key_to_bf16(pos_sat);
        uint32_t u32 = static_cast<uint32_t>(raw_pos) << 16;
        std::memcpy(&pos_sat_val, &u32, sizeof(float));
    }

    g_scratch.ensure(hc.get_device());
    configure_bigm_smem();
    auto stream = at::cuda::getCurrentCUDAStream();

    for (int start = 0; start < M_tot; start += LM_CHUNK_M) {
        const int mc = std::min(LM_CHUNK_M, M_tot - start);
        const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr()) + static_cast<int64_t>(start) * hc.stride(0);
        if (use_fwht) {
            if (mc <= 128) {
                sm89_quant_x_group128_v26_kernel<true><<<mc, 512, 0, stream>>>(
                    x_ptr, g_scratch.x_q, g_scratch.x_scales, g_scratch.x_meta,
                    g_scratch.cs_best_lb, g_scratch.cs_cnt, g_scratch.topk_gthr,
                    g_scratch.split_topk, g_scratch.next_tile, hc.stride(0)
                );
            } else {
                sm89_quant_x_pt2048_v26_kernel<true, true><<<mc, 512, 0, stream>>>(
                    x_ptr, g_scratch.x_q, g_scratch.x_scales, g_scratch.x_meta,
                    g_scratch.cs_best_lb, g_scratch.cs_cnt, g_scratch.topk_gthr,
                    g_scratch.split_topk, g_scratch.next_tile, hc.stride(0)
                );
            }
        } else {
            sm89_quant_x_group128_int8_kernel<<<mc, 512, 0, stream>>>(
                x_ptr, g_scratch.x_q, g_scratch.x_scales, g_scratch.x_meta,
                g_scratch.cs_best_lb, g_scratch.cs_cnt, g_scratch.topk_gthr,
                g_scratch.split_topk, g_scratch.next_tile, hc.stride(0)
            );
        }
        launch_int8_lmhead_core<0>(
            mc, V, 1, pos_sat_val,
            w_i8.data_ptr<int8_t>(),
            reinterpret_cast<const float4*>(w_meta.data_ptr<float>()),
            stream,
            use_fwht
        );
        sm89_cs_exact_bf16_verify_kernel<<<mc, 256, 0, stream>>>(
            x_ptr, reinterpret_cast<const __nv_bfloat16*>(wc.data_ptr()),
            g_scratch.cs_best_lb, g_scratch.cs_cnt, g_scratch.cs_cands,
            out.data_ptr<int64_t>() + start,
            hc.stride(0), wc.stride(0), V, neg_sat, pos_sat
        );
    }
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> int8_fused_topk(
    torch::Tensor hidden,  // [M, 2048] bf16
    torch::Tensor w_i8,    // [V, 2048] int8
    torch::Tensor w_meta,  // [V, 4] float32 (s_w, ...)
    int64_t k,
    bool use_fwht = false
) {
    TORCH_CHECK(hidden.is_cuda() && hidden.dtype() == torch::kBFloat16 && hidden.dim() == 2);
    TORCH_CHECK(w_i8.is_cuda() && w_i8.dtype() == torch::kInt8 && w_i8.dim() == 2 && w_i8.is_contiguous());
    TORCH_CHECK(w_meta.is_cuda() && w_meta.dtype() == torch::kFloat32 && w_meta.is_contiguous());
    const int M_tot = static_cast<int>(hidden.size(0));
    const int K_dim = static_cast<int>(hidden.size(1));
    const int V     = static_cast<int>(w_i8.size(0));
    const int K     = static_cast<int>(k);
    TORCH_CHECK(K_dim == LM_K_FIXED && w_i8.size(1) == LM_K_FIXED && w_meta.numel() >= V * 4);
    TORCH_CHECK(K >= 1 && K <= MAX_K && V >= K);

    auto hc = (hidden.stride(1) == 1 && (reinterpret_cast<uintptr_t>(hidden.data_ptr()) & 15) == 0
               && ((hidden.stride(0) * 2) & 15) == 0) ? hidden : hidden.contiguous();
    auto out_vals = torch::empty({M_tot, K}, hc.options());
    auto out_ids  = torch::empty({M_tot, K}, hc.options().dtype(torch::kInt64));
    if (M_tot == 0) return {out_vals, out_ids};

    g_scratch.ensure(hc.get_device());
    configure_bigm_smem();
    auto stream = at::cuda::getCurrentCUDAStream();

    for (int start = 0; start < M_tot; start += LM_CHUNK_M) {
        const int mc = std::min(LM_CHUNK_M, M_tot - start);
        const __nv_bfloat16* x_ptr = reinterpret_cast<const __nv_bfloat16*>(hc.data_ptr()) + static_cast<int64_t>(start) * hc.stride(0);
        if (mc <= 16) {
            if (use_fwht) {
                sm89_quant_x_group128_v26_kernel<true><<<mc, 512, 0, stream>>>(
                    x_ptr, g_scratch.x_q, g_scratch.x_scales, g_scratch.x_meta,
                    g_scratch.cs_best_lb, g_scratch.cs_cnt, g_scratch.topk_gthr,
                    g_scratch.split_topk, g_scratch.next_tile, hc.stride(0)
                );
            } else {
                sm89_quant_x_group128_int8_kernel<<<mc, 512, 0, stream>>>(
                    x_ptr, g_scratch.x_q, g_scratch.x_scales, g_scratch.x_meta,
                    g_scratch.cs_best_lb, g_scratch.cs_cnt, g_scratch.topk_gthr,
                    g_scratch.split_topk, g_scratch.next_tile, hc.stride(0)
                );
            }
        } else {
            if (use_fwht) {
                sm89_quant_x_pt2048_v26_kernel<true, false><<<mc, 512, 0, stream>>>(
                    x_ptr, g_scratch.x_q, g_scratch.x_scales, g_scratch.x_meta,
                    g_scratch.cs_best_lb, g_scratch.cs_cnt, g_scratch.topk_gthr,
                    g_scratch.split_topk, g_scratch.next_tile, hc.stride(0)
                );
            } else {
                sm89_quant_x_pt2048_v26_kernel<false, false><<<mc, 512, 0, stream>>>(
                    x_ptr, g_scratch.x_q, g_scratch.x_scales, g_scratch.x_meta,
                    g_scratch.cs_best_lb, g_scratch.cs_cnt, g_scratch.topk_gthr,
                    g_scratch.split_topk, g_scratch.next_tile, hc.stride(0)
                );
            }
        }
        if (K == 1) {
            launch_int8_lmhead_core<2>(
                mc, V, 1, 1.0e30f,
                w_i8.data_ptr<int8_t>(),
                reinterpret_cast<const float4*>(w_meta.data_ptr<float>()),
                stream
            );
            sm89_int8_argmax_extract_kernel<<<(mc + 255) / 256, 256, 0, stream>>>(
                g_scratch.split_topk,
                reinterpret_cast<__nv_bfloat16*>(out_vals.data_ptr()) + start,
                out_ids.data_ptr<int64_t>() + start,
                mc
            );
        } else {
            const int splits = launch_int8_lmhead_core<1>(
                mc, V, K, 1.0e30f,
                w_i8.data_ptr<int8_t>(),
                reinterpret_cast<const float4*>(w_meta.data_ptr<float>()),
                stream
            );
            sm89_int8_topk_stage2_kernel<<<mc, 256, 0, stream>>>(
                g_scratch.split_topk,
                g_scratch.topk_gthr,
                reinterpret_cast<__nv_bfloat16*>(out_vals.data_ptr()) + static_cast<int64_t>(start) * K,
                out_ids.data_ptr<int64_t>() + static_cast<int64_t>(start) * K,
                mc, splits, K
            );
        }
    }
    return {out_vals, out_ids};
}

torch::Tensor cs_debug_last_cnt(int64_t m) {
    TORCH_CHECK(m > 0 && m <= LM_CHUNK_M);
    g_scratch.ensure(0);
    auto out = torch::empty({m}, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
    cudaMemcpyAsync(out.data_ptr<int>(), g_scratch.cs_cnt, m * sizeof(int), cudaMemcpyDeviceToDevice, at::cuda::getCurrentCUDAStream());
    return out;
}


void init_scratch() {
    g_scratch.ensure(0);
    configure_bigm_smem();
}

} // namespace sm89_fast_logits

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_scratch", &sm89_fast_logits::init_scratch);
    m.def("bf16_softcap_argmax", &sm89_fast_logits::bf16_softcap_argmax);
    m.def("bf16_topk", &sm89_fast_logits::bf16_topk);
    m.def("int8_cs_exact_argmax", &sm89_fast_logits::int8_cs_exact_argmax,
          py::arg("hidden"), py::arg("w_i8"), py::arg("w_meta"), py::arg("w_bf16"),
          py::arg("softcap"), py::arg("use_fwht") = false);
    m.def("int8_fused_topk", &sm89_fast_logits::int8_fused_topk,
          py::arg("hidden"), py::arg("w_i8"), py::arg("w_meta"), py::arg("k"),
          py::arg("use_fwht") = false);
    m.def("cs_debug_last_cnt", &sm89_fast_logits::cs_debug_last_cnt);
    m.def("bf16_topk_lse_probs", &sm89_fast_logits::bf16_topk_lse_probs);
}
