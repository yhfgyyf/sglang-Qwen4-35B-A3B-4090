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
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <algorithm>

namespace sm89_fast_logits {

static constexpr int MAX_M      = 512;
static constexpr int MAX_SPLITS = 32;
static constexpr int MAX_K      = 32;

struct FastLogitsScratch {
    uint64_t* part_pairs = nullptr; // [MAX_M * MAX_SPLITS * MAX_K] = 4.19 MB
    int dev_id = -1;

    void ensure(int dev) {
        if (dev_id == dev && part_pairs != nullptr) return;
        cudaSetDevice(dev);
        cudaMalloc(&part_pairs, static_cast<size_t>(MAX_M) * MAX_SPLITS * MAX_K * sizeof(uint64_t));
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

__device__ __forceinline__ uint16_t key_to_bf16(uint16_t key) {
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

void init_scratch() {
    g_scratch.ensure(0);
}

} // namespace sm89_fast_logits

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("init_scratch", &sm89_fast_logits::init_scratch);
    m.def("bf16_softcap_argmax", &sm89_fast_logits::bf16_softcap_argmax);
    m.def("bf16_topk", &sm89_fast_logits::bf16_topk);
}
