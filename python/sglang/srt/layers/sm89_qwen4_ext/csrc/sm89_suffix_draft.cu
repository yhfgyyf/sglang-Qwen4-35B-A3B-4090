#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

static constexpr int HIST_SIZE = 65536;
static constexpr int HIST_MASK = HIST_SIZE - 1;
static constexpr int MAX_TAIL = 64;

__global__ void suffix_copy_prefix_kernel(
    int32_t* __restrict__ hist_buf,
    int32_t slot,
    int64_t start_pos,
    const int32_t* __restrict__ tokens,
    int32_t n_tokens
) {
    int32_t* row = hist_buf + (int64_t)slot * HIST_SIZE;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int i = idx; i < n_tokens; i += stride) {
        row[(start_pos + i) & HIST_MASK] = tokens[i];
    }
}

__global__ void suffix_append_extend_kernel(
    int32_t* __restrict__ hist_buf,
    const int32_t* __restrict__ req_pool_indices,
    const int32_t* __restrict__ prefix_lens,
    const int32_t* __restrict__ extend_lens,
    const int32_t* __restrict__ extend_starts,
    const int64_t* __restrict__ input_ids,
    int32_t bs
) {
    int b = blockIdx.x;
    if (b >= bs) return;
    int32_t slot = req_pool_indices[b];
    int32_t pref = prefix_lens[b];
    int32_t elen = extend_lens[b];
    int32_t estart = extend_starts[b];
    int32_t* row = hist_buf + (int64_t)slot * HIST_SIZE;
    int tid = blockIdx.y * blockDim.x + threadIdx.x;
    int stride = gridDim.y * blockDim.x;
    for (int j = tid; j < elen; j += stride) {
        int64_t tok = input_ids[estart + j];
        row[(pref + j) & HIST_MASK] = (tok >= 0 && tok < 248320) ? (int32_t)tok : -1;
    }
}

__global__ void suffix_commit_decode_kernel(
    int32_t* __restrict__ hist_buf,
    const int32_t* __restrict__ req_pool_indices,
    const int32_t* __restrict__ prefix_lens_i32,
    const int64_t* __restrict__ prefix_lens_i64,
    bool pref_i64,
    const int64_t* __restrict__ out_tokens,
    int32_t out_stride,
    const int32_t* __restrict__ commit_lens,
    int32_t bs
) {
    int b = blockIdx.x;
    if (b >= bs) return;
    int tid = threadIdx.x;
    int32_t slot = req_pool_indices[b];
    int64_t pos0 = pref_i64 ? prefix_lens_i64[b] : (int64_t)prefix_lens_i32[b];
    int32_t clen = commit_lens[b];
    int32_t* row = hist_buf + (int64_t)slot * HIST_SIZE;
    if (tid < clen) {
        row[(pos0 + 1 + tid) & HIST_MASK] = (int32_t)out_tokens[b * out_stride + tid];
    }
}

__global__ void suffix_prep_kernel(
    int32_t* __restrict__ hist_buf,
    const int32_t* __restrict__ req_pool_indices,
    const int32_t* __restrict__ prefix_lens_i32,
    const int64_t* __restrict__ prefix_lens_i64,
    bool pref_i64,
    const int64_t* __restrict__ anchor_tokens,
    int32_t anchor_stride,
    uint64_t* __restrict__ best_keys,
    int32_t* __restrict__ all_skip_flag,
    int32_t bs
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b == 0 && all_skip_flag != nullptr) {
        *all_skip_flag = 1;
    }
    if (b >= bs) return;
    int32_t slot = req_pool_indices[b];
    int64_t pos0 = pref_i64 ? prefix_lens_i64[b] : (int64_t)prefix_lens_i32[b];
    hist_buf[(int64_t)slot * HIST_SIZE + (pos0 & HIST_MASK)] = (int32_t)anchor_tokens[b * anchor_stride];
    best_keys[b] = 0ULL;
}

__global__ void suffix_scan_kernel(
    const int32_t* __restrict__ hist_buf,
    const int32_t* __restrict__ req_pool_indices,
    const int32_t* __restrict__ prefix_lens_i32,
    const int64_t* __restrict__ prefix_lens_i64,
    bool pref_i64,
    uint64_t* __restrict__ best_keys,
    int32_t bs,
    int32_t min_match,
    int32_t max_match
) {
    int b = blockIdx.x;
    if (b >= bs) return;
    int32_t slot = req_pool_indices[b];
    int64_t pos0 = pref_i64 ? prefix_lens_i64[b] : (int64_t)prefix_lens_i32[b];
    int64_t L = pos0 + 1;
    if (L <= min_match) return;

    const int32_t* row = hist_buf + (int64_t)slot * HIST_SIZE;
    int64_t win_lo = (L > HIST_SIZE) ? (L - HIST_SIZE) : 0;
    int32_t tail_len = (int32_t)min((int64_t)max_match, L - win_lo);

    __shared__ int32_t s_tail[MAX_TAIL];
    if (threadIdx.x < tail_len) {
        s_tail[threadIdx.x] = row[(pos0 - threadIdx.x) & HIST_MASK];
    }
    __syncthreads();

    int32_t t0 = s_tail[0];
    int32_t t1 = (tail_len > 1) ? s_tail[1] : -1;
    int32_t t2 = (tail_len > 2) ? s_tail[2] : -1;

    int64_t p_lo = win_lo + min_match - 1;
    int64_t p_hi = pos0 - 1;
    int64_t total_p = p_hi - p_lo + 1;
    if (total_p <= 0) return;

    int64_t tid = (int64_t)blockIdx.y * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.y * blockDim.x;

    uint64_t local_best = 0ULL;
    for (int64_t off = tid; off < total_p; off += stride) {
        int64_t p = p_lo + off;
        if (row[p & HIST_MASK] == t0 &&
            row[(p - 1) & HIST_MASK] == t1 &&
            row[(p - 2) & HIST_MASK] == t2) {
            int32_t max_m = (int32_t)min((int64_t)tail_len, p - win_lo + 1);
            int32_t mlen = 3;
            while (mlen < max_m && row[(p - mlen) & HIST_MASK] == s_tail[mlen]) {
                mlen++;
            }
            if (mlen >= min_match) {
                uint64_t key = ((uint64_t)(uint32_t)mlen << 32) | (uint64_t)(uint32_t)p;
                if (key > local_best) local_best = key;
            }
        }
    }

    // Warp reduction
    for (int offset = 16; offset > 0; offset >>= 1) {
        uint64_t other = __shfl_down_sync(0xffffffff, local_best, offset);
        if (other > local_best) local_best = other;
    }

    __shared__ uint64_t s_warp[8];
    int warp_id = threadIdx.x >> 5;
    int lane_id = threadIdx.x & 31;
    if (lane_id == 0) s_warp[warp_id] = local_best;
    __syncthreads();

    if (warp_id == 0) {
        uint64_t val = (lane_id < (blockDim.x >> 5)) ? s_warp[lane_id] : 0ULL;
        for (int offset = 4; offset > 0; offset >>= 1) {
            uint64_t other = __shfl_down_sync(0xffffffff, val, offset);
            if (other > val) val = other;
        }
        if (lane_id == 0 && val > 0ULL) {
            atomicMax((unsigned long long*)&best_keys[b], (unsigned long long)val);
        }
    }
}

__global__ void suffix_apply_kernel(
    const int32_t* __restrict__ hist_buf,
    const int32_t* __restrict__ req_pool_indices,
    const int32_t* __restrict__ prefix_lens_i32,
    const int64_t* __restrict__ prefix_lens_i64,
    bool pref_i64,
    const uint64_t* __restrict__ best_keys,
    int64_t* __restrict__ draft_tokens,
    int32_t block_size,
    int64_t* __restrict__ cand_ids,
    float* __restrict__ q_rows,
    int32_t top_k,
    float* __restrict__ confidence,
    int64_t* __restrict__ stats,
    int32_t* __restrict__ all_skip_flag,
    int32_t bs,
    int32_t min_match,
    int32_t skip_min_match,
    bool apply_override
) {
    int b = blockIdx.x;
    if (b >= bs) return;
    int tid = threadIdx.x;
    int32_t gamma = block_size - 1;

    uint64_t key = best_keys[b];
    int32_t mlen = (int32_t)(key >> 32);
    int64_t p = (int64_t)(uint32_t)(key & 0xFFFFFFFFULL);
    int64_t pos0 = pref_i64 ? prefix_lens_i64[b] : (int64_t)prefix_lens_i32[b];

    int32_t k_fill = 0;
    int64_t period = 1;
    if (mlen >= min_match && p < pos0) {
        period = pos0 - p;
        if (mlen >= period) {
            k_fill = gamma;
        } else {
            k_fill = (int32_t)min((int64_t)gamma, period);
        }
    }

    if (tid == 0) {
        if (all_skip_flag != nullptr) {
            if (!(mlen >= skip_min_match && k_fill == gamma)) {
                atomicAnd(all_skip_flag, 0);
            }
        }
        if (stats != nullptr && apply_override) {
            atomicAdd((unsigned long long*)&stats[0], 1ULL);
            if (k_fill > 0) {
                atomicAdd((unsigned long long*)&stats[1], 1ULL);
                if (k_fill == gamma) atomicAdd((unsigned long long*)&stats[2], 1ULL);
                atomicAdd((unsigned long long*)&stats[3], (unsigned long long)k_fill);
            }
        }
    }

    if (!apply_override || k_fill <= 0) return;

    int32_t slot = req_pool_indices[b];
    const int32_t* row = hist_buf + (int64_t)slot * HIST_SIZE;

    if (tid < k_fill) {
        int32_t tok = row[(p + 1 + (tid % period)) & HIST_MASK];
        if (tok < 0 || tok >= 248320) return;
        draft_tokens[b * block_size + 1 + tid] = (int64_t)tok;
        if (cand_ids != nullptr && q_rows != nullptr) {
            int64_t base = ((int64_t)b * gamma + tid) * top_k;
            cand_ids[base + 0] = (int64_t)tok;
            q_rows[base + 0] = 1.0f;
            for (int k = 1; k < top_k; k++) {
                q_rows[base + k] = 0.0f;
            }
        }
        if (confidence != nullptr) {
            float boost = (mlen >= 8) ? 0.985f : 0.90f;
            float cur = confidence[b * gamma + tid];
            if (boost > cur) confidence[b * gamma + tid] = boost;
        }
    }
}

void suffix_copy_prefix(torch::Tensor hist_buf, int64_t slot, int64_t start_pos, torch::Tensor tokens_i32) {
    int32_t n = (int32_t)tokens_i32.numel();
    if (n <= 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    int blocks = std::min((n + 255) / 256, 64);
    suffix_copy_prefix_kernel<<<blocks, 256, 0, stream>>>(
        hist_buf.data_ptr<int32_t>(), (int32_t)slot, start_pos, tokens_i32.data_ptr<int32_t>(), n
    );
}

void suffix_append_extend(
    torch::Tensor hist_buf,
    torch::Tensor req_pool_indices,
    torch::Tensor prefix_lens,
    torch::Tensor extend_lens,
    torch::Tensor extend_starts,
    torch::Tensor input_ids
) {
    int32_t bs = (int32_t)req_pool_indices.numel();
    if (bs <= 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid(bs, 8);
    suffix_append_extend_kernel<<<grid, 256, 0, stream>>>(
        hist_buf.data_ptr<int32_t>(),
        req_pool_indices.data_ptr<int32_t>(),
        prefix_lens.data_ptr<int32_t>(),
        extend_lens.data_ptr<int32_t>(),
        extend_starts.data_ptr<int32_t>(),
        input_ids.data_ptr<int64_t>(),
        bs
    );
}

void suffix_commit_decode(
    torch::Tensor hist_buf,
    torch::Tensor req_pool_indices,
    torch::Tensor prefix_lens,
    torch::Tensor out_tokens,
    torch::Tensor commit_lens
) {
    int32_t bs = (int32_t)req_pool_indices.numel();
    if (bs <= 0) return;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    bool pref_i64 = (prefix_lens.scalar_type() == torch::kInt64);
    suffix_commit_decode_kernel<<<bs, 32, 0, stream>>>(
        hist_buf.data_ptr<int32_t>(),
        req_pool_indices.data_ptr<int32_t>(),
        pref_i64 ? nullptr : prefix_lens.data_ptr<int32_t>(),
        pref_i64 ? prefix_lens.data_ptr<int64_t>() : nullptr,
        pref_i64,
        out_tokens.data_ptr<int64_t>(),
        (int32_t)out_tokens.stride(0),
        commit_lens.data_ptr<int32_t>(),
        bs
    );
}

void suffix_search_apply(
    torch::Tensor hist_buf,
    torch::Tensor req_pool_indices,
    torch::Tensor prefix_lens,
    torch::Tensor draft_tokens,
    torch::Tensor best_keys,
    c10::optional<torch::Tensor> cand_ids,
    c10::optional<torch::Tensor> q_rows,
    c10::optional<torch::Tensor> confidence,
    c10::optional<torch::Tensor> stats,
    c10::optional<torch::Tensor> all_skip_flag,
    int64_t min_match,
    int64_t max_match,
    int64_t skip_min_match,
    bool apply_override
) {
    int32_t bs = (int32_t)req_pool_indices.numel();
    if (bs <= 0) return;
    int32_t block_size = (int32_t)draft_tokens.size(1);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    bool pref_i64 = (prefix_lens.scalar_type() == torch::kInt64);

    int prep_blocks = (bs + 31) / 32;
    suffix_prep_kernel<<<prep_blocks, 32, 0, stream>>>(
        hist_buf.data_ptr<int32_t>(),
        req_pool_indices.data_ptr<int32_t>(),
        pref_i64 ? nullptr : prefix_lens.data_ptr<int32_t>(),
        pref_i64 ? prefix_lens.data_ptr<int64_t>() : nullptr,
        pref_i64,
        draft_tokens.data_ptr<int64_t>(),
        (int32_t)draft_tokens.stride(0),
        (uint64_t*)best_keys.data_ptr<int64_t>(),
        all_skip_flag.has_value() ? all_skip_flag->data_ptr<int32_t>() : nullptr,
        bs
    );

    int32_t num_chunks = (bs <= 4) ? 16 : ((bs <= 16) ? 8 : 4);
    dim3 scan_grid(bs, num_chunks);
    suffix_scan_kernel<<<scan_grid, 256, 0, stream>>>(
        hist_buf.data_ptr<int32_t>(),
        req_pool_indices.data_ptr<int32_t>(),
        pref_i64 ? nullptr : prefix_lens.data_ptr<int32_t>(),
        pref_i64 ? prefix_lens.data_ptr<int64_t>() : nullptr,
        pref_i64,
        (uint64_t*)best_keys.data_ptr<int64_t>(),
        bs,
        (int32_t)min_match,
        (int32_t)std::min<int64_t>(max_match, MAX_TAIL)
    );

    int32_t top_k = cand_ids.has_value() ? (int32_t)cand_ids->size(2) : 0;
    suffix_apply_kernel<<<bs, 32, 0, stream>>>(
        hist_buf.data_ptr<int32_t>(),
        req_pool_indices.data_ptr<int32_t>(),
        pref_i64 ? nullptr : prefix_lens.data_ptr<int32_t>(),
        pref_i64 ? prefix_lens.data_ptr<int64_t>() : nullptr,
        pref_i64,
        (uint64_t*)best_keys.data_ptr<int64_t>(),
        draft_tokens.data_ptr<int64_t>(),
        block_size,
        cand_ids.has_value() ? cand_ids->data_ptr<int64_t>() : nullptr,
        q_rows.has_value() ? q_rows->data_ptr<float>() : nullptr,
        top_k,
        confidence.has_value() ? confidence->data_ptr<float>() : nullptr,
        stats.has_value() ? stats->data_ptr<int64_t>() : nullptr,
        all_skip_flag.has_value() ? all_skip_flag->data_ptr<int32_t>() : nullptr,
        bs,
        (int32_t)min_match,
        (int32_t)skip_min_match,
        apply_override
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("suffix_copy_prefix", &suffix_copy_prefix);
    m.def("suffix_append_extend", &suffix_append_extend);
    m.def("suffix_commit_decode", &suffix_commit_decode);
    m.def("suffix_search_apply", &suffix_search_apply);
}
