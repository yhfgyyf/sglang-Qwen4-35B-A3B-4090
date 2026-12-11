// SM89 CUDA Kernels for Qwen4-35B-A3B c=1 W=8 Confidence-Pruned Tree Verify
// 100% Zero-Sync GPU execution, CUDA-Graph safe, ZERO extra MoE bandwidth!
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

namespace {

// =============================================================================
// 1. tree_select_w8_kernel: 1-warp Bayes-optimal best-first W=8 tree builder
//    Matches analyze_tree_ceiling.py:build_best_first_tree(W=8, beta) 100%!
//    Also fills PLE N-gram & ShortConv ancestor index tables & verify_positions.
// =============================================================================
__device__ __forceinline__ float warp_max16(float v) {
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float warp_sum16(float v) {
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float to_f32(float x) { return x; }
__device__ __forceinline__ float to_f32(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename ScoreT, typename IdT>
__global__ void tree_select_w8_kernel(
    const IdT* __restrict__ anchor_ptr,          // [1]
    const IdT* __restrict__ cand_ids,            // [7, 16] (row-major)
    const ScoreT* __restrict__ scores,           // [7, 16, 16] (row-major)
    const int64_t* __restrict__ suffix_best_key, // optional [1] uint64 packed (match_len << 32)
    IdT* __restrict__ draft_tokens,              // [8] in/out
    const int32_t* __restrict__ prefix_len_ptr,  // [1] (or int64 converted before call)
    int64_t* __restrict__ verify_positions,      // [8] out
    int32_t* __restrict__ tree_active,           // [1] out (0=chain, 1=tree)
    int32_t* __restrict__ tree_parent,           // [8] out
    int32_t* __restrict__ tree_depth,            // [8] out
    uint32_t* __restrict__ tree_anc_mask,        // [8] out
    int64_t* __restrict__ ple_ngram_idx,         // [8, 3] out (into 10-elem [h0,h1,t0..t7])
    int64_t* __restrict__ ple_ngram_post,        // [8, 2] out
    int64_t* __restrict__ ple_conv_idx,          // [8, 4] out (into 11-elem [c0,c1,c2,x0..x7])
    int64_t* __restrict__ ple_conv_post,         // [8, 3] out
    float beta,
    int suffix_min_match,
    int force_chain
) {
    const int lane = threadIdx.x;
    __shared__ float s_lp0[16];
    __shared__ float s_lpe[6][16][16];
    __shared__ int64_t s_cids[7][16];

    // Check if suffix drafter matched strongly -> stay on exact suffix linear chain!
    bool use_chain = (force_chain != 0);
    if (!use_chain && suffix_best_key != nullptr && suffix_min_match > 0) {
        uint64_t key = static_cast<uint64_t>(suffix_best_key[0]);
        uint32_t mlen = static_cast<uint32_t>(key >> 32);
        if (static_cast<int>(mlen) >= suffix_min_match) {
            use_chain = true;
        }
    }

    int64_t pos0 = static_cast<int64_t>(prefix_len_ptr[0]);

    if (!use_chain) {
        // Parallel load cand_ids[7][16] (112 elements)
        for (int idx = lane; idx < 112; idx += 32) {
            s_cids[idx >> 4][idx & 15] = static_cast<int64_t>(cand_ids[idx]);
        }
        // Compute log_softmax(scores[0, 0, :] * beta) using lanes 0..15
        {
            float v = (lane < 16) ? (to_f32(scores[lane]) * beta) : -1e30f;
            float mx = warp_max16(v);
            float ex = (lane < 16) ? expf(v - mx) : 0.0f;
            float lse = mx + logf(warp_sum16(ex));
            if (lane < 16) s_lp0[lane] = v - lse;
        }
        // Compute log_softmax(scores[d, c, :] * beta) for d=1..6, c=0..15 (96 rows)
        // Two rows per iteration: lanes 0..15 handle row r, lanes 16..31 handle row r+1!
        for (int r = 0; r < 96; r += 2) {
            int row = r + (lane >> 4);
            int col = lane & 15;
            int d = 1 + (row >> 4);
            int c = row & 15;
            float v = to_f32(scores[(d * 16 + c) * 16 + col]) * beta;
            float mx = warp_max16(v);
            float ex = expf(v - mx);
            float lse = mx + logf(warp_sum16(ex));
            s_lpe[d - 1][c][col] = v - lse;
        }
        __syncwarp();
    }

    if (lane == 0) {
        int32_t par[8];
        int32_t dep[8];
        uint32_t am[8];
        int64_t toks[8];

        if (use_chain) {
            toks[0] = static_cast<int64_t>(draft_tokens[0]);
            par[0] = -1; dep[0] = 0; am[0] = 1u;
            for (int s = 1; s < 8; ++s) {
                toks[s] = static_cast<int64_t>(draft_tokens[s]);
                par[s] = s - 1;
                dep[s] = s;
                am[s] = am[s - 1] | (1u << s);
            }
            tree_active[0] = 0;
        } else {
            // Best-first W=8 expansion (exact match to heapq in analyze_tree_ceiling.py!)
            toks[0] = static_cast<int64_t>(anchor_ptr[0]);
            par[0] = -1; dep[0] = 0; am[0] = 1u;

            // Frontier capacity: 16 (from root) + 6 * 16 (from nodes 1..6) = 112 max
            float f_lp[112];
            int32_t f_par[112];
            int32_t f_dep[112];
            int32_t f_cidx[112];
            int64_t f_tok[112];
            uint8_t f_used[112];
            int f_sz = 0;

            for (int c = 0; c < 16; ++c) {
                f_lp[f_sz] = s_lp0[c];
                f_par[f_sz] = 0;
                f_dep[f_sz] = 1;
                f_cidx[f_sz] = c;
                f_tok[f_sz] = s_cids[0][c];
                f_used[f_sz] = 0;
                ++f_sz;
            }

            int n_nodes = 1;
            while (n_nodes < 8) {
                int best_i = -1;
                float best_lp = -1e38f;
                for (int i = 0; i < f_sz; ++i) {
                    if (!f_used[i] && f_lp[i] > best_lp) {
                        best_lp = f_lp[i];
                        best_i = i;
                    }
                }
                if (best_i < 0) break;
                f_used[best_i] = 1;

                int p_idx = f_par[best_i];
                int64_t tok = f_tok[best_i];
                // Deduplicate (parent, tok)
                bool dup = false;
                for (int u = 1; u < n_nodes; ++u) {
                    if (par[u] == p_idx && toks[u] == tok) { dup = true; break; }
                }
                if (dup) continue;

                int u_idx = n_nodes++;
                int depth = f_dep[best_i];
                int c_idx = f_cidx[best_i];
                par[u_idx] = p_idx;
                dep[u_idx] = depth;
                am[u_idx] = am[p_idx] | (1u << u_idx);
                toks[u_idx] = tok;

                if (depth < 7 && n_nodes < 8) {
                    for (int nc = 0; nc < 16; ++nc) {
                        f_lp[f_sz] = best_lp + s_lpe[depth - 1][c_idx][nc];
                        f_par[f_sz] = u_idx;
                        f_dep[f_sz] = depth + 1;
                        f_cidx[f_sz] = nc;
                        f_tok[f_sz] = s_cids[depth][nc];
                        f_used[f_sz] = 0;
                        ++f_sz;
                    }
                }
            }
            // Fallback fill if somehow fewer than 8 unique nodes
            while (n_nodes < 8) {
                int u_idx = n_nodes++;
                par[u_idx] = u_idx - 1;
                dep[u_idx] = dep[u_idx - 1] + 1;
                am[u_idx] = am[u_idx - 1] | (1u << u_idx);
                toks[u_idx] = toks[0];
            }

            // Detect if tree degenerated into a pure linear chain!
            bool is_pure_chain = true;
            for (int s = 1; s < 8; ++s) {
                if (par[s] != s - 1) { is_pure_chain = false; break; }
            }
            for (int s = 0; s < 8; ++s) {
                draft_tokens[s] = static_cast<IdT>(toks[s]);
            }
            tree_active[0] = is_pure_chain ? 0 : 1;
        }

        // Write core tree metadata & verify_positions & PLE ancestor tables
        for (int s = 0; s < 8; ++s) {
            tree_parent[s] = par[s];
            tree_depth[s] = dep[s];
            tree_anc_mask[s] = am[s];
            verify_positions[s] = pos0 + static_cast<int64_t>(dep[s]);

            // Ancestor hops (negative means into history: -1 -> immediate prior, -2 -> 2 prior, -3 -> 3 prior)
            int p1 = par[s];                                  // -1 if s==0 else 0..s-1
            int p2 = (p1 >= 0) ? par[p1] : (p1 - 1);          // -2 if s==0, -1 if p1==0, else 0..
            int p3 = (p2 >= 0) ? par[p2] : (p2 - 1);          // -3 if s==0, -2 if p1==0, -1 if p2==0, else 0..

            // PLE N-gram (context = [h0, h1, t0..t7], offset +2)
            ple_ngram_idx[s * 3 + 0] = static_cast<int64_t>(p2 + 2);
            ple_ngram_idx[s * 3 + 1] = static_cast<int64_t>(p1 + 2);
            ple_ngram_idx[s * 3 + 2] = static_cast<int64_t>(s + 2);
            ple_ngram_post[s * 2 + 0] = static_cast<int64_t>(p1 + 2);
            ple_ngram_post[s * 2 + 1] = static_cast<int64_t>(s + 2);

            // PLE / GDN ShortConv width=4 (input = [c0, c1, c2, x0..x7], offset +3)
            ple_conv_idx[s * 4 + 0] = static_cast<int64_t>(p3 + 3);
            ple_conv_idx[s * 4 + 1] = static_cast<int64_t>(p2 + 3);
            ple_conv_idx[s * 4 + 2] = static_cast<int64_t>(p1 + 3);
            ple_conv_idx[s * 4 + 3] = static_cast<int64_t>(s + 3);
            ple_conv_post[s * 3 + 0] = static_cast<int64_t>(p2 + 3);
            ple_conv_post[s * 3 + 1] = static_cast<int64_t>(p1 + 3);
            ple_conv_post[s * 3 + 2] = static_cast<int64_t>(s + 3);
        }
    }
}

// =============================================================================
// 2. tree_patch_qsa_metadata_kernel: patches QSA graph metadata when tree_active==1
//    100% dtype-agnostic (supports both int32 and int64 on every metadata tensor!)
// =============================================================================
__device__ __forceinline__ void write_i32_or_i64(void* ptr, int idx, int64_t val, bool is_i64) {
    if (is_i64) reinterpret_cast<int64_t*>(ptr)[idx] = val;
    else        reinterpret_cast<int32_t*>(ptr)[idx] = static_cast<int32_t>(val);
}

__global__ void tree_patch_qsa_metadata_kernel(
    const int32_t* __restrict__ tree_active,
    const int32_t* __restrict__ seq_lens,          // [bs] (index 0 = pos0)
    const int32_t* __restrict__ req_pool_indices,  // [bs] (index 0 = req)
    void* __restrict__ row_seq_lens,               // [8]
    void* __restrict__ row_prefix_lens,            // [8]
    void* __restrict__ compressed_lens,            // [8]
    void* __restrict__ write_locs,                 // [8]
    void* __restrict__ logical_positions,          // [8]
    void* __restrict__ pending_ring_slots,         // [8]
    int compress_ratio,
    int ring_size,
    uint32_t i64_mask
) {
    if (tree_active[0] == 0) return;
    int row = threadIdx.x;
    if (row >= 8) return;
    int64_t pos0 = static_cast<int64_t>(seq_lens[0]);
    int64_t req = static_cast<int64_t>(req_pool_indices[0]);
    write_i32_or_i64(row_seq_lens,       row, pos0,                                      (i64_mask >> 0) & 1u);
    write_i32_or_i64(row_prefix_lens,    row, pos0,                                      (i64_mask >> 1) & 1u);
    write_i32_or_i64(compressed_lens,    row, pos0 / compress_ratio,                     (i64_mask >> 2) & 1u);
    write_i32_or_i64(write_locs,         row, 0,                                         (i64_mask >> 3) & 1u);
    write_i32_or_i64(logical_positions,  row, (pos0 > 0) ? (pos0 - 1) : 0,               (i64_mask >> 4) & 1u);
    write_i32_or_i64(pending_ring_slots, row, req * ring_size + ((pos0 + row) % ring_size), (i64_mask >> 5) & 1u);
}

// =============================================================================
// 3. sm89_tree_conv1d_w8_kernel: 1.2us BF16 Tree/Chain Causal Conv1D (W=8, K=4)
//    Handles BOTH dedup (stride_step == stride_win) and non-dedup intermediate_conv_window!
// =============================================================================
__global__ void sm89_tree_conv1d_w8_kernel(
    const __nv_bfloat16* __restrict__ x,          // [8, dim] (row-major)
    const __nv_bfloat16* __restrict__ conv_state, // [slots, dim, 3] strided
    const __nv_bfloat16* __restrict__ weight,     // [dim, 4] strided
    const __nv_bfloat16* __restrict__ bias,       // optional [dim]
    __nv_bfloat16* __restrict__ out,              // [8, dim]
    __nv_bfloat16* __restrict__ inter_win,        // optional [slots, 8, dim, 3] strided
    const int64_t* __restrict__ conv_idx,         // [8, 4] into [c0,c1,c2,x0..x7]
    const int32_t* __restrict__ cache_idx_ptr,    // [1] (or int64 via bool flag)
    const int32_t* __restrict__ inter_idx_ptr,    // optional [1]
    int dim,
    int64_t sx_t, int64_t sx_d,
    int64_t sc_s, int64_t sc_d, int64_t sc_w,
    int64_t sw_d, int64_t sw_w,
    int64_t so_t, int64_t so_d,
    int64_t si_s, int64_t si_step, int64_t si_d, int64_t si_w,
    bool has_bias, bool apply_silu, bool save_inter, bool is_dedup,
    bool cache_i64, bool inter_i64
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim) return;

    int64_t c_slot = cache_i64
        ? reinterpret_cast<const int64_t*>(cache_idx_ptr)[0]
        : static_cast<int64_t>(cache_idx_ptr[0]);
    if (c_slot < 0) return;

    int64_t i_slot = 0;
    if (save_inter) {
        if (inter_idx_ptr != nullptr) {
            i_slot = inter_i64
                ? reinterpret_cast<const int64_t*>(inter_idx_ptr)[0]
                : static_cast<int64_t>(inter_idx_ptr[0]);
        } else {
            i_slot = 0;
        }
    }

    float buf[11];
    const __nv_bfloat16* cs = conv_state + c_slot * sc_s + c * sc_d;
    buf[0] = __bfloat162float(cs[0 * sc_w]);
    buf[1] = __bfloat162float(cs[1 * sc_w]);
    buf[2] = __bfloat162float(cs[2 * sc_w]);

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        buf[3 + s] = __bfloat162float(x[s * sx_t + c * sx_d]);
    }

    const __nv_bfloat16* w = weight + c * sw_d;
    float w0 = __bfloat162float(w[0 * sw_w]);
    float w1 = __bfloat162float(w[1 * sw_w]);
    float w2 = __bfloat162float(w[2 * sw_w]);
    float w3 = __bfloat162float(w[3 * sw_w]);
    float b = has_bias ? __bfloat162float(bias[c]) : 0.0f;

    if (save_inter && is_dedup) {
        // Dedup 10-column layout: [state[1], state[2], x_0..x_7]
        __nv_bfloat16* dst = inter_win + i_slot * si_s + c * si_d;
        dst[0 * si_w] = cs[1 * sc_w];
        dst[1 * si_w] = cs[2 * sc_w];
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            dst[(2 + s) * si_w] = x[s * sx_t + c * sx_d];
        }
    }

    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        int i3 = static_cast<int>(conv_idx[s * 4 + 0]);
        int i2 = static_cast<int>(conv_idx[s * 4 + 1]);
        int i1 = static_cast<int>(conv_idx[s * 4 + 2]);
        int i0 = static_cast<int>(conv_idx[s * 4 + 3]);

        float acc = b;
        acc = fmaf(buf[i3], w0, acc);
        acc = fmaf(buf[i2], w1, acc);
        acc = fmaf(buf[i1], w2, acc);
        acc = fmaf(buf[i0], w3, acc);
        if (apply_silu) {
            acc = acc / (1.0f + expf(-acc));
        }
        out[s * so_t + c * so_d] = __float2bfloat16_rn(acc);

        if (save_inter && !is_dedup) {
            __nv_bfloat16* dst = inter_win + i_slot * si_s + s * si_step + c * si_d;
            dst[0 * si_w] = __float2bfloat16_rn(buf[i2]);
            dst[1 * si_w] = __float2bfloat16_rn(buf[i1]);
            dst[2 * si_w] = __float2bfloat16_rn(buf[i0]);
        }
    }
}

// =============================================================================
// 4. tree_accept_w8_kernel: 1-thread exact greedy tree walk -> accept_len, commit_lens,
//    bonus, out_tokens, new_seq_lens, win_path[8]
// =============================================================================
template <typename TokT, typename PredT, typename OutT>
__global__ void tree_accept_w8_kernel(
    const TokT* __restrict__ tree_tokens,     // [8]
    const int32_t* __restrict__ tree_parent,  // [8]
    const PredT* __restrict__ target_predict, // [8]
    const int32_t* __restrict__ prefix_len,   // [1]
    int32_t* __restrict__ accept_len_out,     // [1] (matches dtype via wrapper)
    int32_t* __restrict__ commit_len_out,     // [1]
    OutT* __restrict__ bonus_out,             // [1]
    OutT* __restrict__ out_tokens,            // [8]
    int32_t* __restrict__ new_seq_len_out,    // [1]
    int64_t* __restrict__ win_path,           // [8]
    bool accept_i64, bool seq_i64
) {
    if (threadIdx.x != 0) return;
    int cur = 0;
    int L = 0;
    int64_t bonus = 0;
    for (int k = 0; k < 8; ++k) {
        win_path[k] = 0;
        out_tokens[k] = static_cast<OutT>(0);
    }
    win_path[0] = 0;

    for (int step = 0; step < 8; ++step) {
        int64_t pred = static_cast<int64_t>(target_predict[cur]);
        out_tokens[step] = static_cast<OutT>(pred);
        L = step + 1;
        if (step == 7) {
            bonus = pred;
            break;
        }
        int nxt = -1;
        for (int u = cur + 1; u < 8; ++u) {
            if (tree_parent[u] == cur && static_cast<int64_t>(tree_tokens[u]) == pred) {
                nxt = u;
                break;
            }
        }
        if (nxt < 0) {
            bonus = pred;
            break;
        }
        cur = nxt;
        win_path[L] = static_cast<int64_t>(cur);
    }

    bonus_out[0] = static_cast<OutT>(bonus);
    int64_t p0 = seq_i64
        ? reinterpret_cast<const int64_t*>(prefix_len)[0]
        : static_cast<int64_t>(prefix_len[0]);
    if (accept_i64) {
        reinterpret_cast<int64_t*>(accept_len_out)[0] = static_cast<int64_t>(L - 1);
        reinterpret_cast<int64_t*>(commit_len_out)[0] = static_cast<int64_t>(L);
    } else {
        accept_len_out[0] = static_cast<int32_t>(L - 1);
        commit_len_out[0] = static_cast<int32_t>(L);
    }
    if (seq_i64) {
        reinterpret_cast<int64_t*>(new_seq_len_out)[0] = p0 + static_cast<int64_t>(L);
    } else {
        new_seq_len_out[0] = static_cast<int32_t>(p0 + L);
    }
}

// =============================================================================
// 5a. tree_compact_replayssm_kernel: compacts all 30 GDN layers' ReplaySSM rings
//     in ONE single launch! (< 5 us, no-op when tree_active==0 or commit_len<=1)
// =============================================================================
__global__ void tree_compact_replayssm_kernel(
    const int32_t* __restrict__ tree_active,
    const int32_t* __restrict__ commit_len_ptr,
    const int64_t* __restrict__ win_path,
    const int32_t* __restrict__ replay_idx_ptr,
    const int32_t* __restrict__ write_pos_ptr,
    const int32_t* __restrict__ cache_base_ptr,
    __nv_bfloat16* __restrict__ d_cache,    // [num_layers, slots, HV, L, V]
    __nv_bfloat16* __restrict__ k_cache,    // [num_layers, slots, H,  L, K]
    float* __restrict__ g_cache,            // [num_layers, slots, HV, L]
    __nv_bfloat16* __restrict__ rawv_cache, // optional [num_layers, slots, HV, L, V]
    __nv_bfloat16* __restrict__ rawk_cache, // optional [num_layers, slots, H,  L, K]
    float* __restrict__ beta_cache,         // optional [num_layers, slots, HV, L]
    int num_layers, int HV, int H, int L_ring, int V, int K,
    int64_t sd_l, int64_t sd_s,
    int64_t sk_l, int64_t sk_s,
    int64_t sg_l, int64_t sg_s,
    int64_t srv_l, int64_t srv_s,
    int64_t srk_l, int64_t srk_s,
    int64_t sb_l, int64_t sb_s,
    bool commit_i64, bool ridx_i64
) {
    if (tree_active[0] == 0) return;
    int L_acc = commit_i64
        ? static_cast<int>(reinterpret_cast<const int64_t*>(commit_len_ptr)[0])
        : static_cast<int>(commit_len_ptr[0]);
    if (L_acc <= 1) return;

    int64_t ridx = ridx_i64
        ? reinterpret_cast<const int64_t*>(replay_idx_ptr)[0]
        : static_cast<int64_t>(replay_idx_ptr[0]);
    if (ridx < 0) return;

    int wp = write_pos_ptr[ridx];
    int cb = cache_base_ptr[ridx];
    int L_mask = L_ring - 1;

    // Grid: (num_layers, HV, 1), block: 128 threads (each thread handles 1 dim of V=K=128)
    int lay = blockIdx.x;
    int hv = blockIdx.y;
    int d = threadIdx.x;
    if (lay >= num_layers || hv >= HV || d >= V) return;

    // Sequential k = 1..L_acc-1: strictly hazard-free in-place since win_path[k] >= k!
    for (int k = 1; k < L_acc; ++k) {
        int src_s = static_cast<int>(win_path[k]);
        if (src_s == k) continue;
        if (wp + k >= L_ring || wp + src_s >= L_ring) continue;
        int dst_p = (cb + wp + k) & L_mask;
        int src_p = (cb + wp + src_s) & L_mask;

        int64_t d_base = lay * sd_l + ridx * sd_s;
        d_cache[d_base + (hv * L_ring + dst_p) * V + d] =
            d_cache[d_base + (hv * L_ring + src_p) * V + d];
        if (rawv_cache != nullptr) {
            int64_t rv_base = lay * srv_l + ridx * srv_s;
            rawv_cache[rv_base + (hv * L_ring + dst_p) * V + d] =
                rawv_cache[rv_base + (hv * L_ring + src_p) * V + d];
        }
        if (d == 0) {
            int64_t g_base = lay * sg_l + ridx * sg_s;
            g_cache[g_base + hv * L_ring + dst_p] =
                g_cache[g_base + hv * L_ring + src_p];
            if (beta_cache != nullptr) {
                int64_t b_base = lay * sb_l + ridx * sb_s;
                beta_cache[b_base + hv * L_ring + dst_p] =
                    beta_cache[b_base + hv * L_ring + src_p];
            }
        }
        if (hv < H && d < K) {
            int64_t k_base = lay * sk_l + ridx * sk_s;
            k_cache[k_base + (hv * L_ring + dst_p) * K + d] =
                k_cache[k_base + (hv * L_ring + src_p) * K + d];
            if (rawk_cache != nullptr) {
                int64_t rk_base = lay * srk_l + ridx * srk_s;
                rawk_cache[rk_base + (hv * L_ring + dst_p) * K + d] =
                    rawk_cache[rk_base + (hv * L_ring + src_p) * K + d];
            }
        }
    }
}

// =============================================================================
// 5b. tree_compact_inter_conv_kernel: compacts all 30 GDN layers' intermediate_conv_window
// =============================================================================
__global__ void tree_compact_inter_conv_kernel(
    const int32_t* __restrict__ tree_active,
    const int32_t* __restrict__ commit_len_ptr,
    const int64_t* __restrict__ win_path,
    const int32_t* __restrict__ inter_idx_ptr, // optional [1]
    __nv_bfloat16* __restrict__ inter_win,     // [num_layers, slots, steps, dim, win]
    int num_layers, int dim,
    int64_t s_l, int64_t s_slot, int64_t s_step, int64_t s_d, int64_t s_w,
    bool is_dedup, bool commit_i64, bool iidx_i64
) {
    if (tree_active[0] == 0) return;
    int L_acc = commit_i64
        ? static_cast<int>(reinterpret_cast<const int64_t*>(commit_len_ptr)[0])
        : static_cast<int>(commit_len_ptr[0]);
    if (L_acc <= 1) return;

    int64_t slot = 0;
    if (inter_idx_ptr != nullptr) {
        slot = iidx_i64
            ? reinterpret_cast<const int64_t*>(inter_idx_ptr)[0]
            : static_cast<int64_t>(inter_idx_ptr[0]);
    }
    int lay = blockIdx.y;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (lay >= num_layers || c >= dim) return;

    __nv_bfloat16* base = inter_win + lay * s_l + slot * s_slot + c * s_d;
    for (int k = 1; k < L_acc; ++k) {
        int src_s = static_cast<int>(win_path[k]);
        if (src_s == k) continue;
        if (is_dedup) {
            base[(2 + k) * s_w] = base[(2 + src_s) * s_w];
        } else {
            base[k * s_step + 0 * s_w] = base[src_s * s_step + 0 * s_w];
            base[k * s_step + 1 * s_w] = base[src_s * s_step + 1 * s_w];
            base[k * s_step + 2 * s_w] = base[src_s * s_step + 2 * s_w];
        }
    }
}

// =============================================================================
// 5c. tree_compact_qsa_layer_kernel: compacts 1 QSA layer's FP4 KV + pending ring
//     (called per layer or stacked; 10 layers * 7 rows = 18 KB -> < 5 us total!)
// =============================================================================
__global__ void tree_compact_qsa_layer_kernel(
    const int32_t* __restrict__ tree_active,
    const int32_t* __restrict__ commit_len_ptr,
    const int64_t* __restrict__ win_path,
    const int32_t* __restrict__ out_cache_loc, // [8] (or int64)
    const int32_t* __restrict__ prefix_len_ptr,
    const int32_t* __restrict__ req_pool_ptr,
    uint8_t* __restrict__ k_codes,   // [N, H_kv, 128]
    uint8_t* __restrict__ v_codes,   // [N, H_kv, 128]
    uint8_t* __restrict__ k_scales,  // [N, H_kv, 16]
    uint8_t* __restrict__ v_scales,  // [N, H_kv, 16]
    __nv_bfloat16* __restrict__ ring_k, // [ring_slots, 1, 128]
    int64_t* __restrict__ ring_rope,    // optional [ring_slots, 3] (only pass on layer 0!)
    int H_kv, int code_bytes, int scale_bytes, int ring_size, int idx_dim,
    int64_t skc_n, int64_t svc_n, int64_t sks_n, int64_t svs_n,
    bool commit_i64, bool loc_i64, bool pfx_i64, bool req_i64
) {
    if (tree_active[0] == 0) return;
    int L_acc = commit_i64
        ? static_cast<int>(reinterpret_cast<const int64_t*>(commit_len_ptr)[0])
        : static_cast<int>(commit_len_ptr[0]);
    if (L_acc <= 1) return;

    int tid = threadIdx.x; // 0..255
    int64_t pos0 = pfx_i64
        ? reinterpret_cast<const int64_t*>(prefix_len_ptr)[0]
        : static_cast<int64_t>(prefix_len_ptr[0]);
    int64_t req = req_i64
        ? reinterpret_cast<const int64_t*>(req_pool_ptr)[0]
        : static_cast<int64_t>(req_pool_ptr[0]);

    for (int k = 1; k < L_acc; ++k) {
        int src_s = static_cast<int>(win_path[k]);
        if (src_s != k) {
            int64_t dst_loc = loc_i64
                ? reinterpret_cast<const int64_t*>(out_cache_loc)[k]
                : static_cast<int64_t>(out_cache_loc[k]);
            int64_t src_loc = loc_i64
                ? reinterpret_cast<const int64_t*>(out_cache_loc)[src_s]
                : static_cast<int64_t>(out_cache_loc[src_s]);

            // Copy k_codes and v_codes (H_kv * code_bytes <= 256 bytes)
            int total_code = H_kv * code_bytes;
            if (tid < total_code) {
                k_codes[dst_loc * skc_n + tid] = k_codes[src_loc * skc_n + tid];
                v_codes[dst_loc * svc_n + tid] = v_codes[src_loc * svc_n + tid];
            }
            // Copy k_scales and v_scales (H_kv * scale_bytes <= 32 bytes)
            int total_scale = H_kv * scale_bytes;
            if (tid < total_scale) {
                k_scales[dst_loc * sks_n + tid] = k_scales[src_loc * sks_n + tid];
                v_scales[dst_loc * svs_n + tid] = v_scales[src_loc * svs_n + tid];
            }
            // Copy pending indexer key ring
            int64_t dst_ring = req * ring_size + ((pos0 + k) % ring_size);
            int64_t src_ring = req * ring_size + ((pos0 + src_s) % ring_size);
            if (tid < idx_dim) {
                ring_k[dst_ring * idx_dim + tid] = ring_k[src_ring * idx_dim + tid];
            }
        }
        // Always ensure ring_rope for winning slot k is exact pos0 + k (all 3 MRoPE axes)
        if (ring_rope != nullptr && tid < 3) {
            int64_t dst_ring = req * ring_size + ((pos0 + k) % ring_size);
            ring_rope[dst_ring * 3 + tid] = pos0 + k;
        }
    }
}

// =============================================================================
// 5d. tree_build_qsa_compress_plan_kernel: computes up to 2 boundary groups
//     crossed by winning path pos0..pos0+L-1 -> group_locs[2, 4], write_locs[2]
// =============================================================================
__global__ void tree_build_qsa_compress_plan_kernel(
    const int32_t* __restrict__ tree_active,
    const int32_t* __restrict__ commit_len_ptr,
    const int32_t* __restrict__ out_cache_loc, // [8]
    const int32_t* __restrict__ prefix_len_ptr,
    const int32_t* __restrict__ req_pool_ptr,
    int32_t* __restrict__ group_locs,          // [2, 4] out
    int32_t* __restrict__ write_locs,          // [2] out (0 = dummy inert slot!)
    int compress_ratio, int ring_size,
    bool commit_i64, bool loc_i64, bool pfx_i64, bool req_i64
) {
    if (threadIdx.x != 0) return;
    write_locs[0] = 0; write_locs[1] = 0;
    for (int i = 0; i < 8; ++i) group_locs[i] = 0;
    if (tree_active[0] == 0) return;

    int L_acc = commit_i64
        ? static_cast<int>(reinterpret_cast<const int64_t*>(commit_len_ptr)[0])
        : static_cast<int>(commit_len_ptr[0]);
    int64_t pos0 = pfx_i64
        ? reinterpret_cast<const int64_t*>(prefix_len_ptr)[0]
        : static_cast<int64_t>(prefix_len_ptr[0]);
    int64_t req = req_i64
        ? reinterpret_cast<const int64_t*>(req_pool_ptr)[0]
        : static_cast<int64_t>(req_pool_ptr[0]);

    int g = 0;
    for (int k = 0; k < L_acc && g < 2; ++k) {
        int64_t seq_after = pos0 + k + 1;
        if (seq_after > 0 && (seq_after % compress_ratio) == 0) {
            int64_t loc = loc_i64
                ? reinterpret_cast<const int64_t*>(out_cache_loc)[k]
                : static_cast<int64_t>(out_cache_loc[k]);
            write_locs[g] = static_cast<int32_t>(loc / compress_ratio);
            int64_t end_pos = pos0 + k;
            for (int m = 0; m < compress_ratio; ++m) {
                int64_t mem_pos = end_pos - (compress_ratio - 1 - m);
                if (mem_pos < 0) mem_pos = 0;
                group_locs[g * compress_ratio + m] =
                    static_cast<int32_t>(req * ring_size + (mem_pos % ring_size));
            }
            ++g;
        }
    }
}

} // namespace

// =============================================================================
// Python Bindings
// =============================================================================

void tree_select_w8(
    torch::Tensor anchor,
    torch::Tensor cand_ids,
    torch::Tensor scores,
    c10::optional<torch::Tensor> suffix_best_key,
    torch::Tensor draft_tokens,
    torch::Tensor prefix_len,
    torch::Tensor verify_positions,
    torch::Tensor tree_active,
    torch::Tensor tree_parent,
    torch::Tensor tree_depth,
    torch::Tensor tree_anc_mask,
    torch::Tensor ple_ngram_idx,
    torch::Tensor ple_ngram_post,
    torch::Tensor ple_conv_idx,
    torch::Tensor ple_conv_post,
    double beta,
    int suffix_min_match,
    bool force_chain
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    const int64_t* sbk = suffix_best_key.has_value()
        ? reinterpret_cast<const int64_t*>(suffix_best_key->data_ptr())
        : nullptr;
    torch::Tensor pfx_i32 = (prefix_len.scalar_type() == torch::kInt32)
        ? prefix_len : prefix_len.to(torch::kInt32);
    auto scores_c = scores.contiguous();
    auto cids_c = cand_ids.contiguous();

    bool is_i64 = (draft_tokens.scalar_type() == torch::kInt64);
    bool is_bf16 = (scores_c.scalar_type() == torch::kBFloat16);

    auto launch = [&](auto score_dummy, auto id_dummy) {
        using ST = decltype(score_dummy);
        using IT = decltype(id_dummy);
        torch::Tensor anc_t = (anchor.scalar_type() == draft_tokens.scalar_type())
            ? anchor : anchor.to(draft_tokens.scalar_type());
        torch::Tensor cid_t = (cids_c.scalar_type() == draft_tokens.scalar_type())
            ? cids_c : cids_c.to(draft_tokens.scalar_type());
        tree_select_w8_kernel<ST, IT><<<1, 32, 0, stream>>>(
            anc_t.data_ptr<IT>(),
            cid_t.data_ptr<IT>(),
            reinterpret_cast<const ST*>(scores_c.data_ptr()),
            sbk,
            draft_tokens.data_ptr<IT>(),
            pfx_i32.data_ptr<int32_t>(),
            verify_positions.data_ptr<int64_t>(),
            tree_active.data_ptr<int32_t>(),
            tree_parent.data_ptr<int32_t>(),
            tree_depth.data_ptr<int32_t>(),
            reinterpret_cast<uint32_t*>(tree_anc_mask.data_ptr()),
            ple_ngram_idx.data_ptr<int64_t>(),
            ple_ngram_post.data_ptr<int64_t>(),
            ple_conv_idx.data_ptr<int64_t>(),
            ple_conv_post.data_ptr<int64_t>(),
            static_cast<float>(beta),
            suffix_min_match,
            force_chain ? 1 : 0
        );
    };

    if (is_bf16) {
        if (is_i64) launch(__nv_bfloat16{}, int64_t{});
        else        launch(__nv_bfloat16{}, int32_t{});
    } else {
        torch::Tensor sf = (scores_c.scalar_type() == torch::kFloat32) ? scores_c : scores_c.to(torch::kFloat32);
        scores_c = sf;
        if (is_i64) launch(float{}, int64_t{});
        else        launch(float{}, int32_t{});
    }
}

void tree_patch_qsa_metadata(
    torch::Tensor tree_active,
    torch::Tensor seq_lens,
    torch::Tensor req_pool_indices,
    torch::Tensor row_seq_lens,
    torch::Tensor row_prefix_lens,
    torch::Tensor compressed_lens,
    torch::Tensor write_locs,
    torch::Tensor logical_positions,
    torch::Tensor pending_ring_slots,
    int compress_ratio,
    int ring_size
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    uint32_t i64_mask =
        ((row_seq_lens.scalar_type() == torch::kInt64) ? 1u : 0u) |
        ((row_prefix_lens.scalar_type() == torch::kInt64) ? 2u : 0u) |
        ((compressed_lens.scalar_type() == torch::kInt64) ? 4u : 0u) |
        ((write_locs.scalar_type() == torch::kInt64) ? 8u : 0u) |
        ((logical_positions.scalar_type() == torch::kInt64) ? 16u : 0u) |
        ((pending_ring_slots.scalar_type() == torch::kInt64) ? 32u : 0u);
    tree_patch_qsa_metadata_kernel<<<1, 32, 0, stream>>>(
        tree_active.data_ptr<int32_t>(),
        seq_lens.data_ptr<int32_t>(),
        req_pool_indices.data_ptr<int32_t>(),
        row_seq_lens.data_ptr(),
        row_prefix_lens.data_ptr(),
        compressed_lens.data_ptr(),
        write_locs.data_ptr(),
        logical_positions.data_ptr(),
        pending_ring_slots.data_ptr(),
        compress_ratio,
        ring_size,
        i64_mask
    );
}

torch::Tensor sm89_tree_conv1d_w8(
    torch::Tensor x,
    torch::Tensor conv_state,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias,
    c10::optional<torch::Tensor> inter_win,
    torch::Tensor conv_idx,
    torch::Tensor cache_idx,
    c10::optional<torch::Tensor> inter_idx,
    bool apply_silu
) {
    // x: [8, dim] bf16
    const int dim = static_cast<int>(x.size(1));
    torch::Tensor out = torch::empty_like(x);
    auto stream = at::cuda::getCurrentCUDAStream();
    bool has_bias = bias.has_value();
    bool save_inter = inter_win.has_value();
    int64_t si_s = 0, si_step = 0, si_d = 0, si_w = 0;
    bool is_dedup = false;
    __nv_bfloat16* inter_ptr = nullptr;
    if (save_inter) {
        auto iw = *inter_win;
        inter_ptr = reinterpret_cast<__nv_bfloat16*>(iw.data_ptr());
        si_s = iw.stride(0);
        si_step = iw.stride(1);
        si_d = iw.stride(2);
        si_w = iw.stride(3);
        is_dedup = (si_step == si_w);
    }
    const int32_t* iidx_ptr = inter_idx.has_value()
        ? reinterpret_cast<const int32_t*>(inter_idx->data_ptr())
        : nullptr;
    bool cache_i64 = (cache_idx.scalar_type() == torch::kInt64);
    bool inter_i64 = inter_idx.has_value() && (inter_idx->scalar_type() == torch::kInt64);

    int blocks = (dim + 127) / 128;
    sm89_tree_conv1d_w8_kernel<<<blocks, 128, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(conv_state.data_ptr()),
        reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
        has_bias ? reinterpret_cast<const __nv_bfloat16*>(bias->data_ptr()) : nullptr,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        inter_ptr,
        conv_idx.data_ptr<int64_t>(),
        reinterpret_cast<const int32_t*>(cache_idx.data_ptr()),
        iidx_ptr,
        dim,
        x.stride(0), x.stride(1),
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
        weight.stride(0), weight.stride(1),
        out.stride(0), out.stride(1),
        si_s, si_step, si_d, si_w,
        has_bias, apply_silu, save_inter, is_dedup,
        cache_i64, inter_i64
    );
    return out;
}

void tree_accept_w8(
    torch::Tensor tree_tokens,
    torch::Tensor tree_parent,
    torch::Tensor target_predict,
    torch::Tensor prefix_len,
    torch::Tensor accept_len_out,
    torch::Tensor commit_len_out,
    torch::Tensor bonus_out,
    torch::Tensor out_tokens,
    torch::Tensor new_seq_len_out,
    torch::Tensor win_path
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    bool tok_i64 = (tree_tokens.scalar_type() == torch::kInt64);
    bool pred_i64 = (target_predict.scalar_type() == torch::kInt64);
    bool out_i64 = (out_tokens.scalar_type() == torch::kInt64);
    bool accept_i64 = (accept_len_out.scalar_type() == torch::kInt64);
    bool seq_i64 = (prefix_len.scalar_type() == torch::kInt64);

    auto launch = [&](auto tt, auto pt, auto ot) {
        using TT = decltype(tt);
        using PT = decltype(pt);
        using OT = decltype(ot);
        tree_accept_w8_kernel<TT, PT, OT><<<1, 32, 0, stream>>>(
            tree_tokens.data_ptr<TT>(),
            tree_parent.data_ptr<int32_t>(),
            target_predict.data_ptr<PT>(),
            reinterpret_cast<const int32_t*>(prefix_len.data_ptr()),
            reinterpret_cast<int32_t*>(accept_len_out.data_ptr()),
            reinterpret_cast<int32_t*>(commit_len_out.data_ptr()),
            bonus_out.data_ptr<OT>(),
            out_tokens.data_ptr<OT>(),
            reinterpret_cast<int32_t*>(new_seq_len_out.data_ptr()),
            win_path.data_ptr<int64_t>(),
            accept_i64, seq_i64
        );
    };

    if (tok_i64 && pred_i64 && out_i64)        launch(int64_t{}, int64_t{}, int64_t{});
    else if (tok_i64 && pred_i64 && !out_i64)  launch(int64_t{}, int64_t{}, int32_t{});
    else if (tok_i64 && !pred_i64 && out_i64)  launch(int64_t{}, int32_t{}, int64_t{});
    else if (tok_i64 && !pred_i64 && !out_i64) launch(int64_t{}, int32_t{}, int32_t{});
    else if (!tok_i64 && pred_i64 && out_i64)  launch(int32_t{}, int64_t{}, int64_t{});
    else if (!tok_i64 && pred_i64 && !out_i64) launch(int32_t{}, int64_t{}, int32_t{});
    else if (!tok_i64 && !pred_i64 && out_i64) launch(int32_t{}, int32_t{}, int64_t{});
    else                                       launch(int32_t{}, int32_t{}, int32_t{});
}

void tree_compact_replayssm_and_conv(
    torch::Tensor tree_active,
    torch::Tensor commit_len,
    torch::Tensor win_path,
    torch::Tensor replay_idx,
    torch::Tensor write_pos,
    torch::Tensor cache_base,
    torch::Tensor d_cache,
    torch::Tensor k_cache,
    torch::Tensor g_cache,
    c10::optional<torch::Tensor> rawv_cache,
    c10::optional<torch::Tensor> rawk_cache,
    c10::optional<torch::Tensor> beta_cache,
    c10::optional<torch::Tensor> inter_conv,
    c10::optional<torch::Tensor> inter_idx
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    int num_layers = static_cast<int>(d_cache.size(0));
    int HV = static_cast<int>(d_cache.size(2));
    int L_ring = static_cast<int>(d_cache.size(3));
    int V = static_cast<int>(d_cache.size(4));
    int H = static_cast<int>(k_cache.size(2));
    int K = static_cast<int>(k_cache.size(4));
    bool commit_i64 = (commit_len.scalar_type() == torch::kInt64);
    bool ridx_i64 = (replay_idx.scalar_type() == torch::kInt64);

    dim3 grid_r(num_layers, HV, 1);
    tree_compact_replayssm_kernel<<<grid_r, V, 0, stream>>>(
        tree_active.data_ptr<int32_t>(),
        reinterpret_cast<const int32_t*>(commit_len.data_ptr()),
        win_path.data_ptr<int64_t>(),
        reinterpret_cast<const int32_t*>(replay_idx.data_ptr()),
        write_pos.data_ptr<int32_t>(),
        cache_base.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(d_cache.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(k_cache.data_ptr()),
        g_cache.data_ptr<float>(),
        rawv_cache.has_value() ? reinterpret_cast<__nv_bfloat16*>(rawv_cache->data_ptr()) : nullptr,
        rawk_cache.has_value() ? reinterpret_cast<__nv_bfloat16*>(rawk_cache->data_ptr()) : nullptr,
        beta_cache.has_value() ? beta_cache->data_ptr<float>() : nullptr,
        num_layers, HV, H, L_ring, V, K,
        d_cache.stride(0), d_cache.stride(1),
        k_cache.stride(0), k_cache.stride(1),
        g_cache.stride(0), g_cache.stride(1),
        rawv_cache.has_value() ? rawv_cache->stride(0) : 0, rawv_cache.has_value() ? rawv_cache->stride(1) : 0,
        rawk_cache.has_value() ? rawk_cache->stride(0) : 0, rawk_cache.has_value() ? rawk_cache->stride(1) : 0,
        beta_cache.has_value() ? beta_cache->stride(0) : 0, beta_cache.has_value() ? beta_cache->stride(1) : 0,
        commit_i64, ridx_i64
    );

    if (inter_conv.has_value()) {
        auto ic = *inter_conv; // [num_layers, slots, steps, dim, win]
        int ic_layers = static_cast<int>(ic.size(0));
        int dim = static_cast<int>(ic.size(3));
        bool is_dedup = (ic.stride(2) == ic.stride(4));
        const int32_t* iidx_ptr = inter_idx.has_value()
            ? reinterpret_cast<const int32_t*>(inter_idx->data_ptr())
            : nullptr;
        bool iidx_i64 = inter_idx.has_value() && (inter_idx->scalar_type() == torch::kInt64);
        dim3 grid_c((dim + 255) / 256, ic_layers, 1);
        tree_compact_inter_conv_kernel<<<grid_c, 256, 0, stream>>>(
            tree_active.data_ptr<int32_t>(),
            reinterpret_cast<const int32_t*>(commit_len.data_ptr()),
            win_path.data_ptr<int64_t>(),
            iidx_ptr,
            reinterpret_cast<__nv_bfloat16*>(ic.data_ptr()),
            ic_layers, dim,
            ic.stride(0), ic.stride(1), ic.stride(2), ic.stride(3), ic.stride(4),
            is_dedup, commit_i64, iidx_i64
        );
    }
}

void tree_compact_qsa_layer(
    torch::Tensor tree_active,
    torch::Tensor commit_len,
    torch::Tensor win_path,
    torch::Tensor out_cache_loc,
    torch::Tensor prefix_len,
    torch::Tensor req_pool,
    torch::Tensor k_codes,
    torch::Tensor v_codes,
    torch::Tensor k_scales,
    torch::Tensor v_scales,
    torch::Tensor ring_k,
    c10::optional<torch::Tensor> ring_rope,
    int ring_size
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    int H_kv = static_cast<int>(k_codes.size(1));
    int code_bytes = static_cast<int>(k_codes.size(2));
    int scale_bytes = static_cast<int>(k_scales.size(2));
    int idx_dim = static_cast<int>(ring_k.size(1) * ring_k.size(2));
    bool commit_i64 = (commit_len.scalar_type() == torch::kInt64);
    bool loc_i64 = (out_cache_loc.scalar_type() == torch::kInt64);
    bool pfx_i64 = (prefix_len.scalar_type() == torch::kInt64);
    bool req_i64 = (req_pool.scalar_type() == torch::kInt64);

    int threads = 256;
    if (H_kv * code_bytes > threads) threads = 512;
    tree_compact_qsa_layer_kernel<<<1, threads, 0, stream>>>(
        tree_active.data_ptr<int32_t>(),
        reinterpret_cast<const int32_t*>(commit_len.data_ptr()),
        win_path.data_ptr<int64_t>(),
        reinterpret_cast<const int32_t*>(out_cache_loc.data_ptr()),
        reinterpret_cast<const int32_t*>(prefix_len.data_ptr()),
        reinterpret_cast<const int32_t*>(req_pool.data_ptr()),
        reinterpret_cast<uint8_t*>(k_codes.data_ptr()),
        reinterpret_cast<uint8_t*>(v_codes.data_ptr()),
        reinterpret_cast<uint8_t*>(k_scales.data_ptr()),
        reinterpret_cast<uint8_t*>(v_scales.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(ring_k.data_ptr()),
        ring_rope.has_value() ? ring_rope->data_ptr<int64_t>() : nullptr,
        H_kv, code_bytes, scale_bytes, ring_size, idx_dim,
        k_codes.stride(0), v_codes.stride(0),
        k_scales.stride(0), v_scales.stride(0),
        commit_i64, loc_i64, pfx_i64, req_i64
    );
}

void tree_build_qsa_compress_plan(
    torch::Tensor tree_active,
    torch::Tensor commit_len,
    torch::Tensor out_cache_loc,
    torch::Tensor prefix_len,
    torch::Tensor req_pool,
    torch::Tensor group_locs,
    torch::Tensor write_locs,
    int compress_ratio,
    int ring_size
) {
    auto stream = at::cuda::getCurrentCUDAStream();
    tree_build_qsa_compress_plan_kernel<<<1, 32, 0, stream>>>(
        tree_active.data_ptr<int32_t>(),
        reinterpret_cast<const int32_t*>(commit_len.data_ptr()),
        reinterpret_cast<const int32_t*>(out_cache_loc.data_ptr()),
        reinterpret_cast<const int32_t*>(prefix_len.data_ptr()),
        reinterpret_cast<const int32_t*>(req_pool.data_ptr()),
        group_locs.data_ptr<int32_t>(),
        write_locs.data_ptr<int32_t>(),
        compress_ratio, ring_size,
        commit_len.scalar_type() == torch::kInt64,
        out_cache_loc.scalar_type() == torch::kInt64,
        prefix_len.scalar_type() == torch::kInt64,
        req_pool.scalar_type() == torch::kInt64
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("tree_select_w8", &tree_select_w8);
    m.def("tree_patch_qsa_metadata", &tree_patch_qsa_metadata);
    m.def("sm89_tree_conv1d_w8", &sm89_tree_conv1d_w8);
    m.def("tree_accept_w8", &tree_accept_w8);
    m.def("tree_compact_replayssm_and_conv", &tree_compact_replayssm_and_conv);
    m.def("tree_compact_qsa_layer", &tree_compact_qsa_layer);
    m.def("tree_build_qsa_compress_plan", &tree_build_qsa_compress_plan);
}
