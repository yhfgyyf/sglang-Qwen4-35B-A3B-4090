"""DMTP-4 Sparse Top-K Speculative Acceptance & Recovery Sampling (Triton).

Eliminates the 254 MB dense target_probs [B, 8, 248320] and 222 MB dense
draft_probs [B, 7, 248320] scatter/scan on daily top_k <= 32 requests.

Mathematical proof of exactness:
  For any token v outside Target's Top-K support T_j, p_j(v) == 0, hence
    max(residual_scale * p_j(v) - q_j(v), 0) == 0.
  Therefore BOTH the acceptance probability ratios p_j(c)/q_j(c) AND the
  recovery residual distribution max(s * p_j(v) - q_j(v), 0) live strictly
  on the K <= 32 target support indices T_j!

Supports both standard chain speculative sampling (block_verification=False)
and Sun et al. 2024 block verification (block_verification=True), matching
sglang.kernels.ops.speculative.reject_sampling bit-for-bit on identical draws.
"""

from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _sparse_topk_accept_kernel(
    Candidates,         # [B, NUM_SLOTS] int64
    TargetProbs,        # [B, NUM_SLOTS, K] float32
    TargetIds,          # [B, NUM_SLOTS, K] int64
    DraftIds,           # [B, NUM_SLOTS - 1, D] int64
    DraftProbs,         # [B, NUM_SLOTS - 1, D] float32
    Uniforms,           # [B, NUM_SLOTS - 1] float32
    UniformFinal,       # [B] float32
    OutAcceptLen,       # [B] int32
    OutBonus,           # [B] int64
    # Strides
    s_cand_b, s_cand_s,
    s_tp_b, s_tp_s, s_tp_k,
    s_ti_b, s_ti_s, s_ti_k,
    s_di_b, s_di_s, s_di_d,
    s_dp_b, s_dp_s, s_dp_d,
    s_uni_b, s_uni_s,
    # Dims
    K: tl.constexpr,
    D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    NUM_SLOTS: tl.constexpr,
    BLOCK_VERIFICATION: tl.constexpr,
):
    pid = tl.program_id(0)
    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs < K
    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    num_accept = 0
    residual_scale = 1.0
    norm_sum = -1.0

    if BLOCK_VERIFICATION:
        log_prefix = 0.0
        prefix_probs = ()
        for step in tl.static_range(1, NUM_SLOTS):
            tok = tl.load(Candidates + pid * s_cand_b + step * s_cand_s)
            t_ids = tl.load(
                TargetIds + pid * s_ti_b + (step - 1) * s_ti_s + k_offs * s_ti_k,
                mask=k_mask, other=-1,
            )
            t_p = tl.load(
                TargetProbs + pid * s_tp_b + (step - 1) * s_tp_s + k_offs * s_tp_k,
                mask=k_mask, other=0.0,
            )
            p = tl.sum(tl.where((t_ids == tok) & k_mask, t_p, 0.0))

            d_ids = tl.load(
                DraftIds + pid * s_di_b + (step - 1) * s_di_s + d_offs * s_di_d,
                mask=d_mask, other=-1,
            )
            d_q = tl.load(
                DraftProbs + pid * s_dp_b + (step - 1) * s_dp_s + d_offs * s_dp_d,
                mask=d_mask, other=0.0,
            )
            q = tl.sum(tl.where((d_ids == tok) & d_mask, d_q, 0.0))

            valid_prob = (q > 0.0) & (q <= 1.0) & (p >= 0.0) & (p <= 1.0)
            p = tl.where(valid_prob, p, 0.0)
            q = tl.where(valid_prob, q, 1.0)
            log_prefix = tl.minimum(log_prefix + tl.log(p) - tl.log(q), 0.0)
            prefix_prob = tl.exp(log_prefix)
            prefix_probs += (prefix_prob,)

        for step in tl.static_range(NUM_SLOTS - 1, 0, -1):
            if num_accept == 0:
                prefix_prob = prefix_probs[step - 1]
                coin = tl.load(Uniforms + pid * s_uni_b + (step - 1) * s_uni_s)
                if coin < prefix_prob:
                    passes = True
                    residual_mass = -1.0
                    if (step < NUM_SLOTS - 1) & (prefix_prob > 0.0) & (prefix_prob < 1.0):
                        t_ids = tl.load(
                            TargetIds + pid * s_ti_b + step * s_ti_s + k_offs * s_ti_k,
                            mask=k_mask, other=-1,
                        )
                        t_p = tl.load(
                            TargetProbs + pid * s_tp_b + step * s_tp_s + k_offs * s_tp_k,
                            mask=k_mask, other=0.0,
                        )
                        d_ids = tl.load(
                            DraftIds + pid * s_di_b + step * s_di_s + d_offs * s_di_d,
                            mask=d_mask, other=-1,
                        )
                        d_q = tl.load(
                            DraftProbs + pid * s_dp_b + step * s_dp_s + d_offs * s_dp_d,
                            mask=d_mask, other=0.0,
                        )
                        q_match = tl.sum(
                            tl.where(
                                (t_ids[:, None] == d_ids[None, :]) & k_mask[:, None] & d_mask[None, :],
                                d_q[None, :],
                                0.0,
                            ),
                            axis=1,
                        )
                        q_match = tl.where((q_match >= 0.0) & (q_match <= 1.0), q_match, 0.0)
                        residual_mass = tl.sum(
                            tl.where(k_mask, tl.maximum(prefix_prob * t_p - q_match, 0.0), 0.0)
                        )
                        passes = coin * (residual_mass + (1.0 - prefix_prob)) < residual_mass
                    if passes:
                        num_accept = step
                        residual_scale = prefix_prob
                        norm_sum = residual_mass
        cur_prob_row = num_accept
    else:
        cur_prob_row = 0
        continue_verifying = 1
        for step in tl.static_range(1, NUM_SLOTS):
            if continue_verifying == 1:
                tok = tl.load(Candidates + pid * s_cand_b + step * s_cand_s)
                t_ids = tl.load(
                    TargetIds + pid * s_ti_b + (step - 1) * s_ti_s + k_offs * s_ti_k,
                    mask=k_mask, other=-1,
                )
                t_p = tl.load(
                    TargetProbs + pid * s_tp_b + (step - 1) * s_tp_s + k_offs * s_tp_k,
                    mask=k_mask, other=0.0,
                )
                p = tl.sum(tl.where((t_ids == tok) & k_mask, t_p, 0.0))

                d_ids = tl.load(
                    DraftIds + pid * s_di_b + (step - 1) * s_di_s + d_offs * s_di_d,
                    mask=d_mask, other=-1,
                )
                d_q = tl.load(
                    DraftProbs + pid * s_dp_b + (step - 1) * s_dp_s + d_offs * s_dp_d,
                    mask=d_mask, other=0.0,
                )
                q = tl.sum(tl.where((d_ids == tok) & d_mask, d_q, 0.0))

                coin = tl.load(Uniforms + pid * s_uni_b + (step - 1) * s_uni_s)
                q_is_prob = (q > 0.0) & (q <= 1.0)
                if q_is_prob & (coin * q < p):
                    num_accept += 1
                    cur_prob_row = step
                else:
                    continue_verifying = 0

    tl.store(OutAcceptLen + pid, num_accept)

    # Final / recovery sampling strictly on Target Top-K support at cur_prob_row!
    all_drafts_accepted = num_accept == (NUM_SLOTS - 1)
    coin_final = tl.load(UniformFinal + pid)

    t_ids = tl.load(
        TargetIds + pid * s_ti_b + cur_prob_row * s_ti_s + k_offs * s_ti_k,
        mask=k_mask, other=0,
    )
    t_p = tl.load(
        TargetProbs + pid * s_tp_b + cur_prob_row * s_tp_s + k_offs * s_tp_k,
        mask=k_mask, other=0.0,
    )
    if all_drafts_accepted:
        val = tl.where(k_mask, t_p, 0.0)
    else:
        safe_row = tl.minimum(cur_prob_row, NUM_SLOTS - 2)
        d_ids = tl.load(
            DraftIds + pid * s_di_b + safe_row * s_di_s + d_offs * s_di_d,
            mask=d_mask, other=-1,
        )
        d_q = tl.load(
            DraftProbs + pid * s_dp_b + safe_row * s_dp_s + d_offs * s_dp_d,
            mask=d_mask, other=0.0,
        )
        q_match = tl.sum(
            tl.where(
                (t_ids[:, None] == d_ids[None, :]) & k_mask[:, None] & d_mask[None, :],
                d_q[None, :],
                0.0,
            ),
            axis=1,
        )
        q_match = tl.where((q_match >= 0.0) & (q_match <= 1.0), q_match, 0.0)
        diff = residual_scale * t_p - q_match
        val = tl.where(k_mask & (diff > 0.0), diff, 0.0)

    if norm_sum < 0.0:
        norm_sum = tl.sum(val)
    if norm_sum <= 0.0:
        val = tl.where(k_mask, t_p, 0.0)
        norm_sum = tl.sum(val)

    # Sort-invariant CDF on Top-K support (exact discrete draw from val / norm_sum)
    target_u = coin_final * norm_sum
    cs = tl.cumsum(val, axis=0)
    hits = (cs > target_u) & k_mask
    has_hit = tl.max(hits.to(tl.int32), axis=0)
    chosen_slot = tl.where(has_hit > 0, tl.argmax(hits.to(tl.int32), axis=0), 0)
    bonus_tok = tl.sum(tl.where(k_offs == chosen_slot, t_ids, 0))
    tl.store(OutBonus + pid, bonus_tok)


def accept_sampling_sparse_topk(
    *,
    candidates: torch.Tensor,          # [B, block] int64
    target_probs: torch.Tensor,        # [B, block, K] float32
    target_ids: torch.Tensor,          # [B, block, K] int64
    candidate_ids: torch.Tensor,       # [B, block - 1, D] int64
    q_rows: torch.Tensor,              # [B, block - 1, D] float32
    cutoff_verify_lens: Optional[torch.Tensor] = None,
    block_verification: bool = False,
    uniform_samples: Optional[torch.Tensor] = None,
    uniform_samples_final: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bs, block = candidates.shape
    gamma = block - 1
    K = target_probs.shape[-1]
    D = candidate_ids.shape[-1]
    device = candidates.device

    if uniform_samples is None:
        uniform_samples = torch.rand((bs, gamma), dtype=torch.float32, device=device)
    if uniform_samples_final is None:
        uniform_samples_final = torch.rand((bs,), dtype=torch.float32, device=device)

    q_f32 = q_rows if q_rows.dtype == torch.float32 else q_rows.float()
    cand_i64 = candidates if candidates.dtype == torch.int64 else candidates.long()
    dids_i64 = candidate_ids if candidate_ids.dtype == torch.int64 else candidate_ids.long()
    tids_i64 = target_ids if target_ids.dtype == torch.int64 else target_ids.long()

    accept_len = torch.empty((bs,), dtype=torch.int32, device=device)
    bonus = torch.empty((bs,), dtype=torch.int64, device=device)

    block_k = max(16, triton.next_power_of_2(K))
    block_d = max(16, triton.next_power_of_2(D))
    _sparse_topk_accept_kernel[(bs,)](
        cand_i64, target_probs, tids_i64, dids_i64, q_f32,
        uniform_samples, uniform_samples_final,
        accept_len, bonus,
        cand_i64.stride(0), cand_i64.stride(1),
        target_probs.stride(0), target_probs.stride(1), target_probs.stride(2),
        tids_i64.stride(0), tids_i64.stride(1), tids_i64.stride(2),
        dids_i64.stride(0), dids_i64.stride(1), dids_i64.stride(2),
        q_f32.stride(0), q_f32.stride(1), q_f32.stride(2),
        uniform_samples.stride(0), uniform_samples.stride(1),
        K=K, D=D, BLOCK_K=block_k, BLOCK_D=block_d,
        NUM_SLOTS=block, BLOCK_VERIFICATION=block_verification,
        num_warps=2,
    )

    if cutoff_verify_lens is not None:
        from sglang.kernels.ops.speculative.dspark.dspark_accept import CapCorrectLen

        accept_len, cap_trim_lens = CapCorrectLen.execute(
            correct_len=accept_len, verify_lens=cutoff_verify_lens
        )
        # If any request was capped below its sampled accept_len, resample bonus
        # at the capped row directly from target_probs[b, accept_len[b]].
        if (cap_trim_lens > 0).any():
            capped_rows = accept_len.long().clamp(0, block - 1)
            row_p = target_probs[torch.arange(bs, device=device), capped_rows]
            row_ids = tids_i64[torch.arange(bs, device=device), capped_rows]
            u = torch.rand((bs, 1), dtype=torch.float32, device=device)
            cs = torch.cumsum(row_p, dim=-1)
            idx = (cs > u).to(torch.int32).argmax(dim=-1)
            capped_bonus = row_ids.gather(1, idx.unsqueeze(1)).squeeze(1)
            bonus = torch.where(cap_trim_lens > 0, capped_bonus, bonus)
    else:
        cap_trim_lens = torch.zeros_like(accept_len)

    return accept_len, bonus, cap_trim_lens
