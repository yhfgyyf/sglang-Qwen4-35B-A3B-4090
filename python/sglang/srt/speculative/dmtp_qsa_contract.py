"""Tensor contracts and unified config detection for DMTP / QSA DMTP adapters."""

import torch
from torch import nn

LEGACY_DMTP_ARCHITECTURES = frozenset({
    "DFlashMTPPrefixDraftModel",
    "DFlashMTPAblationDraftModel",
    "DFlash2T1ResidualDraftModel",
    "DFlash2T1LowRankResidualDraftModel",
    "Qwen4DMTPT1DraftModel",
})


def has_dmtp_mtp_config(config) -> bool:
    dc = getattr(config, "dflash_config", None) or {}
    return bool(dc.get("mtp") or dc.get("mtp_prefix") or dc.get("mtp_t1_residual"))


def is_dmtp_draft_config(config) -> bool:
    if config is None:
        return False
    archs = getattr(config, "architectures", None) or ()
    if any(a in LEGACY_DMTP_ARCHITECTURES for a in archs):
        return True
    return has_dmtp_mtp_config(config)


def dmtp_hybrid_swa_ring_layer_split(config):
    """Return (swa_layer_ids, full_layer_ids) for a hybrid DMTP draft whose
    sliding-window layers can live in a fixed per-request DFlashDraftKVRing
    while its full-attention layer(s) stay on Target's shared Radix Cache."""
    import os as _os
    if _os.environ.get("SGLANG_DMTP_HYBRID_SWA_RING", "1") == "0":
        return None
    if not is_dmtp_draft_config(config):
        return None
    from sglang.srt.runtime_context import get_parallel, get_spec
    if get_parallel().attn_dcp_size != 1 or get_parallel().attn_cp_size != 1:
        return None
    if get_spec().speculative_draft_window_size is not None:
        return None
    from sglang.srt.speculative.dflash_utils import (
        get_dflash_attention_sliding_window_size,
        get_dflash_layer_types,
        parse_dflash_draft_config,
    )
    if parse_dflash_draft_config(draft_hf_config=config).is_mla:
        return None
    if get_dflash_attention_sliding_window_size(config) is None:
        return None
    layer_types = get_dflash_layer_types(config)
    if not layer_types:
        return None
    swa_ids = [i for i, t in enumerate(layer_types) if t == "sliding_attention"]
    full_ids = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    if not swa_ids or not full_ids or len(swa_ids) + len(full_ids) != len(layer_types):
        return None
    return swa_ids, full_ids


def is_lowrank_t1_residual(config) -> bool:
    dc = getattr(config, "dflash_config", None) or {}
    if dc.get("mtp_t1_fusion") is True:
        return False
    res_type = dc.get("mtp_t1_residual_type")
    if res_type in (None, "frozen_t1_lowrank_rmsnorm", "low_rank_linear"):
        return has_dmtp_mtp_config(config)
    return False


def _resolve_lowrank_rank(config) -> int:
    dc = getattr(config, "dflash_config", None) or {}
    mtp_val = dc.get("mtp")
    mtp_rank = mtp_val.get("rank") if isinstance(mtp_val, dict) else None
    rank = dc.get("mtp_t1_residual_rank") or dc.get("mtp_prefix_rank") or mtp_rank or 256
    return int(rank)


def _resolve_residual_eps(config) -> float:
    dc = getattr(config, "dflash_config", None) or {}
    return float(
        dc.get("mtp_t1_residual_eps", dc.get("mtp_prefix_eps", getattr(config, "rms_norm_eps", 1e-6)))
    )


def validate_draft_contract(config) -> dict:
    dc = getattr(config, "dflash_config", None) or {}
    if dc.get("mtp_t1_fusion") is True:
        # Legacy QSA T1 FC-fusion contract (Qwen3.8-Flash-Next 120B)
        required = {
            "mtp_t1_fusion": True,
            "mtp_t1_residual": True,
            "mtp_t1_input_slot": 1,
            "scored_query_slots": list(range(1, 8)),
            "total_proposal_token_count": 8,
            "mtp_fusion_norm_zero_centered_gamma": False,
        }
        if dc.get("mtp_drop_anchor", False) or any(
            key not in dc or dc[key] != value for key, value in required.items()
        ):
            raise ValueError("QSA DMTP requires the trained dual-anchor T1 FC-residual contract")
        if dc.get("target_layer_ids") != [5, 15, 25, 35, 45]:
            raise ValueError("QSA DMTP requires the five completed HC-mean features")
        if dc.get("target_hidden_source") not in ("post_layer_hc_mean", "layer_output_mean"):
            raise ValueError("QSA DMTP requires explicit completed-layer HC means")
        if dc.get("mtp_prefix_concat_order", ["T1_embedding", "mtp_t1_hidden"]) != [
            "T1_embedding",
            "mtp_t1_hidden",
        ]:
            raise ValueError("Unsupported conditioner concatenation order")
        return {
            "mode": "t1_fusion",
            "rank": 0,
            "eps": float(getattr(config, "rms_norm_eps", 1e-6)),
            "block_size": 8,
            "tail_slots": 6,
            "verify_slots": 8,
            "consecutive_mask": False,
        }

    # Default DMTP low-rank linear T1 residual contract (e.g. Qwen4-35B-A3B DFlash2+MTP)
    if not has_dmtp_mtp_config(config):
        raise ValueError("QSA DMTP requires mtp / mtp_prefix / mtp_t1_residual in dflash_config")
    if dc.get("mtp_drop_anchor", False):
        raise ValueError("DMTP low-rank residual requires dual-anchor [A, T1, MASK*6]")
    if dc.get("mtp_t1_residual_norm_zero_centered_gamma", False):
        raise ValueError("DMTP low-rank residual uses standard RMSNorm (zero_centered_gamma=False)")
    if dc.get("mtp_t1_input_slot", 1) != 1:
        raise ValueError(f"Unsupported mtp_t1_input_slot={dc.get('mtp_t1_input_slot')!r}")
    block_size = int(dc.get("block_size", getattr(config, "block_size", 8)))
    if block_size != 8:
        raise ValueError(f"DMTP currently requires draft block_size=8, got {block_size}")
    hidden_size = int(getattr(config, "hidden_size"))
    rank = _resolve_lowrank_rank(config)
    if rank <= 0 or rank > hidden_size:
        raise ValueError(f"Invalid low-rank T1 residual rank={rank} for hidden_size={hidden_size}")
    # Default DMTP 7-1-8: 1 MTP proposal + 6 DFlash proposals = 7 proposals, 8 verify slots
    tail_slots = int(dc.get("dflash_proposal_token_count", 6))
    if tail_slots not in (6, 7):
        raise ValueError(f"Unsupported DMTP tail_slots={tail_slots}")
    verify_slots = int(dc.get("total_proposal_token_count", 1 + 1 + tail_slots))
    if verify_slots not in (8, 9):
        raise ValueError(f"Unsupported DMTP verify_slots={verify_slots}")
    return {
        "mode": "frozen_t1_lowrank_rmsnorm",
        "rank": rank,
        "eps": _resolve_residual_eps(config),
        "block_size": block_size,
        "tail_slots": tail_slots,
        "verify_slots": verify_slots,
        "consecutive_mask": dc.get("mask_mode") == "consecutive",
    }


class T1Conditioner(nn.Module):
    def __init__(self, hidden_size, eps):
        super().__init__()
        self.eps = eps
        self.draft_slots = 8
        self.norm1 = nn.RMSNorm(hidden_size, eps=eps)
        self.norm2 = nn.RMSNorm(hidden_size, eps=eps)
        self.linear_fc = nn.Linear(2 * hidden_size, hidden_size, bias=False)

    def forward(self, embedding, hidden):
        if embedding.ndim == 3:
            if embedding.shape[1] != self.draft_slots:
                raise ValueError("The trained conditioner requires eight query rows")
            blocks = embedding.clone()
            blocks[:, 1] = self.forward(embedding[:, 1], hidden)
            return blocks
        if embedding.shape != hidden.shape:
            raise ValueError("T1 embedding requires the H-wide MTP head input, not HC")
        return embedding + self.linear_fc(
            torch.cat((self.norm1(embedding), self.norm2(hidden)), dim=-1)
        )


class FrozenT1LowRankResidualConditioner(nn.Module):
    """Default low-rank linear T1 residual: emb[1] += proj(down_proj(RMSNorm(hidden)))."""

    draft_slots = 8

    def __init__(self, hidden_size: int, rank: int, eps: float):
        super().__init__()
        if rank <= 0 or rank > hidden_size:
            raise ValueError(f"Invalid low-rank residual rank={rank} for hidden_size={hidden_size}")
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.eps = float(eps)
        self.norm = nn.RMSNorm(self.hidden_size, eps=self.eps)
        self.down_proj = nn.Linear(self.hidden_size, self.rank, bias=False)
        self.proj = nn.Linear(self.rank, self.hidden_size, bias=False)

    def _delta(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.proj(self.down_proj(self.norm(hidden.detach())))

    def forward(self, embedding: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        if embedding.ndim == 3:
            if embedding.shape[1] != self.draft_slots:
                raise ValueError("Low-rank T1 conditioner requires eight query rows")
            blocks = embedding.clone()
            blocks[:, 1] = blocks[:, 1] + self._delta(hidden)
            return blocks
        if embedding.shape != hidden.shape:
            raise ValueError("T1 embedding requires the H-wide MTP head input, not HC")
        return embedding + self._delta(hidden)

    def forward_inplace(self, blocks: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        if blocks.ndim != 3 or blocks.shape[1] != self.draft_slots:
            raise ValueError("Low-rank T1 conditioner requires [B, 8, H]")
        blocks[:, 1].add_(self._delta(hidden))
        return blocks


def build_t1_conditioner(config) -> nn.Module:
    contract = validate_draft_contract(config)
    hidden_size = int(config.hidden_size)
    if contract["mode"] == "t1_fusion":
        return T1Conditioner(hidden_size, contract["eps"])
    return FrozenT1LowRankResidualConditioner(hidden_size, contract["rank"], contract["eps"])


def shifted_prompt(tokens, lengths, anchors):
    if (
        len(lengths) != anchors.numel()
        or any(n < 1 for n in lengths)
        or sum(lengths) != tokens.numel()
    ):
        raise ValueError("Unaligned MTP prompt")
    chunks, offset = [], 0
    for i, n in enumerate(lengths):
        chunks.append(torch.cat((tokens[offset + 1 : offset + n], anchors[i : i + 1])))
        offset += n
    return torch.cat(chunks)


def committed_inputs(candidates, commit_lens, bonus):
    if candidates.ndim != 2 or candidates.shape[1] not in (4, 8, 9):
        raise ValueError("Unsupported QSA DMTP verification width")
    bs = candidates.shape[0]
    if commit_lens.numel() != bs or bonus.numel() != bs:
        raise ValueError("Unaligned MTP commit")
    torch._assert_async(
        ((commit_lens >= 1) & (commit_lens <= candidates.shape[1])).all(),
        "Invalid MTP commit length",
    )
    shifted = torch.zeros_like(candidates)
    shifted[:, :-1] = candidates[:, 1:]
    shifted.scatter_(1, (commit_lens.long() - 1)[:, None], bonus[:, None].to(candidates))
    return shifted


def sample_sparse_t1(logits, temperatures, greedy_mask, uniforms, top_k):
    if logits.ndim != 2 or not 1 <= top_k <= logits.shape[1]:
        raise ValueError("Invalid native T1 proposal shape")
    bs = logits.shape[0]
    temperatures = temperatures.reshape(bs).float()
    greedy = greedy_mask.reshape(bs) | (temperatures <= 0)
    values, ids = logits.topk(top_k, dim=-1, sorted=True)
    safe = torch.where(greedy, torch.ones_like(temperatures), temperatures)
    q = torch.softmax(values.float() / safe[:, None], dim=-1)
    point = torch.zeros_like(q)
    point[:, 0] = 1
    q = torch.where(greedy[:, None], point, q)
    torch._assert_async(torch.isfinite(q).all(), "Nonfinite T1 proposal")
    cdf = q.cumsum(-1)
    index = torch.searchsorted(
        cdf.contiguous(),
        (uniforms.reshape(bs, 1) * cdf[:, -1:]).contiguous(),
        right=True,
    )
    index.clamp_max_(top_k - 1)
    return ids.gather(1, index)[:, 0], ids, q


def join_sparse_proposal(t1_ids, t1_q, tail_ids, tail_q):
    if (
        t1_ids.shape != t1_q.shape
        or tail_ids.shape != tail_q.shape
        or tail_ids.ndim != 3
        or tail_ids.shape[0] != t1_ids.shape[0]
        or tail_ids.shape[2] != t1_ids.shape[1]
        or tail_ids.shape[1] not in (2, 6, 7)
    ):
        raise ValueError(
            "Expected native T1 and trained selector proposals with common K"
        )
    return torch.cat((t1_ids[:, None], tail_ids), 1), torch.cat(
        (t1_q[:, None], tail_q), 1
    )
