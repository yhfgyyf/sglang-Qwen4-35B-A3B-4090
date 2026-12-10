"""DMTP-1: 100% mathematically equivalent Last-Token-Only QSA MTP Decode.

In Qwen4 DMTP, the private NativeQSAMTP is a 1-layer model executed in
DRAFT_EXTEND_V2 mode across N = block_size * B (= 8 * B) tokens (the accepted
prefix tokens + padding sink rows), while ONLY the B rows at
forward_batch.spec_info.select_index are ever consumed by the LM head /
T1 candidate sampler / DFlash2 conditioner!

Because it is a single-layer model, the other (N - B) rows ONLY affect future
steps through their persistent KV cache and QSA Indexer ring/compressed-K writes.

This module splits the 1-layer DRAFT_EXTEND_V2 forward into two exact phases:
  Phase A (all N = 8 * B rows — identical shapes & kernels to baseline):
    HC widen -> attn_hc.mix -> _prepare_qkv_gate -> kv_fp4_round_trip ->
    KV store -> Indexer project_qk -> Indexer update_key_state_and_compress
    (Persistent KV cache, compressed-K cache, and ring buffer are 100% bit-exact!)
  Phase B (ONLY B rows gathered via select_index — 8x compute & memory reduction!):
    Indexer select_decode_tokens -> QSA block expand -> QSA paged attention ->
    fused_sigmoid_mul -> o_proj -> attn_hc.combine -> mlp_hc.mix ->
    MoE + SharedExpert (B tokens instead of 8*B!) -> mlp_hc.combine ->
    hyper_connection_mixer.mix -> head_hidden [B, H]

Toggle: SGLANG_DMTP_LAST_TOKEN_MTP=1 (default: 1).
"""

import os
from typing import Optional, Tuple

import msgspec
import torch

from sglang.srt.speculative.dmtp_qsa_kv_only import supports_kv_only



def _can_split_bf16_qkv(layer) -> bool:
    if os.getenv("SGLANG_DMTP_MTP_KV_SPLIT", "1") == "0":
        return False
    qkv = getattr(layer, "qkv_proj", None)
    if qkv is None or not getattr(layer, "attn_output_gate", False):
        return False
    w = getattr(qkv, "weight", None)
    if w is None or w.dtype != torch.bfloat16 or not w.is_cuda:
        return False
    if getattr(qkv, "bias", None) is not None:
        return False
    qm = getattr(qkv, "quant_method", None)
    if qm is not None and type(qm).__name__ != "UnquantizedLinearMethod":
        return False
    expected_out = int(layer.q_size) * 2 + int(layer.kv_size) * 2
    return w.dim() == 2 and int(w.shape[0]) == expected_out


def prepare_kv_only_bf16(layer, positions: torch.Tensor, hidden_states: torch.Tensor):
    """DMTP-7a: Compute ONLY K (with GemmaRMSNorm + RoPE) and V for all N tokens (11% of QKV GEMM!)."""
    import torch.nn.functional as F
    from sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate import (
        fused_qk_gemma_rmsnorm_rope_gate,
    )

    q_gate_dim = int(layer.q_size) * 2
    kv_size = int(layer.kv_size)
    w_kv = layer.qkv_proj.weight[q_gate_dim:]
    kv = F.linear(hidden_states, w_kv)
    k_raw, v = kv.split([kv_size, kv_size], dim=-1)
    _, k_out, _ = fused_qk_gemma_rmsnorm_rope_gate(
        k_raw,
        k_raw,
        layer.q_norm.weight.data,
        layer.k_norm.weight.data,
        layer.rotary_emb.cos_sin_cache,
        positions,
        layer.q_norm.variance_epsilon,
        0,
        layer.num_kv_heads,
        layer.head_dim,
        layer.rotary_emb.rotary_dim,
        has_gate=False,
        mrope_axis_map=(layer.rotary_emb.axis_map if positions.dim() == 2 else None),
    )
    return k_out.view(hidden_states.shape[0], -1), v


def prepare_q_gate_only_bf16(layer, positions: torch.Tensor, hidden_states: torch.Tensor):
    """DMTP-7a: Compute ONLY Q (with GemmaRMSNorm + RoPE) and gate for B selected tokens!"""
    import torch.nn.functional as F
    from sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate import (
        fused_qk_gemma_rmsnorm_rope_gate,
    )

    q_gate_dim = int(layer.q_size) * 2
    w_qg = layer.qkv_proj.weight[:q_gate_dim]
    q_gate = F.linear(hidden_states, w_qg)
    q_out, _, gate_out = fused_qk_gemma_rmsnorm_rope_gate(
        q_gate,
        q_gate,
        layer.q_norm.weight.data,
        layer.k_norm.weight.data,
        layer.rotary_emb.cos_sin_cache,
        positions,
        layer.q_norm.variance_epsilon,
        layer.num_heads,
        0,
        layer.head_dim,
        layer.rotary_emb.rotary_dim,
        has_gate=True,
        mrope_axis_map=(layer.rotary_emb.axis_map if positions.dim() == 2 else None),
    )
    bs = hidden_states.shape[0]
    return q_out.view(bs, -1), gate_out.view(bs, -1)


def supports_last_token_decode(model, parallel) -> bool:
    return (
        os.getenv("SGLANG_DMTP_LAST_TOKEN_MTP", "1") == "1"
        and supports_kv_only(model, parallel)
    )


def forward_last_token_decode(
    model,
    positions: torch.Tensor,
    forward_batch,
    fused_hidden: torch.Tensor,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Run 2-phase Last-Token-Only MTP decode. Returns (head_hidden, hc_out) of
    shape ([B, H], [B, hc*H]), or None to fall back to standard full forward."""
    if not forward_batch.forward_mode.is_draft_extend_v2():
        return None
    if forward_batch.forward_mode.is_idle():
        return None
    spec_info = getattr(forward_batch, "spec_info", None)
    select_index = getattr(spec_info, "select_index", None)
    if select_index is None:
        return None
    bs = int(forward_batch.batch_size)
    num_rows = int(fused_hidden.shape[0])
    if bs <= 0 or select_index.numel() != bs or bs >= num_rows:
        return None

    from sglang.srt.layers.attention.qsa.glue import (
        get_qsa_indexer_metadata,
        resolve_qsa_sparse_backend,
    )
    from sglang.srt.layers.attention.qsa.kernel import expand_qsa_block_indices
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.models.qwen4_exp import _kv_fp4_round_trip
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.utils import is_gfx95_supported

    if not supports_kv_only(model, get_parallel()):
        return None

    layer = model.model.layers[0]
    backend = get_attn_backend()
    sparse = resolve_qsa_sparse_backend(backend)
    if sparse is None:
        return None

    # Support QSA MTP index sharing when num_front_tokens == 0 (standard
    # EAGLEWorkerV2 DRAFT_EXTEND_V2 where select_index == anchor_rows).
    captures_selection_fn = getattr(sparse, "should_capture_mtp_sparse_indices", None)
    captures_selection = bool(
        captures_selection_fn is not None and captures_selection_fn(forward_batch)
    )
    if captures_selection and int(getattr(spec_info, "num_front_tokens", 0)) != 0:
        return None
    should_reuse = getattr(sparse, "should_reuse_mtp_sparse_indices", None)
    if should_reuse is not None and should_reuse(forward_batch):
        return None

    attn_meta = sparse._resolve_metadata(forward_batch)
    indexer_metadata = get_qsa_indexer_metadata(backend, layer.layer_id, forward_batch)
    num_valid_tokens = indexer_metadata.get_token_to_batch_idx().numel()
    if num_valid_tokens < num_rows:
        return None

    # Clamp select_index so padded CUDA-graph slots can never index out-of-bounds
    sel = select_index.long().clamp(0, num_valid_tokens - 1)

    # ------------------------------------------------------------------
    # Phase A: All N = 8 * B rows (persistent KV + Indexer ring/compressed-K)
    # ------------------------------------------------------------------
    with layer.hc_norms(
        None,
        model.model.hyper_connection_mixer.hc_norm,
        model.model.hyper_connection_mixer,
    ) as norms:
        widened = layer._widen_streams(fused_hidden)
        attn_in, attn_hc_res = layer._attn_mix(widened)
        if _can_split_bf16_qkv(layer):
            k, v = prepare_kv_only_bf16(layer, positions, attn_in)
            q = None
            gate = None
        else:
            q, k, v, gate = layer._prepare_qkv_gate(
                positions=positions,
                hidden_states=attn_in,
                forward_batch=forward_batch,
            )
        if layer.kv_fp4_quant:
            k = _kv_fp4_round_trip(k, layer.head_dim)
            v = _kv_fp4_round_trip(v, layer.head_dim)

        # Persistent KV store for ALL N rows (identical to baseline)
        sparse.kv_layers.layer(layer.layer_id).store(
            layer.attn, forward_batch.out_cache_loc, k, v
        )

        # Indexer Phase A: project_qk + update_key_state_and_compress for ALL N rows
        indexer = layer.indexer
        logical_positions = indexer_metadata.decode_logical_positions
        if logical_positions is None:
            logical_positions = indexer_metadata.get_seqlens_expanded() - 1
        logical_positions = logical_positions[:num_valid_tokens]
        idx_hidden = attn_in[:num_valid_tokens]
        idx_positions = (
            positions[:, :num_valid_tokens]
            if positions.ndim == 2
            else positions[:num_valid_tokens]
        )
        state_slots = indexer_metadata.pending_ring_slots
        if state_slots is None:
            state_slots = indexer._pending_ring_slots(
                indexer_metadata,
                logical_positions,
                indexer_metadata.compress_member_rows is not None,
            )

        if (
            indexer.index_n_heads == 4
            and indexer.index_head_dim == 128
            and os.environ.get("SGLANG_QWEN4_SM89_QSA", "1") != "0"
            and idx_hidden.is_cuda
            and torch.cuda.get_device_capability(idx_hidden.device) == (8, 9)
        ):
            q_heads_padded = None
        else:
            q_heads_padded = ((indexer.index_n_heads + 7) // 8) * 8
            if is_gfx95_supported():
                q_heads_padded = ((indexer.index_n_heads + 15) // 16) * 16

        idx_q, token_k, state_stored = indexer.project_qk(
            idx_hidden,
            idx_positions,
            pool=indexer_metadata.token_to_kv_pool,
            cache_loc=state_slots,
            q_heads_padded=q_heads_padded,
        )
        indexer.update_key_state_and_compress(
            token_k,
            logical_positions,
            idx_positions,
            indexer_metadata,
            state_slots=state_slots,
            state_stored=state_stored,
        )

        # ------------------------------------------------------------------
        # Phase B: ONLY B rows at select_index! (8x reduction!)
        # ------------------------------------------------------------------
        compressed_cache, page_table, compressed_lengths, max_model_len = (
            indexer_metadata.get_decode_mqa_inputs(layer.layer_id)
        )
        idx_q_sel = idx_q.index_select(0, sel)
        page_table_sel = (
            page_table.index_select(0, sel)
            if page_table.shape[0] != bs
            else page_table
        )
        comp_lens_sel = (
            compressed_lengths.index_select(0, sel)
            if compressed_lengths.shape[0] != bs
            else compressed_lengths
        )
        log_pos_sel = logical_positions.index_select(0, sel)
        idx_seqlens_all = indexer_metadata.get_seqlens_int32()
        idx_seqlens_sel = (
            idx_seqlens_all.index_select(0, sel)
            if idx_seqlens_all.shape[0] != bs
            else idx_seqlens_all
        )

        topk_sel = indexer.select_decode_tokens(
            idx_q_sel,
            compressed_cache,
            page_table_sel,
            comp_lens_sel,
            max_model_len,
            log_pos_sel,
            idx_seqlens_sel,
            defer_expansion=idx_q_sel.is_cuda and indexer_metadata.defer_block_expansion,
        )
        if sparse._uses_block_indices(topk_sel):
            topk_sel = expand_qsa_block_indices(
                topk_sel,
                log_pos_sel,
                idx_seqlens_sel,
                sparse.compress_ratio,
                sparse.qsa_profile.budget,
            )

        # Capture each request's anchor row into QSA MTP shared sparse indices
        # (bit-identical to QwenSparseAttnBackend._capture_mtp_sparse_indices_from_extend_lens).
        if captures_selection:
            state = sparse._mtp_shared_sparse_indices
            request_extend_lens = sparse._capture_extend_seq_lens(forward_batch)[:bs].long()
            req_pool_rows = forward_batch.req_pool_indices[:bs].long()
            req_rows = torch.where(
                (request_extend_lens > 0) & (req_pool_rows > 0),
                req_pool_rows,
                state.trash_row,
            )
            captured_lens = indexer_metadata.get_seqlens_expanded()[sel]
            state.capture(topk_sel, req_rows, captured_lens, layer.layer_id)

        # Build B-row QSA paged attention metadata view (0-sync, CUDA-graph safe)
        seq_lens_sel = attn_meta.sequence_lengths.index_select(0, sel)
        if attn_meta.row_req_pool_indices is not None:
            row_req_sel = attn_meta.row_req_pool_indices.index_select(0, sel)
        else:
            row_req_sel = forward_batch.req_pool_indices
        if (
            attn_meta.token_slot_table is not None
            and attn_meta.token_slot_table.shape[0] == attn_meta.sequence_lengths.shape[0]
        ):
            slot_table_sel = attn_meta.token_slot_table.index_select(0, sel)
        else:
            slot_table_sel = attn_meta.token_slot_table

        meta_sel = msgspec.structs.replace(
            attn_meta,
            sequence_lengths=seq_lens_sel,
            row_req_pool_indices=row_req_sel,
            token_slot_table=slot_table_sel,
            fa2_valid_counts=(
                attn_meta.fa2_valid_counts[:bs]
                if attn_meta.fa2_valid_counts is not None
                else None
            ),
            fa2_cu_seqlens_k=(
                attn_meta.fa2_cu_seqlens_k[: bs + 1]
                if attn_meta.fa2_cu_seqlens_k is not None
                else None
            ),
            fa2_cu_seqlens_q=(
                attn_meta.fa2_cu_seqlens_q[: bs + 1]
                if attn_meta.fa2_cu_seqlens_q is not None
                else None
            ),
        )

        if q is None:
            pos_sel = (
                positions[:, sel]
                if positions.ndim == 2
                else positions.index_select(0, sel)
            )
            q_sel_flat, gate_sel = prepare_q_gate_only_bf16(
                layer, pos_sel, attn_in.index_select(0, sel)
            )
            q_sel = q_sel_flat.reshape(
                bs, layer.attn.tp_q_head_num, layer.attn.head_dim
            )
        else:
            q_sel = q.index_select(0, sel).reshape(
                bs, layer.attn.tp_q_head_num, layer.attn.head_dim
            )
            gate_sel = gate.index_select(0, sel) if gate is not None else None
        attn_out = sparse._forward_paged_attention(
            q_sel,
            layer.attn,
            forward_batch,
            topk_sel,
            metadata_override=meta_sel,
        )
        if gate_sel is not None:
            if attn_out.is_cuda:
                from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul

                attn_out = fused_sigmoid_mul(attn_out, gate_sel, inplace=True)
            else:
                gate_sel = (
                    gate_sel.reshape(gate_sel.shape[0], -1)
                    if gate_sel.ndim == 3
                    else gate_sel
                )
                attn_out = attn_out * torch.sigmoid(gate_sel)

        o_out, _ = layer.o_proj(attn_out)

        attn_hc_res_sel = tuple(
            t.index_select(0, sel) if t is not None else None for t in attn_hc_res
        )
        h = layer._attn_combine(o_out, attn_hc_res_sel)
        ffn_in, ffn_hc_res = layer._ffn_mix(h)
        ffn_out = layer.mlp(ffn_in)
        hc_out = layer._ffn_combine(ffn_out, ffn_hc_res)

        head_hidden, _ = model.model.hyper_connection_mixer.mix(
            hc_out, normalized_input=norms.output
        )

    return head_hidden, hc_out
