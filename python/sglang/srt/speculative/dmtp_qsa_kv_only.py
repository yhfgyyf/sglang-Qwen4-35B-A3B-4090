"""State-only prefill for the private, single-layer Qwen4 QSA MTP.

Keep the trained fusion, HC read and projection kernels at their original row
shape. Only work downstream of the persistent KV/indexer writes is eliminated.
This is not a general multi-layer or distributed-row MTP optimization.
"""


def supports_kv_only(model, parallel):
    layers = model.model.layers
    return (
        len(layers) == 1
        and model.model.start_layer == 0
        and model.model.end_layer == 1
        and model.pp_group.is_first_rank
        and model.pp_group.is_last_rank
        and parallel.attn_dp_size == 1
        and parallel.attn_cp_size == 1
        and parallel.moe_ep_size == 1
        and not parallel.enable_attn_tp_input_scattered
        and not parallel.enable_layernorm_sp
        and layers[0].is_qsa
        and layers[0].ple is None
    )


def forward_kv_only(model, positions, batch, fused_hidden):
    from sglang.srt.layers.attention.qsa.glue import (
        get_qsa_indexer_metadata,
        resolve_qsa_sparse_backend,
    )
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.runtime_context import get_parallel

    if batch.forward_mode != ForwardMode.EXTEND or not supports_kv_only(
        model, get_parallel()
    ):
        raise ValueError("Native QSA KV-only requires a TP-only, single-layer EXTEND")
    layer = model.model.layers[0]
    backend = get_attn_backend()
    sparse = resolve_qsa_sparse_backend(backend)
    captures_selection = getattr(sparse, "should_capture_mtp_sparse_indices", None)
    # In EAGLEWorkerV2 split prefill, kv_only=True runs on tokens [0..L-2] and is
    # immediately followed by last_batch on token [L-1] which captures the seed indices.
    if (
        captures_selection is not None
        and captures_selection(batch)
        and not getattr(getattr(batch, "spec_info", None), "kv_only", False)
    ):
        raise ValueError("KV-only cannot skip a persistent sparse-selection consumer")
    metadata = get_qsa_indexer_metadata(backend, layer.layer_id, batch)
    # In this TP-only layout the first stage only widens and reads HC streams.
    # Call the same read without retaining unused residual update coefficients
    # in the StageBoundary's GatedResidualState.
    with layer.hc_norms(None, model.model.hyper_connection_mixer.hc_norm):
        hidden, _ = layer._attn_mix(layer._widen_streams(fused_hidden))
        # DMTP-7a: Skip discarded Q+gate channels (89% of QKV GEMM + QK-norm/RoPE) on dense BF16 MTP!
        from sglang.srt.speculative.dmtp_qsa_last_token import (
            _can_split_bf16_qkv,
            prepare_kv_only_bf16,
        )
        if _can_split_bf16_qkv(layer):
            k, v = prepare_kv_only_bf16(layer, positions, hidden)
        else:
            _, k, v, _ = layer._prepare_qkv_gate(
                positions=positions, hidden_states=hidden, forward_batch=batch
            )
        if getattr(layer, "kv_fp4_quant", False):
            from sglang.srt.models.qwen4_exp import _kv_fp4_round_trip
            k = _kv_fp4_round_trip(k, layer.head_dim)
            v = _kv_fp4_round_trip(v, layer.head_dim)
        layer.indexer._forward_impl(hidden, positions, batch, metadata, kv_only=True)
        sparse.kv_layers.layer(layer.layer_id).store(
            layer.attn, batch.out_cache_loc, k, v
        )
    # No head or logits are valid in a state-only forward.
    return LogitsProcessorOutput(next_token_logits=None)
