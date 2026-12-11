import os
from typing import Optional

import torch

from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)
from sglang.srt.utils import is_cpu, is_npu, is_xpu

if not is_cpu():
    from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
    from sglang.kernels.ops.attention.fla.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )
    from sglang.kernels.ops.attention.linear.fused_recurrent_linear_replayssm import (
        fused_recurrent_linear_replayssm_decode,
    )
    from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )

if is_npu():
    from sgl_kernel_npu.operators.attention.gdn import (
        chunk_gated_delta_rule_npu,
    )
    from sgl_kernel_npu.operators.attention.gdn import (
        fused_gdn_decode as fused_sigmoid_gating_delta_rule_update,
    )

    chunk_gated_delta_rule = chunk_gated_delta_rule_npu
elif is_cpu():
    from sgl_kernel.mamba import chunk_gated_delta_rule_cpu

    chunk_gated_delta_rule = chunk_gated_delta_rule_cpu
    fused_sigmoid_gating_delta_rule_update = (
        torch.ops.sgl_kernel.fused_sigmoid_gating_delta_rule_update_cpu
    )
elif is_xpu():
    from sglang.srt.hardware_backend.xpu.kernels.fla.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )


class TritonGDNKernel(LinearAttnKernelBase):
    """Triton-based kernel for GDN (Gated Delta Network) linear attention."""

    supports_packed_decode: bool = not is_cpu() and not is_npu()
    supports_strided_target_verify_qkv: bool = True
    # The chunk kernel steps slots by the pool's stride(0) in int64.
    extend_honors_slot_pitch: bool = True

    def __init__(
        self,
        *,
        round_beta_to_input_dtype: bool = False,
        match_packed_verify: bool = False,
    ):
        self._match_packed_verify = match_packed_verify
        self._recurrent_kwargs = (
            {"round_beta_to_input_dtype": True} if round_beta_to_input_dtype else {}
        )

    def packed_decode(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        num_v_heads: int,
        head_v_dim: int,
        **kwargs,
    ) -> torch.Tensor:
        """Packed decode fast path: fuse QKV extraction + gating + recurrent
        update into a single Triton kernel, eliminating intermediate tensors
        and extra kernel launches.

        Args:
            mixed_qkv: [B, qkv_dim] packed projection output after conv1d.
            a, b: [B, HV] gating inputs.
            A_log: [HV] log-space decay parameter.
            dt_bias: [HV] time-step bias.
            scale: attention scale factor (typically head_k_dim ** -0.5).
            ssm_states: [num_slots, HV, V, K] full state pool.
            cache_indices: [B] per-request state slot indices.
            num_v_heads: number of value heads (after TP sharding).
            head_v_dim: dimension per value head.

        Returns:
            output tensor of shape [1, B, HV, V] matching the existing
            decode kernel output layout.
        """
        B = mixed_qkv.shape[0]
        # Packed kernel expects output shape [B, 1, HV, V]
        out = mixed_qkv.new_empty(B, 1, num_v_heads, head_v_dim)

        # GDN ReplaySSM buffered decode (slice 1a). Drop-in for the packed
        # decode: same args plus the three per-layer ring caches and the
        # per-row write cursor. When any ring tensor / cursor is None (flag
        # off) we fall through to the byte-identical legacy path below.
        replayssm_d = kwargs.get("replayssm_d")
        replayssm_k = kwargs.get("replayssm_k")
        replayssm_g = kwargs.get("replayssm_g")
        replayssm_write_pos = kwargs.get("replayssm_write_pos")
        # GDN ReplaySSM (slice 2b): optional per-row force-flush (radix track
        # boundary). None when radix tracking is off / flag off; the kernel
        # treats None as "no forced flush" (byte-identical to slice 1a/1b).
        replayssm_force_flush = kwargs.get("replayssm_force_flush")
        if (
            replayssm_d is not None
            and replayssm_k is not None
            and replayssm_g is not None
            and replayssm_write_pos is not None
        ):
            fused_recurrent_linear_replayssm_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                initial_state=ssm_states,
                d_cache=replayssm_d,
                k_cache=replayssm_k,
                g_cache=replayssm_g,
                out=out,
                ssm_state_indices=cache_indices,
                write_pos=replayssm_write_pos,
                force_flush=replayssm_force_flush,
                use_qk_l2norm_in_kernel=True,
            )
            return out.transpose(0, 1)

        fused_recurrent_gated_delta_rule_packed_decode(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=ssm_states,
            out=out,
            ssm_state_indices=cache_indices,
            use_qk_l2norm_in_kernel=True,
        )

        # Convert [B, 1, HV, V] → [1, B, HV, V] to match existing output
        # layout. transpose() returns a view — zero cost.
        return out.transpose(0, 1)

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if (
            os.environ.get("SGLANG_QWEN4_SM89_FI_GDN", "0") == "1"
            and ssm_states is not None
            and ssm_states.dtype == torch.bfloat16
            and q.is_cuda
            and q.dtype == torch.bfloat16
            and q.dim() == 4
            and q.shape[0] == 1
            and q.shape[3] == 128
            and v.shape[3] == 128
            and cache_indices is not None
            and query_start_loc is not None
            and q.shape[1] == query_start_loc.shape[0] - 1
            and not self._recurrent_kwargs.get("round_state_to_bf16", False)
            and not getattr(self, "_sm89_fi_gdn_dec_unavailable", False)
        ):
            try:
                from flashinfer.gdn_kernels.gdn_decode_bf16_state import (
                    gated_delta_rule_mtp,
                )
            except ImportError as _exc:
                self._sm89_fi_gdn_dec_unavailable = True
                import logging as _lg

                _lg.getLogger(__name__).warning(
                    "[SM89-FI-GDN] flashinfer.gdn_kernels.gdn_decode_bf16_state unavailable (%s); falling back to Triton decode.",
                    _exc,
                )
            else:
                B = q.shape[1]
                out_fi = torch.empty((B, 1, v.shape[2], 128), device=v.device, dtype=v.dtype)
                gated_delta_rule_mtp(
                    A_log.detach(),
                    a.reshape(B, 1, v.shape[2]),
                    dt_bias.detach(),
                    1.0,
                    20.0,
                    q.reshape(B, 1, q.shape[2], 128),
                    k.reshape(B, 1, k.shape[2], 128),
                    v.reshape(B, 1, v.shape[2], 128),
                    b.reshape(B, 1, v.shape[2]),
                    initial_state_source=ssm_states,
                    initial_state_indices=cache_indices[:B].to(torch.int32),
                    scale=float(128.0 ** -0.5),
                    output=out_fi,
                    use_qk_l2norm_in_kernel=True,
                )
                return out_fi.transpose(0, 1)

        return fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            **self._recurrent_kwargs,
        )

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        inplace_update: bool = True,
        use_qk_l2norm_in_kernel: bool = True,
        out: Optional[torch.Tensor] = None,
        output_indices: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> tuple:
        recurrent_state = ssm_states
        recurrent_state_indices_args = {"initial_state_indices": cache_indices}
        inplace_update_args = {"inplace_update": inplace_update}
        output_args = {}
        if (out is None) != (output_indices is None):
            raise ValueError("out and output_indices must be supplied together")
        if out is not None:
            if is_cpu() or is_npu() or is_xpu():
                raise NotImplementedError(
                    "mapped GDN MIS output requires the Triton chunk kernel"
                )
            output_args = {"out": out, "output_indices": output_indices}
        # Static tables of a CUDA-graph captured prefill (gdn_prefill_graph.py).
        graph_table_args = {}
        if kwargs.get("chunk_indices") is not None:
            graph_table_args = {
                "chunk_indices": kwargs["chunk_indices"],
                "chunk_offsets": kwargs["chunk_offsets"],
            }
        if is_cpu():
            if not inplace_update:
                raise NotImplementedError(
                    "GDN multi-item scoring is not supported by the CPU chunk kernel"
                )
            inplace_update_args = {}
        elif is_npu():
            if not inplace_update:
                raise NotImplementedError(
                    "GDN multi-item scoring is not supported by the NPU chunk kernel"
                )
            recurrent_state = ssm_states[cache_indices]
            recurrent_state_indices_args = {}
            # The external NPU kernel does not expose the optional write-back
            # control. Its existing behavior is equivalent to True.
            inplace_update_args = {}

        # SM89-FI-GDN: Extreme-Optimized FlashInfer SM89 Qwen4 GDN Chunked Prefill
        if (
            os.environ.get("SGLANG_QWEN4_SM89_FI_GDN", "0") == "1"
            and not getattr(self, "_sm89_fi_gdn_unavailable", False)
            and out is None
            and output_indices is None
            and not kwargs.get("needs_track_state", False)
            and kwargs.get("track_state") is None
            and kwargs.get("chunk_indices") is None
        ):
            try:
                from sglang.srt.layers.attention.linear.kernels.sm89_fi_gdn import (
                    can_run_sm89_fi_gdn_prefill,
                    sm89_fi_gdn_prefill,
                )
            except ImportError as _exc:
                self._sm89_fi_gdn_unavailable = True
                import logging as _lg

                _lg.getLogger(__name__).warning(
                    "[SM89-FI-GDN] CuTe-DSL prefill unavailable (%s); falling back to FlashQLA/Triton.",
                    _exc,
                )
                can_run_sm89_fi_gdn_prefill = None

            if can_run_sm89_fi_gdn_prefill is not None and can_run_sm89_fi_gdn_prefill(
                q, k, v, g, beta, ssm_states, query_start_loc
            ):
                if not getattr(self, "_sm89_fi_gdn_logged", False):
                    self._sm89_fi_gdn_logged = True
                    import logging as _lg

                    _lg.getLogger(__name__).info(
                        "[SM89-FI-GDN] Extreme-Optimized FlashInfer SM89 GDN Prefill active! q=%s v=%s beta=%s state=%s idx=%s",
                        tuple(q.shape),
                        tuple(v.shape),
                        beta.dtype,
                        tuple(ssm_states.shape),
                        cache_indices.dtype if cache_indices is not None else None,
                    )
                _o = sm89_fi_gdn_prefill(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    ssm_states,
                    cache_indices,
                    query_start_loc,
                    scale=float(k.shape[-1] ** -0.5),
                    use_qk_l2norm_in_kernel=bool(use_qk_l2norm_in_kernel),
                    inplace_update=bool(inplace_update),
                    extend_seq_lens_cpu=kwargs.get("extend_seq_lens_cpu"),
                    fused_norm_z=kwargs.get("fused_norm_z"),
                    fused_norm_weight=kwargs.get("fused_norm_weight"),
                    fused_norm_eps=kwargs.get("fused_norm_eps", 1e-6),
                    fused_norm_done=kwargs.get("fused_norm_done"),
                    fused_norm_activation=kwargs.get("fused_norm_activation", "silu"),
                )
                return _o, None, None

        # SM89-P8-FLASHQLA-GDN: Fused SM89 GDN Chunked Prefill (FlashQLA algebraic reformulation + gate-driven CP)
        if (
            os.environ.get("SGLANG_QWEN4_SM89_FLASHQLA_GDN", "0") == "1"
            and out is None
            and output_indices is None
            and not kwargs.get("needs_track_state", False)
            and kwargs.get("track_state") is None
            and kwargs.get("chunk_indices") is None
            and q.is_cuda
            and q.dtype == torch.bfloat16
            and k.dtype == torch.bfloat16
            and v.dtype == torch.bfloat16
            and q.dim() == 4
            and q.shape[0] == 1
            and q.shape[3] == 128
            and v.shape[3] == 128
            and ssm_states is not None
            and ssm_states.dtype == torch.bfloat16
            and query_start_loc is not None
        ):
            from sglang.srt.layers.sm89_qwen4_p5_helpers import get_p8_gdn_ext
            _p8g = get_p8_gdn_ext()
            if _p8g is not None:
                if not getattr(self, "_sm89_p8_gdn_logged", False):
                    self._sm89_p8_gdn_logged = True
                    import logging as _lg
                    _lg.getLogger(__name__).info(
                        "[SM89-P8] FlashQLA GDN Chunked Prefill active! q=%s v=%s state=%s",
                        tuple(q.shape), tuple(v.shape), tuple(ssm_states.shape),
                    )
                _o = _p8g.flashqla_gdn_prefill_v3(
                    q, k, v, g, beta, ssm_states, cache_indices, query_start_loc,
                    float(k.shape[-1] ** -0.5), bool(use_qk_l2norm_in_kernel), bool(inplace_update), 0,
                )
                return _o, None, None

        return chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=recurrent_state,
            cu_seqlens=query_start_loc,
            head_first=False,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            **recurrent_state_indices_args,
            **inplace_update_args,
            **graph_table_args,
            **output_args,
        )

    def target_verify(
        self,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        intermediate_states_buffer: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        cache_steps: int,
        retrieve_parent_token: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        precision = self._recurrent_kwargs
        if (
            self._match_packed_verify
            and retrieve_parent_token is None
            and b.dtype == torch.bfloat16
            and ssm_states.dtype in (torch.bfloat16, torch.float32)
        ):
            # Packed decode materializes sigmoid(beta) in BF16 and reloads
            # the persisted recurrent state at each token boundary.
            precision = {
                "round_beta_to_input_dtype": True,
                "round_state_to_bf16": ssm_states.dtype == torch.bfloat16,
            }
        return fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            **precision,
            is_kda=False,
            # target_verify specific parameters
            disable_state_update=True,
            intermediate_states_buffer=intermediate_states_buffer,
            intermediate_state_indices=intermediate_state_indices,
            cache_steps=cache_steps,
            retrieve_parent_token=retrieve_parent_token,
        )
