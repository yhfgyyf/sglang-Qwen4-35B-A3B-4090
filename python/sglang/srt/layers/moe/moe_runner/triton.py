from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, List, Optional

import os
import torch

from sglang.srt.layers.moe.moe_runner.base import (
    MoeQuantInfo,
    MoeRunnerConfig,
    MoeRunnerCore,
    RunnerInput,
    RunnerOutput,
    register_fused_func,
    register_post_permute,
    register_pre_permute,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.utils import is_cuda, is_gfx95_supported, is_hip

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        StandardCombineInput,
        StandardDispatchOutput,
    )


@dataclass
class TritonRunnerInput(RunnerInput):
    hidden_states: torch.Tensor
    topk_weights: torch.Tensor
    topk_ids: torch.Tensor
    sorted_token_ids: torch.Tensor
    expert_ids: torch.Tensor
    num_tokens_post_padded: torch.Tensor

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.TRITON


@dataclass
class TritonRunnerOutput(RunnerOutput):
    hidden_states: torch.Tensor

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.TRITON


@dataclass
class TritonMoeQuantInfo(MoeQuantInfo):
    w13_weight: torch.Tensor
    w2_weight: torch.Tensor
    b13: Optional[torch.Tensor] = None
    b2: Optional[torch.Tensor] = None
    use_mxfp8: bool = False
    use_fp8_w8a8: bool = False
    use_int8_w8a8: bool = False
    use_int8_w8a16: bool = False
    use_int4_w4a16: bool = False
    per_channel_quant: bool = False
    w13_scale: Optional[torch.Tensor] = None
    w2_scale: Optional[torch.Tensor] = None
    w13_zp: Optional[torch.Tensor] = None
    w2_zp: Optional[torch.Tensor] = None
    a13_scale: Optional[torch.Tensor] = None
    a2_scale: Optional[torch.Tensor] = None
    block_shape: Optional[List[int]] = None
    # The down projection's scale block when it differs from block_shape: a TP
    # shard that splits checkpoint blocks refines only the split dimension.
    w2_block_shape: Optional[List[int]] = None
    # w13 rows were permuted to interleave gate/up at load, so the activation
    # must be applied by the fused up-GEMM epilogue (see fused_moe_kernel).
    fuse_swiglu_interleaved: bool = False


def _topk_ids_may_be_nonlocal(config: MoeRunnerConfig) -> bool:
    # only expert parallelism can route a token to an expert this rank does not hold
    return config.num_experts is None or config.num_experts != config.num_local_experts


class TritonRunnerCore(MoeRunnerCore):
    def __init__(self, config: MoeRunnerConfig):
        super().__init__(config)

    def run(
        self,
        runner_input: TritonRunnerInput,
        quant_info: TritonMoeQuantInfo,
        running_state: dict,
        hooks: Optional[Any] = None,
    ) -> TritonRunnerOutput:
        if quant_info.use_mxfp8 and is_hip() and is_gfx95_supported():
            from sglang.kernels.ops.moe.mxfp8_moe_amd_gfx95 import (
                fused_experts_mxfp8,
            )

            out = fused_experts_mxfp8(
                runner_input.hidden_states,
                quant_info.w13_weight,
                quant_info.w2_weight,
                runner_input.topk_weights,
                runner_input.topk_ids,
                quant_info.w13_scale,
                quant_info.w2_scale,
                b1=quant_info.b13,
                b2=quant_info.b2,
                activation=self.config.activation,
                is_gated=self.config.is_gated,
                no_combine=self.config.no_combine,
                inplace=self.config.inplace,
                apply_router_weight_on_input=self.config.apply_router_weight_on_input,
                routed_scaling_factor=self.config.routed_scaling_factor,
                gemm1_alpha=self.config.gemm1_alpha,
                gemm1_limit=self.config.gemm1_clamp_limit,
                swiglu_limit=self.config.swiglu_limit,
                gate_up_interleaved=self.config.gate_up_interleaved,
                sanitize_topk_ids=_topk_ids_may_be_nonlocal(self.config),
            )
            return TritonRunnerOutput(hidden_states=out)

        if quant_info.use_mxfp8 and is_cuda():
            raise NotImplementedError(
                "Triton MoE runner does not support NVIDIA MXFP8; use "
                "--moe-runner-backend deep_gemm (or flashinfer_trtllm/cutlass)."
            )

        from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
            _fused_moe_kernel_sequence,
        )

        filter_expert = (
            self.config.num_experts is None
            or self.config.num_experts != self.config.num_local_experts
        )

        out = _fused_moe_kernel_sequence(
            runner_input.hidden_states,
            quant_info.w13_weight,
            quant_info.w2_weight,
            runner_input.topk_weights,
            runner_input.topk_ids,
            runner_input.sorted_token_ids,
            runner_input.expert_ids,
            runner_input.num_tokens_post_padded,
            running_state["config"],
            running_state.get("down_config"),
            running_state.get("down_moe_use_tma", False),
            running_state.get("up_moe_use_tma", False),
            b1=quant_info.b13,
            b2=quant_info.b2,
            use_fp8_w8a8=quant_info.use_fp8_w8a8,
            use_int8_w8a8=quant_info.use_int8_w8a8,
            use_int8_w8a16=quant_info.use_int8_w8a16,
            use_int4_w4a16=quant_info.use_int4_w4a16,
            per_channel_quant=quant_info.per_channel_quant,
            w1_scale=quant_info.w13_scale,
            w2_scale=quant_info.w2_scale,
            w1_zp=quant_info.w13_zp,
            w2_zp=quant_info.w2_zp,
            a1_scale=quant_info.a13_scale,
            a2_scale=quant_info.a2_scale,
            block_shape=quant_info.block_shape,
            activation=self.config.activation,
            is_gated=self.config.is_gated,
            no_combine=self.config.no_combine,
            no_combine_keep_router_weight=self.config.no_combine_keep_router_weight,
            inplace=self.config.inplace,
            apply_router_weight_on_input=self.config.apply_router_weight_on_input,
            routed_scaling_factor=self.config.routed_scaling_factor,
            gemm1_alpha=self.config.gemm1_alpha,
            gemm1_limit=self.config.gemm1_clamp_limit,
            filter_expert=filter_expert,
            hooks=hooks,
            swiglu_limit=self.config.swiglu_limit,
            fuse_swiglu_interleaved=quant_info.fuse_swiglu_interleaved,
            w2_block_shape=quant_info.w2_block_shape,
        )

        return TritonRunnerOutput(hidden_states=out)

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.TRITON




_SM89_P1_MOE_EXT = None


def _get_sm89_p1_moe_ext():
    global _SM89_P1_MOE_EXT
    if _SM89_P1_MOE_EXT is None:
        from sglang.srt.layers.sm89_qwen4_ext import load_sm89_ext

        _SM89_P1_MOE_EXT = load_sm89_ext("p1")
    return _SM89_P1_MOE_EXT


def _can_use_sm89_moe_gemv(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    quant_info: "TritonMoeQuantInfo",
    runner_config: MoeRunnerConfig,
) -> bool:
    if os.environ.get("SGLANG_QWEN4_SM89_MOE", "0") != "1":
        return False
    m = hidden_states.shape[0]
    if m == 0 or m > 16 or not hidden_states.is_cuda or hidden_states.dtype != torch.bfloat16:
        return False
    if (
        not quant_info.use_fp8_w8a8
        or quant_info.use_mxfp8
        or quant_info.b13 is not None
        or quant_info.b2 is not None
        or quant_info.fuse_swiglu_interleaved
        or quant_info.block_shape != [128, 128]
        or quant_info.w13_scale is None
        or quant_info.w2_scale is None
    ):
        return False
    if (
        runner_config.activation != "silu"
        or not runner_config.is_gated
        or runner_config.no_combine
        or runner_config.apply_router_weight_on_input
        or runner_config.routed_scaling_factor not in (None, 1.0)
        or runner_config.swiglu_limit is not None
        or runner_config.gemm1_alpha is not None
        or runner_config.gemm1_clamp_limit is not None
    ):
        return False
    w1 = quant_info.w13_weight
    w2 = quant_info.w2_weight
    return (
        w1.shape == (256, 1024, 2048)
        and w2.shape == (256, 2048, 512)
        and topk_ids.shape[1] == 8
    )


@register_fused_func("none", "triton")
def fused_experts_none_to_triton(
    dispatch_output: StandardDispatchOutput,
    quant_info: TritonMoeQuantInfo,
    runner_config: MoeRunnerConfig,
) -> StandardCombineInput:
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

    if quant_info.use_mxfp8 and is_hip() and is_gfx95_supported():
        from sglang.kernels.ops.moe.mxfp8_moe_amd_gfx95 import (
            fused_experts_mxfp8,
        )

        topk_weights, topk_ids, _ = dispatch_output.topk_output
        output = fused_experts_mxfp8(
            hidden_states=dispatch_output.hidden_states,
            w1=quant_info.w13_weight,
            w2=quant_info.w2_weight,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            w1_scale=quant_info.w13_scale,
            w2_scale=quant_info.w2_scale,
            b1=quant_info.b13,
            b2=quant_info.b2,
            activation=runner_config.activation,
            is_gated=runner_config.is_gated,
            no_combine=runner_config.no_combine,
            inplace=runner_config.inplace,
            apply_router_weight_on_input=runner_config.apply_router_weight_on_input,
            routed_scaling_factor=runner_config.routed_scaling_factor,
            gemm1_alpha=runner_config.gemm1_alpha,
            gemm1_limit=runner_config.gemm1_clamp_limit,
            swiglu_limit=runner_config.swiglu_limit,
            gate_up_interleaved=runner_config.gate_up_interleaved,
            sanitize_topk_ids=_topk_ids_may_be_nonlocal(runner_config),
        )
    else:
        if quant_info.use_mxfp8 and is_cuda():
            raise NotImplementedError(
                "Triton MoE runner does not support NVIDIA MXFP8; use "
                "--moe-runner-backend deep_gemm (or flashinfer_trtllm/cutlass)."
            )
        from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
            fused_experts,
        )

        # SGLANG_OPT_MOE_QUANT_ONCE: use the caller's pre-quantized activation
        # (per-token-group-128 fp8 q + scales) instead of re-quantizing inside
        # invoke_fused_moe_kernel.
        pre_quant = dispatch_output.hidden_states_pre_quant
        if pre_quant is not None:
            a1_q, a1_scale = pre_quant
        else:
            a1_q, a1_scale = None, quant_info.a13_scale

        topk_weights, topk_ids, _ = dispatch_output.topk_output
        if _can_use_sm89_moe_gemv(
            dispatch_output.hidden_states, topk_ids, quant_info, runner_config
        ):
            hs = dispatch_output.hidden_states
            hs_c = hs if hs.is_contiguous() else hs.contiguous()
            tw = topk_weights if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()) else topk_weights.to(torch.float32).contiguous()
            ti = topk_ids if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()) else topk_ids.to(torch.int32).contiguous()
            # SM89-P2-MOE-8TOK (0-spill single-pass W1 for skewed B=1 M=2..8, 1.20x!)
            _p2f = None
            if (
                os.environ.get("SGLANG_QWEN4_SM89_MOE_8TOK", "0") == "1"
                and 2 <= hs_c.shape[0] <= 8
                and quant_info.w13_weight.shape == (256, 1024, 2048)
                and quant_info.w2_weight.shape == (256, 2048, 512)
                and ti.shape[1] == 8
            ):
                from sglang.srt.layers.sm89_qwen4_p5_helpers import get_p2_final_ext
                _p2f = get_p2_final_ext()
            # SM89-P5-MOE-V5
            _p5 = None
            if _p2f is None and os.environ.get("SGLANG_QWEN4_SM89_MOE_V5", "0") == "1":
                from sglang.srt.layers.sm89_qwen4_p5_helpers import get_p5_ext
                _p5 = get_p5_ext()
            if _p2f is not None:
                if not getattr(_p2f, "_sm89_p2_8tok_logged", False):
                    _p2f._sm89_p2_8tok_logged = True
                    print(f"[SM89-P2] FP8 MoE 8-tok decode active! M={hs_c.shape[0]}", flush=True)
                out_sm89 = _p2f.moe_decode_v5_8tok(
                    hs_c,
                    quant_info.w13_weight,
                    quant_info.w13_scale,
                    quant_info.w2_weight,
                    quant_info.w2_scale,
                    tw,
                    ti,
                )
            elif _p5 is not None:
                out_sm89 = _p5.moe_decode_v5(
                    hs_c,
                    quant_info.w13_weight,
                    quant_info.w13_scale,
                    quant_info.w2_weight,
                    quant_info.w2_scale,
                    tw,
                    ti,
                )
            else:
                ext = _get_sm89_p1_moe_ext()
                out_sm89 = ext.moe_decode_gemv_small_m(
                    hs_c,
                    quant_info.w13_weight,
                    quant_info.w13_scale,
                    quant_info.w2_weight,
                    quant_info.w2_scale,
                    tw,
                    ti,
                )
            if runner_config.inplace:
                hs.copy_(out_sm89)
                output = hs
            else:
                output = out_sm89
            return StandardCombineInput(hidden_states=output)

        # SM89-P0-FP8-MOE-PF (0-spill mma.m16n8k32.e4m3 BK=128 fused SiLU+FP8-quant!)
        if (
            os.environ.get("SGLANG_QWEN4_SM89_FP8_MOE_PF", "0") == "1"
            and dispatch_output.hidden_states.is_cuda
            and dispatch_output.hidden_states.dtype == torch.bfloat16
            and dispatch_output.hidden_states.dim() == 2
            and dispatch_output.hidden_states.shape[0]
            >= int(os.environ.get("SGLANG_QWEN4_SM89_FP8_MOE_PF_MIN_M", "80"))
            and quant_info.use_fp8_w8a8
            and not quant_info.use_mxfp8
            and quant_info.b13 is None
            and quant_info.b2 is None
            and not quant_info.per_channel_quant
            and not quant_info.fuse_swiglu_interleaved
            and quant_info.block_shape == [128, 128]
            and (quant_info.w2_block_shape is None or quant_info.w2_block_shape == [128, 128])
            and runner_config.activation == "silu"
            and runner_config.is_gated
            and not runner_config.no_combine
            and not runner_config.apply_router_weight_on_input
            and runner_config.routed_scaling_factor is None
            and runner_config.gemm1_alpha is None
            and runner_config.swiglu_limit is None
            and quant_info.w13_weight.shape == (256, 1024, 2048)
            and quant_info.w2_weight.shape == (256, 2048, 512)
            and quant_info.w13_weight.is_contiguous()
            and quant_info.w2_weight.is_contiguous()
            and quant_info.w13_scale is not None
            and quant_info.w2_scale is not None
            and quant_info.w13_scale.is_contiguous()
            and quant_info.w2_scale.is_contiguous()
            and topk_ids.shape[1] == 8
        ):
            from sglang.srt.layers.sm89_qwen4_p5_helpers import get_fp8_moe_pf_ext
            _pf = get_fp8_moe_pf_ext()
            if _pf is not None:
                hs = dispatch_output.hidden_states
                _m = hs.shape[0]
                hs_c = hs if hs.is_contiguous() else hs.contiguous()
                tw = topk_weights if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()) else topk_weights.to(torch.float32).contiguous()
                ti = topk_ids if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()) else topk_ids.to(torch.int32).contiguous()
                _pa1q, _pa1s = None, None
                if (
                    a1_q is not None
                    and a1_scale is not None
                    and a1_q.shape == (_m, 2048)
                    and a1_q.dtype == torch.float8_e4m3fn
                    and a1_q.is_contiguous()
                    and a1_scale.shape == (_m, 16)
                    and a1_scale.dtype == torch.float32
                    and a1_scale.is_contiguous()
                ):
                    _pa1q, _pa1s = a1_q, a1_scale
                _epi_mode = int(os.environ.get("SGLANG_QWEN4_SM89_FP8_MOE_PF_EPI", "1"))
                if not getattr(_pf, "_sm89_p0_moe_logged", False):
                    _pf._sm89_p0_moe_logged = True
                    print(f"[SM89-P0] FP8 MoE Prefill/M>=80 active! M={_m} pre_quant={_pa1q is not None} epi={_epi_mode}", flush=True)
                from sglang.srt.layers import sm89_qwen4_p5_helpers as _p5h
                _sh_out, _sh_gw = None, None
                _slot = getattr(_p5h, "_SM89_PENDING_SHARED_ADD", None)
                if (
                    _slot is not None
                    and not _slot[2]
                    and not torch.cuda.is_current_stream_capturing()
                    and _slot[0].shape == (_m, 2048)
                    and _slot[1].numel() == 2048
                ):
                    _sh_out, _sh_gw = _slot[0], _slot[1]
                    _slot[2] = True
                out_pf = _pf.moe_prefill_fp8_v5(
                    hs_c,
                    quant_info.w13_weight,
                    quant_info.w13_scale,
                    quant_info.w2_weight,
                    quant_info.w2_scale,
                    tw,
                    ti,
                    _pa1q,
                    _pa1s,
                    _epi_mode,
                    0,
                    _sh_out,
                    _sh_gw,
                )
                if runner_config.inplace:
                    hs.copy_(out_pf)
                    output = hs
                else:
                    output = out_pf
                return StandardCombineInput(hidden_states=output)

        output = fused_experts(
            hidden_states=dispatch_output.hidden_states,
            w1=quant_info.w13_weight,
            w2=quant_info.w2_weight,
            topk_output=dispatch_output.topk_output,
            moe_runner_config=runner_config,
            b1=quant_info.b13,
            b2=quant_info.b2,
            use_fp8_w8a8=quant_info.use_fp8_w8a8,
            use_int8_w8a8=quant_info.use_int8_w8a8,
            use_int8_w8a16=quant_info.use_int8_w8a16,
            use_int4_w4a16=quant_info.use_int4_w4a16,
            per_channel_quant=quant_info.per_channel_quant,
            w1_scale=quant_info.w13_scale,
            w2_scale=quant_info.w2_scale,
            w1_zp=quant_info.w13_zp,
            w2_zp=quant_info.w2_zp,
            a1_scale=a1_scale,
            a2_scale=quant_info.a2_scale,
            block_shape=quant_info.block_shape,
            a1_q=a1_q,
            fuse_swiglu_interleaved=quant_info.fuse_swiglu_interleaved,
            w2_block_shape=quant_info.w2_block_shape,
        )

    return StandardCombineInput(
        hidden_states=output,
    )


@register_pre_permute("standard", "triton")
def pre_permute_standard_to_triton(
    dispatch_output: StandardDispatchOutput,
    quant_info: TritonMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> TritonRunnerInput:

    # Registered fallback for format-conversion tests and examples.

    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
        _prepare_fused_moe_run,
    )
    from sglang.srt.layers.moe.topk import TopKOutputChecker

    hidden_states, topk_output = (
        dispatch_output.hidden_states,
        dispatch_output.topk_output,
    )

    assert TopKOutputChecker.format_is_standard(topk_output)

    (
        config,
        down_config,
        down_moe_use_tma,
        up_moe_use_tma,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
    ) = _prepare_fused_moe_run(
        hidden_states,
        quant_info.w13_weight,
        quant_info.w2_weight,
        topk_output.topk_ids,
        use_fp8_w8a8=quant_info.use_fp8_w8a8,
        use_int8_w8a8=quant_info.use_int8_w8a8,
        use_int8_w8a16=quant_info.use_int8_w8a16,
        use_int4_w4a16=quant_info.use_int4_w4a16,
        per_channel_quant=quant_info.per_channel_quant,
        block_shape=quant_info.block_shape,
        w2_block_shape=quant_info.w2_block_shape,
    )

    running_state["config"] = config
    running_state["down_config"] = down_config
    running_state["down_moe_use_tma"] = down_moe_use_tma
    running_state["up_moe_use_tma"] = up_moe_use_tma

    return TritonRunnerInput(
        hidden_states=hidden_states,
        topk_weights=topk_output.topk_weights,
        topk_ids=topk_output.topk_ids,
        sorted_token_ids=sorted_token_ids,
        expert_ids=expert_ids,
        num_tokens_post_padded=num_tokens_post_padded,
    )


@register_post_permute("triton", "standard")
def post_permute_triton_to_standard(
    runner_output: TritonRunnerOutput,
    quant_info: TritonMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> StandardCombineInput:

    # Registered fallback for format-conversion tests and examples.

    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

    return StandardCombineInput(
        hidden_states=runner_output.hidden_states,
    )
