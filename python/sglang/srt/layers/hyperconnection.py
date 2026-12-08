import os
from functools import lru_cache
from typing import Optional

import msgspec
import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.ops.gemm.hc_mix import fused_hc_mix, fused_hc_mix_supported
from sglang.srt.layers.hc_mix_flydsl import (
    flydsl_hc_mix_supported,
    flydsl_hc_mix_weights_supported,
    weight_cache_key,
)
from sglang.srt.utils import is_npu

_is_npu = is_npu()

_SM89_P3_HC_EXT = None
_SM89_P3_HC_CHECKED = False


def _get_sm89_p3_hc_ext():
    global _SM89_P3_HC_EXT, _SM89_P3_HC_CHECKED
    if _SM89_P3_HC_CHECKED:
        return _SM89_P3_HC_EXT
    _SM89_P3_HC_CHECKED = True
    import os
    if os.environ.get("SGLANG_QWEN4_SM89_HC", "0") != "1":
        return None
    if _is_npu:
        return None
    from sglang.srt.layers.sm89_qwen4_ext import load_sm89_ext
    _SM89_P3_HC_EXT = load_sm89_ext("p3")
    return _SM89_P3_HC_EXT


class _SM89PreGates:
    __slots__ = ("gates",)

    def __init__(self, gates: torch.Tensor):
        self.gates = gates


class _SM89HCPrepared:
    __slots__ = ("normed", "gates", "mixed")

    def __init__(
        self,
        normed: Optional[torch.Tensor] = None,
        gates: Optional[_SM89PreGates] = None,
        mixed: Optional[torch.Tensor] = None,
    ):
        self.normed = normed
        self.gates = gates
        self.mixed = mixed


_SM89_HC_L2_SCRATCH: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def _get_sm89_hc_l2_scratch(device: torch.device, slice_m: int = 2048):
    key = device.index if device.index is not None else 0
    bufs = _SM89_HC_L2_SCRATCH.get(key)
    if bufs is None or bufs[0].shape[0] < slice_m:
        s_norm = torch.empty((slice_m, 8192), device=device, dtype=torch.bfloat16)
        s_h = torch.empty((slice_m, 256), device=device, dtype=torch.bfloat16)
        bufs = (s_norm, s_h)
        _SM89_HC_L2_SCRATCH[key] = bufs
    return bufs


@lru_cache(None)
def _hc_gate_stream(device: int) -> torch.cuda.Stream:
    return torch.cuda.Stream(device=device)


class HyperConnectionConfig(msgspec.Struct, frozen=True):
    hc_count: int = 4
    hidden_size: int = 64
    params_dtype: torch.dtype = torch.bfloat16
    mtp_hc: bool = False
    hc_lowrank: int = 16
    rms_norm_eps: float = 1e-6
    hc_per_branch_norm: bool = False


class GroupedGemmaRMSNorm(nn.Module):
    def __init__(
        self, hidden_size: int, eps: float = 1e-6, group_size: Optional[int] = None
    ):
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(
                f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size})"
            )
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.variance_epsilon = eps
        self.group_size = group_size
        self.weight.weight_loader = self._weight_loader
        # The JIT kernel requires group_size to be a multiple of 512; this is
        # init-static, so resolve it once here (device/dtype stay per-call).
        effective_group_size = group_size if group_size is not None else hidden_size
        self._jit_group_size = (
            effective_group_size if effective_group_size % 512 == 0 else None
        )

    def _weight_loader(self, param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        assert param.size() == loaded_weight.size()
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _is_npu:
            from sgl_kernel_npu.operators.norm import grouped_gemma_rmsnorm

            return grouped_gemma_rmsnorm(
                x, self.weight, self.group_size, self.variance_epsilon
            )
        if (
            self._jit_group_size is not None
            and x.is_cuda
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            from sglang.kernels.ops.layernorm.grouped_gemma_rmsnorm import (
                grouped_gemma_rmsnorm,
            )

            return grouped_gemma_rmsnorm(
                x, self.weight, self._jit_group_size, self.variance_epsilon
            )
        input_dtype = x.dtype
        x_float = x.float()
        if self.group_size is None:
            variance = x_float.pow(2).mean(dim=-1, keepdim=True)
            x_norm = x_float * torch.rsqrt(variance + self.variance_epsilon)
        else:
            x_grouped = x_float.reshape(
                *x_float.shape[:-1],
                x_float.shape[-1] // self.group_size,
                self.group_size,
            )
            variance = x_grouped.pow(2).mean(dim=-1, keepdim=True)
            x_norm = (
                x_grouped * torch.rsqrt(variance + self.variance_epsilon)
            ).flatten(-2)
        return (x_norm * (1.0 + self.weight.float())).to(input_dtype)


class GatedResidual(nn.Module):
    def __init__(
        self,
        config: HyperConnectionConfig,
        use_mix: bool = True,
        use_combine: bool = True,
        role: Optional[str] = None,
    ):
        super().__init__()

        self.config = config
        self.hc_count = config.hc_count
        if config.mtp_hc and role is not None and "mtp" in role:
            self.hc_count = self.hc_count + 1
        self.hidden_size = config.hidden_size
        self.params_dtype = config.params_dtype

        norm_dim = (
            self.config.hidden_size * self.hc_count
            if self.config.hc_per_branch_norm
            else self.config.hidden_size
        )
        norm_group_size = (
            self.config.hidden_size if self.config.hc_per_branch_norm else None
        )
        self.hc_norm = GroupedGemmaRMSNorm(
            norm_dim, eps=self.config.rms_norm_eps, group_size=norm_group_size
        )

        if use_mix:
            self.input_mix_weight_down = nn.Linear(
                self.hidden_size * self.hc_count,
                self.config.hc_lowrank,
                bias=False,
                dtype=config.params_dtype,
            )
            self.input_mix_weight_up = nn.Linear(
                self.config.hc_lowrank,
                self.hc_count * self.hidden_size,
                bias=False,
                dtype=config.params_dtype,
            )
            lowrank = self.config.hc_lowrank
            self._jit_mix_ok = (
                not _is_npu
                and torch.cuda.is_available()
                # The CuTe split-K pair is tcgen05 (sm_100 family) only.
                and torch.cuda.get_device_capability()[0] == 10
                and (self.hc_count * self.hidden_size) % 2048 == 0
                and self.hidden_size % 8 == 0
                and lowrank > 0
                and lowrank % 8 == 0
            )
            self._mix_up_weight_padded = None
            # Resolved on the first mix(), once the weights are final.
            self._mix_flydsl_ok = None
            self._mix_flydsl_weights = None
            self._mix_flydsl_weight_key = None

        self._gate_stream = None
        if use_combine:
            self.block_inject_weight = nn.Linear(
                self.hidden_size * self.hc_count,
                self.hc_count,
                bias=False,
                dtype=config.params_dtype,
            )
            # hc_combine rejects other shapes; device and dtype are checked per call.
            self._jit_combine_ok = (
                self.hidden_size % 8 == 0
                and (self.hc_count * self.hidden_size) % 2048 == 0
            )
            vecs = self.hc_count * self.hidden_size // 8
            self._split_combine_ok = (
                self._jit_combine_ok
                and vecs % (8 * 160) == 0
                and (self.hidden_size // 8) % (vecs // 8) == 0
            )
            if (
                self.hc_count == 4
                and self.hidden_size == 2560
                and config.hc_per_branch_norm
                and config.params_dtype == torch.bfloat16
                and torch.cuda.is_available()
                and torch.cuda.get_device_capability()[0] == 10
            ):
                # Create before graph capture; all layers on a device share it.
                self._gate_stream = _hc_gate_stream(torch.cuda.current_device())

        def _mix_compute(
            hyper_input_normed: torch.Tensor,
            input_mix_weight_down: torch.Tensor,
            input_mix_weight_up: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            input_mix_weight = F.silu(
                F.linear(hyper_input_normed, input_mix_weight_down) / hc
            )
            input_mix_weight = F.linear(input_mix_weight, input_mix_weight_up)
            input_mix_weight = torch.sigmoid(input_mix_weight)
            input_mix_weight = input_mix_weight.unflatten(-1, (hc, hs))
            output = (
                input_mix_weight * hyper_input_normed.unflatten(-1, (hc, hs))
            ).mean(dim=-2)
            return output

        def _combine_compute(
            block_output: torch.Tensor,
            residual: torch.Tensor,
            normed_residual: torch.Tensor,
            block_inject_weight: torch.Tensor,
            hc: int,
            hs: int,
        ) -> torch.Tensor:
            R = residual.unflatten(-1, (hc, hs))
            block_inject_weight_out = 2 * torch.sigmoid(
                F.linear(normed_residual, block_inject_weight) / hc
            )
            injection = block_output.unsqueeze(-2) * block_inject_weight_out.unsqueeze(
                -1
            )
            return (R + injection).flatten(-2)

        # With PyTorch 2.10.0+cpu and torch_npu 2.10.0, multi-rank cached
        # restarts can fail in Inductor's timeout-extension helper with
        # "No backend type associated with device type npu".
        # Disable torch.compile on NPU; NPU graph capture remains unchanged.
        # TODO: Re-enable after both fresh-cache and cached-restart tests pass
        # on NPU with compatible dependencies.
        self._mix_compute = torch.compile(_mix_compute, disable=_is_npu)
        self._combine_compute = torch.compile(_combine_compute, disable=_is_npu)

    # SM89-P5-HC-PREPARE
    @torch.no_grad()
    def prepare_sm89_fp8_mix(self) -> bool:
        if (
            _is_npu
            or not hasattr(self, "input_mix_weight_down")
            or not hasattr(self, "input_mix_weight_up")
            or self.hc_count != 4
            or self.hidden_size != 2048
            or self.config.hc_lowrank != 256
        ):
            return False
        wd = self.input_mix_weight_down.weight
        wu = self.input_mix_weight_up.weight
        if not wd.is_cuda or wd.dtype != torch.bfloat16 or wu.dtype != torch.bfloat16:
            return False
        if wd.numel() == 0 or wu.numel() == 0:
            return False
        from sglang.srt.layers.sm89_qwen4_p5_helpers import (
            get_p5_hc_ext,
            get_p5t_ext,
            quantize_per_channel_mse_fp8,
        )
        if get_p5t_ext() is None or get_p5_hc_ext() is None:
            return False
        wd_fp8, ws_d = quantize_per_channel_mse_fp8(wd.data, max_val=448.0)
        wu_fp8, ws_u = quantize_per_channel_mse_fp8(wu.data, max_val=16.0)
        self._sm89_w_down_fp8 = wd_fp8
        self._sm89_ws_down = ws_d
        self._sm89_w_down_fp8_t = wd_fp8.t()
        self._sm89_ws_down_col = ws_d.view(1, -1)
        self._sm89_w_up_fp8 = wu_fp8
        self._sm89_ws_up = ws_u
        self._sm89_hc_fp8_ready = True
        # Free BF16 mix weights immediately (+335 MB VRAM across 81 layers!)
        dev = wd.device
        self.input_mix_weight_down.weight = nn.Parameter(
            torch.empty(0, dtype=torch.bfloat16, device=dev), requires_grad=False
        )
        self.input_mix_weight_up.weight = nn.Parameter(
            torch.empty(0, dtype=torch.bfloat16, device=dev), requires_grad=False
        )
        return True

    def _flydsl_mix_ok(self) -> bool:
        if self._mix_flydsl_ok is None:
            self._mix_flydsl_ok = flydsl_hc_mix_weights_supported(
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
            )
        return self._mix_flydsl_ok

    def mix(
        self,
        hyper_input: torch.Tensor,
        normalized_input: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]:
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        if hyper_input.shape[0] == 0:
            mixed_input = hyper_input.new_empty(
                (*hyper_input.shape[:-1], self.hidden_size), dtype=self.params_dtype
            )
            return mixed_input, (hyper_input, hyper_input, None)

        _sm89_pre_gates = None
        if isinstance(normalized_input, _SM89HCPrepared):
            if (
                normalized_input.mixed is not None
                and normalized_input.mixed.shape[0] == hyper_input.shape[0]
            ):
                return normalized_input.mixed, (
                    hyper_input,
                    normalized_input.normed,
                    normalized_input.gates,
                )
            _sm89_pre_gates = normalized_input.gates
            normalized_input = normalized_input.normed

        if normalized_input is not None:
            assert self.config.hc_per_branch_norm
            assert normalized_input.shape == hyper_input.shape
            hyper_input_normed = normalized_input
        elif self.config.hc_per_branch_norm:
            hyper_input_normed = self.hc_norm(hyper_input)
        else:
            hyper_input_normed = self.hc_norm(
                hyper_input.unflatten(-1, (self.hc_count, self.hidden_size))
            ).flatten(-2)
        if _is_npu:
            from sgl_kernel_npu.operators.hyper_conn import hc_mix

            mixed_input = hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif (
            self._jit_mix_ok
            and hyper_input_normed.is_cuda
            and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
            and hyper_input_normed.shape[0] <= 24
        ):
            from sglang.kernels.ops.gemm.hc_mix_splitk import (
                hc_mix,
                permute_pad_up_weight,
            )

            if self._mix_up_weight_padded is None:
                self._mix_up_weight_padded = permute_pad_up_weight(
                    self.input_mix_weight_up.weight, self.hc_count
                )
            mixed_input = hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight.data,
                self._mix_up_weight_padded,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        elif flydsl_hc_mix_supported(hyper_input_normed, self._flydsl_mix_ok()):
            from aiter.ops.flydsl.hc_mix import hc_mix, pack_hc_weights

            down = self.input_mix_weight_down.weight
            up = self.input_mix_weight_up.weight
            key = weight_cache_key(down, up)
            if self._mix_flydsl_weight_key != key:
                self._mix_flydsl_weights = pack_hc_weights(down, up, self.hc_count)
                self._mix_flydsl_weight_key = key
            mixed_input = hc_mix(hyper_input_normed, *self._mix_flydsl_weights).to(
                self.params_dtype
            )
        elif (
            getattr(self, "_sm89_hc_fp8_ready", False)
            and hyper_input_normed.is_cuda
            and hyper_input_normed.dtype == torch.bfloat16
        ):
            # SM89-P5-HC-MIX-FP8
            from sglang.srt.layers.sm89_qwen4_p5_helpers import get_p5_hc_ext, get_p5t_ext
            _xn = hyper_input_normed if hyper_input_normed.is_contiguous() else hyper_input_normed.contiguous()
            _m = _xn.shape[0]
            if _m <= 8:
                # SM89-P7-HC-V4 / SM89-P6-HC-V2
                import os as _os
                from sglang.srt.layers.sm89_qwen4_p5_helpers import get_p6_ext, get_p7_ext
                _p7 = get_p7_ext() if _os.environ.get("SGLANG_QWEN4_SM89_HC_V4", "0") == "1" else None
                _p6 = get_p6_ext() if (_p7 is None and _os.environ.get("SGLANG_QWEN4_SM89_HC_V2", "0") == "1") else None
                if _p7 is not None:
                    if not getattr(_p7, "_logged_hc_v4", False):
                        _p7._logged_hc_v4 = True
                        import logging as _lg
                        _lg.getLogger(__name__).info("[SM89-P7] HC Mix FP8 v4 (512-CTA 4-Branch-Packed) active!")
                    mixed_input = _p7.hc_mix_fp8_tc_small_m_v4(
                        _xn,
                        self._sm89_w_down_fp8,
                        self._sm89_ws_down,
                        self._sm89_w_up_fp8,
                        self._sm89_ws_up,
                        0,
                    )
                elif _p6 is not None:
                    mixed_input = _p6.hc_mix_fp8_tc_small_m_v2(
                        _xn,
                        self._sm89_w_down_fp8,
                        self._sm89_ws_down,
                        self._sm89_w_up_fp8,
                        self._sm89_ws_up,
                    )
                else:
                    mixed_input = get_p5t_ext().hc_mix_fp8_tc_small_m(
                        _xn,
                        self._sm89_w_down_fp8,
                        self._sm89_ws_down,
                        self._sm89_w_up_fp8,
                        self._sm89_ws_up,
                    )
            else:
                _fp8_pair = getattr(hyper_input_normed, "_sm89_fp8_pair", None)
                if _fp8_pair is not None and _fp8_pair[0].shape == _xn.shape:
                    _xf, _xs = _fp8_pair
                else:
                    from sgl_kernel import sgl_per_token_quant_fp8
                    _xf = torch.empty(_xn.shape, device=_xn.device, dtype=torch.float8_e4m3fn)
                    _xs = torch.empty((_m, 1), device=_xn.device, dtype=torch.float32)
                    sgl_per_token_quant_fp8(_xn, _xf, _xs)
                if _m >= 128:
                    _h = torch._scaled_mm(
                        _xf,
                        self._sm89_w_down_fp8_t,
                        scale_a=_xs,
                        scale_b=self._sm89_ws_down_col,
                        out_dtype=torch.bfloat16,
                        use_fast_accum=True,
                    )
                else:
                    from sgl_kernel import fp8_scaled_mm
                    _h = fp8_scaled_mm(
                        _xf,
                        self._sm89_w_down_fp8_t,
                        _xs,
                        self._sm89_ws_down_col,
                        torch.bfloat16,
                    )
                mixed_input = get_p5_hc_ext().hc_mix_up_fuse_fp8_prefill(
                    _h, self._sm89_w_up_fp8, self._sm89_ws_up, _xn
                )
        # SM89-HC-DEC-V6: 256-CTA single-launch persistent Swap-AB TC for M<=16 (1.09-2.50x!)
        elif (
            os.environ.get("SGLANG_QWEN4_SM89_HC_DEC_V6", "0") == "1"
            and self.hc_count == 4
            and self.hidden_size == 2048
            and self.config.hc_lowrank == 256
            and 0 < hyper_input_normed.shape[0] <= 16
            and hyper_input_normed.is_cuda
            and hyper_input_normed.dtype == torch.bfloat16
            and self.input_mix_weight_down.weight.dtype == torch.bfloat16
            and self.input_mix_weight_up.weight.dtype == torch.bfloat16
            and (p2f_ext := __import__("sglang.srt.layers.sm89_qwen4_p5_helpers", fromlist=["get_p2_final_ext"]).get_p2_final_ext()) is not None
        ):
            if not getattr(p2f_ext, "_sm89_hc_v6_logged", False):
                p2f_ext._sm89_hc_v6_logged = True
                print(f"[SM89-P2] HC Mix 256-CTA persistent v6 active! M={hyper_input_normed.shape[0]}", flush=True)
            mixed_input = p2f_ext.hc_mix_tc_v6(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
            )
        elif (
            self.hc_count == 4
            and self.hidden_size == 2048
            and self.config.hc_lowrank == 256
            and hyper_input_normed.shape[0] >= int(os.environ.get("SGLANG_QWEN4_SM89_HC_MIN_M", "128"))
            and hyper_input_normed.is_cuda
            and hyper_input_normed.dtype == torch.bfloat16
            and self.input_mix_weight_down.weight.dtype == torch.bfloat16
            and self.input_mix_weight_up.weight.dtype == torch.bfloat16
            and (sm89_ext := _get_sm89_p3_hc_ext()) is not None
        ):
            import os as _os
            if (
                hyper_input_normed.shape[0] >= 4096
                and hasattr(sm89_ext, "sm89_hc_mix_up_fuse")
                and _os.environ.get("SGLANG_QWEN4_SM89_BF16_LT", "0") == "1"
            ):
                from sglang.srt.layers.sm89_qwen4_p5_helpers import get_bf16_lt_v2_ext, get_p8_bf16_ext
                _lt2 = get_bf16_lt_v2_ext() if _os.environ.get("SGLANG_QWEN4_SM89_BF16_LT_V2", "0") == "1" else None
                _p8b = get_p8_bf16_ext() if _lt2 is None else None
                if _lt2 is not None or _p8b is not None:
                    _h = (
                        _lt2.bf16_lt_linear_v2(hyper_input_normed, self.input_mix_weight_down.weight)
                        if _lt2 is not None
                        else _p8b.bf16_lt_linear(hyper_input_normed, self.input_mix_weight_down.weight)
                    )
                    mixed_input = sm89_ext.sm89_hc_mix_up_fuse(
                        _h, self.input_mix_weight_up.weight, hyper_input_normed
                    )
                else:
                    mixed_input = sm89_ext.sm89_hc_mix(
                        hyper_input_normed,
                        self.input_mix_weight_down.weight,
                        self.input_mix_weight_up.weight,
                    )
            else:
                mixed_input = sm89_ext.sm89_hc_mix(
                    hyper_input_normed,
                    self.input_mix_weight_down.weight,
                    self.input_mix_weight_up.weight,
                )
        elif fused_hc_mix_supported(
            hyper_input_normed,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
        ):
            mixed_input = fused_hc_mix(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        else:
            mixed_input = self._mix_compute(
                hyper_input_normed,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)
        partials = None
        stream = self._gate_stream
        if (
            stream is not None
            and hyper_input.shape[0] == 1
            and hyper_input.dtype == torch.bfloat16
            and not torch.compiler.is_compiling()
        ):
            from sglang.kernels.ops.elementwise.hc_combine_decode import hc_combine_gate

            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                partials = hc_combine_gate(
                    hyper_input_normed, self.block_inject_weight.weight
                )
            hyper_input_normed.record_stream(stream)
        if partials is None and _sm89_pre_gates is not None:
            partials = _sm89_pre_gates
        return mixed_input, (hyper_input, hyper_input_normed, partials)

    def combine_and_normalize(
        self,
        block_output: torch.Tensor,
        residuals: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
        next_norm: Optional[GroupedGemmaRMSNorm],
        next_hc: Optional["GatedResidual"] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Return the residual and its next HC normalization explicitly.

        The BF16 combine result is retained before calculating the next norm.
        Callers must only pass the norm when no PLE or other update intervenes.
        """
        hyper_input, hyper_input_normed, partials = residuals
        _sm89_cur_gates = None
        if isinstance(partials, _SM89PreGates):
            _sm89_cur_gates = partials.gates
            partials = None
        if (
            partials is None
            and self.hc_count == 4
            and self.hidden_size == 2048
            and block_output.is_cuda
            and block_output.dtype == torch.bfloat16
            and hyper_input.dtype == torch.bfloat16
            and (hyper_input_normed is None or hyper_input_normed.dtype == torch.bfloat16)
            and self.block_inject_weight.weight.dtype == torch.bfloat16
            and (
                next_norm is None
                or (
                    next_norm.group_size == self.hidden_size
                    and next_norm.weight.dtype == torch.bfloat16
                )
            )
            and not getattr(self, "_sm89_hc_fp8_ready", False)
            and os.environ.get("SGLANG_QWEN4_SM89_HC_OPT2A", "1") == "1"
            and (sm89_ext := _get_sm89_p3_hc_ext()) is not None
            and hasattr(sm89_ext, "sm89_hc_combine_and_norm_v2")
        ):
            _m = block_output.shape[0]
            _nw = next_norm.weight.contiguous() if next_norm is not None else None
            _eps = float(next_norm.variance_epsilon) if next_norm is not None else 1e-6
            _next_wi = (
                next_hc.block_inject_weight.weight.contiguous()
                if (
                    next_norm is not None
                    and next_hc is not None
                    and hasattr(next_hc, "block_inject_weight")
                    and next_hc.block_inject_weight.weight.dtype == torch.bfloat16
                )
                else None
            )
            # Opt-2A Path 1 (Prefill M >= 2048): L2-resident S=2048 fused combine+norm+next_gates+next_mix!
            if (
                _m >= 2048
                and _nw is not None
                and next_hc is not None
                and hasattr(next_hc, "input_mix_weight_down")
                and hasattr(next_hc, "input_mix_weight_up")
                and next_hc.hc_count == 4
                and next_hc.hidden_size == 2048
                and next_hc.config.hc_lowrank == 256
                and next_hc.input_mix_weight_down.weight.dtype == torch.bfloat16
                and next_hc.input_mix_weight_up.weight.dtype == torch.bfloat16
                and not getattr(next_hc, "_sm89_hc_fp8_ready", False)
                and not torch.cuda.is_current_stream_capturing()
            ):
                _ro, _mx, _ng = sm89_ext.sm89_hc_combine_norm_mix_sliced(
                    block_output,
                    hyper_input,
                    hyper_input_normed if _sm89_cur_gates is None else None,
                    self.block_inject_weight.weight if _sm89_cur_gates is None else None,
                    _sm89_cur_gates,
                    _next_wi,
                    _nw,
                    next_hc.input_mix_weight_down.weight,
                    next_hc.input_mix_weight_up.weight,
                    _eps,
                )
                return _ro, _SM89HCPrepared(
                    normed=None,
                    gates=(_SM89PreGates(_ng) if _ng is not None else None),
                    mixed=_mx,
                )
            # Opt-2A Path 2 (B=32 M=256 CUDA-Graph OR trailing PLE combine with pre-gates): Pregated NO-SLICE!
            if _m >= 192 or _sm89_cur_gates is not None:
                _bo_c = block_output if block_output.is_contiguous() else block_output.contiguous()
                _hi_c = hyper_input if hyper_input.is_contiguous() else hyper_input.contiguous()
                _nr_c = (
                    (hyper_input_normed if hyper_input_normed.is_contiguous() else hyper_input_normed.contiguous())
                    if (_sm89_cur_gates is None and hyper_input_normed is not None)
                    else None
                )
                _wi_c = self.block_inject_weight.weight.contiguous() if _sm89_cur_gates is None else None
                _ro, _no, _ng = sm89_ext.sm89_hc_combine_and_norm_v2(
                    _bo_c, _hi_c, _nr_c, _wi_c, _sm89_cur_gates, _next_wi, _nw, _eps, None, None, None, False
                )
                if _nw is None:
                    return _ro, None
                if _ng is not None:
                    return _ro, _SM89HCPrepared(normed=_no, gates=_SM89PreGates(_ng), mixed=None)
                return _ro, _no

        if (
            partials is None
            and self.hc_count == 4
            and self.hidden_size == 2048
            and block_output.is_cuda
            and block_output.dtype == torch.bfloat16
            and hyper_input.dtype == torch.bfloat16
            and hyper_input_normed.dtype == torch.bfloat16
            and self.block_inject_weight.weight.dtype == torch.bfloat16
            and (
                next_norm is None
                or (
                    next_norm.group_size == self.hidden_size
                    and next_norm.weight.dtype == torch.bfloat16
                )
            )
            and (sm89_ext := _get_sm89_p3_hc_ext()) is not None
        ):
            nw = next_norm.weight if next_norm is not None else None
            eps = float(next_norm.variance_epsilon) if next_norm is not None else 1e-6
            # SM89-P5-HC-COMBINE-QUANT: fuse per-row FP8 quant into combine+norm for M>32 (prefill & B=10 decode!)
            if (
                nw is not None
                and block_output.shape[0] > 32
                and getattr(self, "_sm89_hc_fp8_ready", False)
            ):
                from sglang.srt.layers.sm89_qwen4_p5_helpers import get_p5_hc_ext
                _p5_hc = get_p5_hc_ext()
                if _p5_hc is not None:
                    _res, _norm, _nfp8, _nsc = _p5_hc.hc_combine_norm_quant_fp8(
                        block_output,
                        hyper_input,
                        hyper_input_normed,
                        self.block_inject_weight.weight,
                        nw,
                        eps,
                    )
                    _norm._sm89_fp8_pair = (_nfp8, _nsc)
                    return _res, _norm
            return sm89_ext.sm89_hc_combine_and_norm(
                block_output,
                hyper_input,
                hyper_input_normed,
                self.block_inject_weight.weight,
                nw,
                eps,
            )
        if (
            partials is not None
            and next_norm is not None
            and next_norm.group_size == self.hidden_size
            and next_norm.weight.dtype == torch.bfloat16
            and block_output.dtype == torch.bfloat16
        ):
            from sglang.kernels.ops.elementwise.hc_combine_decode import (
                hc_combine_apply_norm,
            )

            current = torch.cuda.current_stream()
            current.wait_stream(self._gate_stream)
            partials.record_stream(current)
            return hc_combine_apply_norm(
                block_output,
                hyper_input,
                partials,
                next_norm.weight,
                next_norm.variance_epsilon,
            )
        return self.combine(block_output, residuals), None

    def combine(
        self,
        block_output: torch.Tensor,
        residuals: tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]],
    ) -> torch.Tensor:
        hyper_input, hyper_input_normed, partials = residuals
        if isinstance(partials, _SM89PreGates):
            sm89_ext = _get_sm89_p3_hc_ext()
            if sm89_ext is not None and hasattr(sm89_ext, "sm89_hc_combine_and_norm_v2"):
                _bo_c = block_output if block_output.is_contiguous() else block_output.contiguous()
                _hi_c = hyper_input if hyper_input.is_contiguous() else hyper_input.contiguous()
                _ro, _, _ = sm89_ext.sm89_hc_combine_and_norm_v2(
                    _bo_c, _hi_c, None, None, partials.gates, None, None, 1e-6, None, None, None, False
                )
                return _ro
            partials = None
        if partials is not None:
            from sglang.kernels.ops.elementwise.hc_combine_decode import (
                hc_combine_apply,
            )

            current = torch.cuda.current_stream()
            current.wait_stream(self._gate_stream)
            partials.record_stream(current)
            return hc_combine_apply(block_output, hyper_input, partials)
        assert hyper_input.shape[-1] == self.hc_count * self.hidden_size
        assert block_output.shape[-1] == self.hidden_size
        if block_output.shape[0] == 0:
            return hyper_input.to(self.params_dtype)

        if _is_npu:
            from sgl_kernel_npu.operators.hyper_conn import hc_combine

            return hc_combine(
                block_output,
                hyper_input,
                hyper_input_normed,
                self.block_inject_weight.weight,
                self.hc_count,
                self.hidden_size,
            ).to(self.params_dtype)

        # SM89 fast combine
        if (
            self.hc_count == 4
            and self.hidden_size == 2048
            and block_output.is_cuda
            and block_output.dtype == torch.bfloat16
            and hyper_input.dtype == torch.bfloat16
            and hyper_input_normed.dtype == torch.bfloat16
            and self.block_inject_weight.weight.dtype == torch.bfloat16
            and (sm89_ext := _get_sm89_p3_hc_ext()) is not None
        ):
            res_out, _ = sm89_ext.sm89_hc_combine_and_norm(
                block_output,
                hyper_input,
                hyper_input_normed,
                self.block_inject_weight.weight,
                None,
                1e-6,
            )
            return res_out

        if (
            self._jit_combine_ok
            and block_output.is_cuda
            and block_output.dtype in (torch.bfloat16, torch.float16)
            and hyper_input.dtype == block_output.dtype
            and hyper_input_normed.dtype == block_output.dtype
            and self.block_inject_weight.weight.dtype == block_output.dtype
        ):
            if self._split_combine_ok and block_output.shape[0] <= 32:
                from sglang.kernels.ops.elementwise.hc_combine import hc_combine_split

                return hc_combine_split(
                    block_output,
                    hyper_input,
                    hyper_input_normed,
                    self.block_inject_weight.weight.data,
                    self.hc_count,
                    self.hidden_size,
                )
            from sglang.kernels.ops.elementwise.hc_combine import hc_combine

            return hc_combine(
                block_output,
                hyper_input,
                hyper_input_normed,
                self.block_inject_weight.weight,
                self.hc_count,
                self.hidden_size,
            )

        updated_residuals = self._combine_compute(
            block_output,
            hyper_input,
            hyper_input_normed,
            self.block_inject_weight.weight,
            self.hc_count,
            self.hidden_size,
        ).to(self.params_dtype)
        return updated_residuals
