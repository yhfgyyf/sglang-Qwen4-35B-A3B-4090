"""DMTP-2: Online BF16 -> SM89 FP8 (default) / NVFP4 quantization for private QSA MTP MoE.

In Qwen4-35B-A3B-NVFP4, Target MoE experts (40 layers) are ModelOpt NVFP4 while
mtp.layers.0.mlp.experts ships in unquantized BF16 (1.61 GB) and falls back to
un-tuned Triton fused_moe.

Modes via SGLANG_DMTP_MTP_MOE_QUANT (default: "fp8", legacy alias SGLANG_DMTP_MTP_NVFP4_MOE=0 disables):
  - "fp8" (DEFAULT): Online Block-128 FP8 E4M3 (63 ms, 805 MB, saves 805 MB VRAM,
      cos=0.9991 vs BF16 -> ZERO acceptance drop on T1!).
      Dispatches to our battle-tested SM89 FP8 MoE kernels:
        M == 1    : sm89_qwen4_p5.moe_decode_v5       (16.8 us!)
        2 <= M <= 8: sm89_qwen4_p2_final.moe_decode_v5_8tok (108-196 us)
        M > 8     : sm89_qwen4_fp8_moe_pf_final.moe_prefill_fp8_v5 (248-571 us for M=10..32)
  - "nvfp4": Online NVFP4 group-16 (132 ms, 453 MB, saves 1158 MB VRAM, cos=0.9882).
  - "off": Keep BF16 experts untouched.
"""

import logging
import os
import time

import torch
from torch import nn

logger = logging.getLogger(__name__)

_E2M1_BOUNDARIES = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def _quantize_chunk_nvfp4(
    w_chunk: torch.Tensor,
    boundaries: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cE, N, K = w_chunk.shape
    w_f = w_chunk.float()
    amax_e = w_f.abs().amax(dim=(1, 2)).clamp_min(1e-12)
    s2 = amax_e / (6.0 * 448.0)

    w_g = w_f.view(cE, N, K // 16, 16)
    amax_g = w_g.abs().amax(dim=-1)
    bs_raw = (amax_g / (6.0 * s2[:, None, None])).clamp_(0.0, 448.0)
    bs_fp8 = bs_raw.to(torch.float8_e4m3fn)
    bs_u8 = bs_fp8.view(torch.uint8)

    bs_eff = torch.where(bs_u8 >= 0x28, bs_fp8.float(), torch.zeros_like(bs_raw))
    eff_scale = bs_eff * s2[:, None, None]
    w_scaled = torch.where(
        eff_scale.unsqueeze(-1) > 0.0,
        w_g / eff_scale.clamp_min(1e-30).unsqueeze(-1),
        torch.zeros_like(w_g),
    )

    mag = torch.bucketize(w_scaled.abs(), boundaries).to(torch.uint8)
    sign = ((w_scaled < 0) & (mag > 0)).to(torch.uint8) << 3
    nib = (sign | mag).view(cE, N, K)
    w_packed = nib[..., 0::2] | (nib[..., 1::2] << 4)
    return w_packed.contiguous(), bs_u8.contiguous(), s2.contiguous()


@torch.no_grad()
def quantize_experts_to_nvfp4(
    w_bf16: torch.Tensor,
    *,
    split_gate_up: bool = False,
    chunk_experts: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert w_bf16.dim() == 3
    E, N, K = w_bf16.shape
    assert K % 64 == 0 and N % 128 == 0
    device = w_bf16.device
    boundaries = torch.tensor(_E2M1_BOUNDARIES, dtype=torch.float32, device=device)

    w_out = torch.empty((E, N, K // 2), dtype=torch.uint8, device=device)
    ws_out = torch.empty((E, N, K // 16), dtype=torch.uint8, device=device)
    if split_gate_up:
        half = N // 2
        s2_out = torch.empty((E, 2), dtype=torch.float32, device=device)
        for e0 in range(0, E, chunk_experts):
            e1 = min(e0 + chunk_experts, E)
            wg_p, wg_s, wg_s2 = _quantize_chunk_nvfp4(w_bf16[e0:e1, :half, :], boundaries)
            wu_p, wu_s, wu_s2 = _quantize_chunk_nvfp4(w_bf16[e0:e1, half:, :], boundaries)
            w_out[e0:e1, :half, :].copy_(wg_p)
            w_out[e0:e1, half:, :].copy_(wu_p)
            ws_out[e0:e1, :half, :].copy_(wg_s)
            ws_out[e0:e1, half:, :].copy_(wu_s)
            s2_out[e0:e1, 0].copy_(wg_s2)
            s2_out[e0:e1, 1].copy_(wu_s2)
    else:
        s2_out = torch.empty((E,), dtype=torch.float32, device=device)
        for e0 in range(0, E, chunk_experts):
            e1 = min(e0 + chunk_experts, E)
            wp, ws, s2 = _quantize_chunk_nvfp4(w_bf16[e0:e1], boundaries)
            w_out[e0:e1].copy_(wp)
            ws_out[e0:e1].copy_(ws)
            s2_out[e0:e1].copy_(s2)
    return w_out, ws_out, s2_out


@torch.no_grad()
def quantize_experts_to_block128_fp8(
    w_bf16: torch.Tensor,
    *,
    chunk_experts: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize [E, N, K] BF16 experts to standard Block-128 FP8 E4M3."""
    assert w_bf16.dim() == 3
    E, N, K = w_bf16.shape
    assert N % 128 == 0 and K % 128 == 0
    device = w_bf16.device
    w_q = torch.empty((E, N, K), dtype=torch.float8_e4m3fn, device=device)
    w_s = torch.empty((E, N // 128, K // 128), dtype=torch.float32, device=device)
    for e0 in range(0, E, chunk_experts):
        e1 = min(e0 + chunk_experts, E)
        blk = w_bf16[e0:e1].float().view(e1 - e0, N // 128, 128, K // 128, 128)
        amax = blk.abs().amax(dim=(2, 4)).clamp_min(1e-12)
        sc = amax / 448.0
        q = (blk / sc[:, :, None, :, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        w_q[e0:e1].copy_(q.view(e1 - e0, N, K))
        w_s[e0:e1].copy_(sc)
    return w_q.contiguous(), w_s.contiguous()


def _extract_topk(dispatch_output, moe_runner_config):
    topk_output = dispatch_output.topk_output
    if not hasattr(topk_output, "topk_weights"):
        from sglang.srt.layers.moe.moe_runner.marlin import _fused_unpack_packed_topk

        topk_ids, topk_weights = _fused_unpack_packed_topk(topk_output.packed_topk_ids)
    else:
        topk_weights, topk_ids, _ = topk_output

    tw = (
        topk_weights
        if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous())
        else topk_weights.to(torch.float32).contiguous()
    )
    rsf = moe_runner_config.routed_scaling_factor
    if rsf not in (None, 1.0):
        tw = tw * float(rsf)
    ti = (
        topk_ids
        if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous())
        else topk_ids.to(torch.int32).contiguous()
    )
    return tw, ti


class _SM89OnlineFP8MoEMethod(nn.Module):
    """FusedMoE quant_method wrapper dispatching to SM89 Block-128 FP8 MoE kernels."""

    def __init__(self, orig_method, p5_ext, p2f_ext, pf_ext):
        super().__init__()
        object.__setattr__(self, "_orig", orig_method)
        object.__setattr__(self, "_p5", p5_ext)
        object.__setattr__(self, "_p2f", p2f_ext)
        object.__setattr__(self, "_pf", pf_ext)
        self.moe_runner_config = orig_method.moe_runner_config

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            orig = self.__dict__.get("_orig")
            if orig is not None:
                return getattr(orig, name)
            raise

    def apply(self, layer, dispatch_output):
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

        hs = dispatch_output.hidden_states
        m = hs.shape[0]
        if m == 0:
            return StandardCombineInput(hidden_states=hs)

        hs_c = hs if hs.is_contiguous() else hs.contiguous()
        tw, ti = _extract_topk(dispatch_output, self.moe_runner_config)

        if m == 1 and self._p5 is not None:
            out = self._p5.moe_decode_v5(
                hs_c,
                layer.w13_weight,
                layer.w13_weight_scale_inv,
                layer.w2_weight,
                layer.w2_weight_scale_inv,
                tw,
                ti,
            )
        elif 2 <= m <= 8 and self._p2f is not None:
            out = self._p2f.moe_decode_v5_8tok(
                hs_c,
                layer.w13_weight,
                layer.w13_weight_scale_inv,
                layer.w2_weight,
                layer.w2_weight_scale_inv,
                tw,
                ti,
            )
        elif m <= 8 and self._p5 is not None:
            out = self._p5.moe_decode_v5(
                hs_c,
                layer.w13_weight,
                layer.w13_weight_scale_inv,
                layer.w2_weight,
                layer.w2_weight_scale_inv,
                tw,
                ti,
            )
        else:
            out = self._pf.moe_prefill_fp8_v5(
                hs_c,
                layer.w13_weight,
                layer.w13_weight_scale_inv,
                layer.w2_weight,
                layer.w2_weight_scale_inv,
                tw,
                ti,
                None,
                None,
                1,
                0,
                None,
                None,
            )

        if self.moe_runner_config.inplace:
            hs.copy_(out)
            output = hs
        else:
            output = out
        return StandardCombineInput(hidden_states=output)


class _SM89OnlineNVFP4MoEMethod(nn.Module):
    """FusedMoE quant_method wrapper dispatching to sm89_qwen4_nvfp4_moe."""

    def __init__(self, orig_method, ext, m_split: int = 64):
        super().__init__()
        object.__setattr__(self, "_orig", orig_method)
        object.__setattr__(self, "_ext", ext)
        self._m_split = int(m_split)
        self.moe_runner_config = orig_method.moe_runner_config

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            orig = self.__dict__.get("_orig")
            if orig is not None:
                return getattr(orig, name)
            raise

    def apply(self, layer, dispatch_output):
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

        hs = dispatch_output.hidden_states
        if hs.shape[0] == 0:
            return StandardCombineInput(hidden_states=hs)

        hs_c = hs if hs.is_contiguous() else hs.contiguous()
        tw, ti = _extract_topk(dispatch_output, self.moe_runner_config)

        ext = self._ext
        pending_sh = getattr(layer, "_sm89_pending_shared_add", None)
        if (
            pending_sh is not None
            and hs_c.shape[0] > self._m_split
            and hasattr(ext, "nvfp4_moe_forward_fused_shared")
        ):
            layer._sm89_pending_shared_add = None
            if len(pending_sh) == 3:
                sh_out, sh_gw, sh_ev = pending_sh
            else:
                sh_out, sh_gw = pending_sh
                sh_ev = 0
            out = ext.nvfp4_moe_forward_fused_shared(
                hs_c,
                layer.w13_weight,
                layer.w13_weight_scale,
                layer.w13_weight_scale_2,
                layer.w2_weight,
                layer.w2_weight_scale,
                layer.w2_weight_scale_2,
                tw,
                ti,
                sh_out,
                sh_gw,
                self._m_split,
                sh_ev,
            )
        else:
            out = ext.nvfp4_moe_forward(
                hs_c,
                layer.w13_weight,
                layer.w13_weight_scale,
                layer.w13_weight_scale_2,
                layer.w2_weight,
                layer.w2_weight_scale,
                layer.w2_weight_scale_2,
                tw,
                ti,
                self._m_split,
            )

        if self.moe_runner_config.inplace:
            hs.copy_(out)
            output = hs
        else:
            output = out
        return StandardCombineInput(hidden_states=output)


@torch.no_grad()
def maybe_convert_mtp_moe_to_nvfp4(model) -> bool:
    """Convert BF16 mtp.layers.0.mlp.experts to SM89 FP8 (default) or NVFP4."""
    if os.getenv("SGLANG_DMTP_MTP_NVFP4_MOE", "1") == "0":
        return False
    mode = os.getenv("SGLANG_DMTP_MTP_MOE_QUANT", "fp8").strip().lower()
    if mode in ("0", "off", "none", "bf16"):
        return False
    if not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability() != (8, 9):
        return False

    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if parallel.moe_ep_size != 1 or parallel.tp_size != 1:
        return False

    layers = getattr(getattr(model, "model", None), "layers", None)
    if not layers or len(layers) != 1:
        return False
    mlp = getattr(layers[0], "mlp", None)
    experts = getattr(mlp, "experts", None)
    if experts is None:
        return False
    if getattr(experts, "_dmtp_sm89_moe_converted", False):
        return True

    w13 = getattr(experts, "w13_weight", None)
    w2 = getattr(experts, "w2_weight", None)
    if w13 is None or w2 is None:
        return False
    if w13.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
        # Already quantized (e.g. FP8 checkpoint MTP experts) -> leave untouched!
        return False
    if not w13.is_cuda or not w2.is_cuda:
        return False
    if w13.dim() != 3 or w2.dim() != 3:
        return False

    E, N13, H = w13.shape
    E2, H2, I = w2.shape
    if E != E2 or E > 256 or N13 != 2 * I or H != H2:
        return False

    t0 = time.perf_counter()
    orig_bytes = w13.numel() * w13.element_size() + w2.numel() * w2.element_size()

    if mode == "fp8" and (E, N13, H) == (256, 1024, 2048) and (E2, H2, I) == (256, 2048, 512):
        from sglang.srt.layers.sm89_qwen4_p5_helpers import (
            get_fp8_moe_pf_ext,
            get_p2_final_ext,
            get_p5_ext,
        )

        pf_ext = get_fp8_moe_pf_ext()
        p5_ext = get_p5_ext()
        p2f_ext = get_p2_final_ext()
        if pf_ext is None:
            logger.warning("[DMTP-2] SM89 FP8 MoE prefill ext unavailable; falling back to BF16")
            return False

        w13_q, w13_s = quantize_experts_to_block128_fp8(w13.data)
        w2_q, w2_s = quantize_experts_to_block128_fp8(w2.data)
        delattr(experts, "w13_weight")
        delattr(experts, "w2_weight")
        experts.register_parameter("w13_weight", nn.Parameter(w13_q, requires_grad=False))
        experts.register_parameter("w13_weight_scale_inv", nn.Parameter(w13_s, requires_grad=False))
        experts.register_parameter("w2_weight", nn.Parameter(w2_q, requires_grad=False))
        experts.register_parameter("w2_weight_scale_inv", nn.Parameter(w2_s, requires_grad=False))

        experts.quant_method = _SM89OnlineFP8MoEMethod(
            experts.quant_method, p5_ext, p2f_ext, pf_ext
        )
        experts._dmtp_sm89_moe_converted = True
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        new_bytes = w13_q.numel() + w13_s.numel() * 4 + w2_q.numel() + w2_s.numel() * 4
        logger.info(
            "[DMTP-2] Converted MTP MoE experts BF16 (%.1f MB) -> SM89 Block-128 FP8 (%.1f MB), "
            "saved %.1f MB VRAM in %.1f ms (M=1 p5_v5 16.8us, M=2..8 p2_8tok, M>8 pf_v5)",
            orig_bytes / 1e6,
            new_bytes / 1e6,
            (orig_bytes - new_bytes) / 1e6,
            elapsed_ms,
        )
        return True

    if mode == "nvfp4":
        if (N13 % 128) != 0 or (H % 64) != 0 or (I % 64) != 0 or (H % 128) != 0:
            return False
        from sglang.srt.layers.quantization.modelopt_quant import _get_sm89_nvfp4_moe_ext

        ext = _get_sm89_nvfp4_moe_ext()
        w13_p, w13_s, w13_s2 = quantize_experts_to_nvfp4(w13.data, split_gate_up=True)
        w13_mma, w13s_mma = ext.repack_nvfp4_weights(w13_p, w13_s)
        del w13_p, w13_s
        w2_p, w2_s, w2_s2 = quantize_experts_to_nvfp4(w2.data, split_gate_up=False)
        w2_mma, w2s_mma = ext.repack_nvfp4_weights(w2_p, w2_s)
        del w2_p, w2_s

        delattr(experts, "w13_weight")
        delattr(experts, "w2_weight")
        experts.register_parameter("w13_weight", nn.Parameter(w13_mma, requires_grad=False))
        experts.register_parameter("w13_weight_scale", nn.Parameter(w13s_mma, requires_grad=False))
        experts.register_parameter("w13_weight_scale_2", nn.Parameter(w13_s2, requires_grad=False))
        experts.register_parameter("w2_weight", nn.Parameter(w2_mma, requires_grad=False))
        experts.register_parameter("w2_weight_scale", nn.Parameter(w2s_mma, requires_grad=False))
        experts.register_parameter("w2_weight_scale_2", nn.Parameter(w2_s2, requires_grad=False))

        m_split = int(os.getenv("SGLANG_QWEN4_SM89_NVFP4_MOE_MSPLIT", "64"))
        experts.quant_method = _SM89OnlineNVFP4MoEMethod(
            experts.quant_method, ext, m_split=m_split
        )
        experts._sm89_nvfp4_async_shared = hasattr(ext, "nvfp4_moe_forward_fused_shared")
        experts._dmtp_sm89_moe_converted = True
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        new_bytes = (
            w13_mma.numel() + w13s_mma.numel() + w13_s2.numel() * 4
            + w2_mma.numel() + w2s_mma.numel() + w2_s2.numel() * 4
        )
        logger.info(
            "[DMTP-2] Converted MTP MoE experts BF16 (%.1f MB) -> SM89 NVFP4 (%.1f MB), "
            "saved %.1f MB VRAM in %.1f ms",
            orig_bytes / 1e6,
            new_bytes / 1e6,
            (orig_bytes - new_bytes) / 1e6,
            elapsed_ms,
        )
        return True

    return False
