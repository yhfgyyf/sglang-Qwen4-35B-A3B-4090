"""Inference-only Qwen4-Exp MTP speculative decoding."""

import copy
import logging
from contextlib import ExitStack
from typing import Optional

import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP
from sglang.srt.models.qwen4_exp import Qwen4ExpModel
from sglang.srt.runtime_context import get_model, get_parallel
from sglang.srt.utils import is_npu

logger = logging.getLogger(__name__)


class Qwen4ExpForCausalLMMTP(Qwen3_5ForCausalLMMTP):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        quant_config = self.own_quant_config(config, quant_config)

        self.is_multimodal = hasattr(config, "text_config")
        if self.is_multimodal:
            config = config.text_config

        # Deepcopy so MTP-only mutations below don't leak into the main model.
        config = copy.deepcopy(config)
        config.num_hidden_layers = 1
        config.layer_types = ["full_attention"]
        config.full_attention_interval = 1
        config.ple_layer_ids = []

        self.config = config
        self.quant_config = quant_config
        self.pp_group = get_parallel().pp_group
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        # The draft passes the fused HC stream in the inputs_embeds position.
        # Register the replay slot at HC width, not the token embedding width.
        self.input_embeds_hidden_size = self.hidden_size * self.hc_count
        self._mtp_input_fusion = self._init_mtp_input_fusion(config)

        self.model = Qwen4ExpModel(
            config,
            quant_config,
            prefix=add_prefix("mtp", prefix),
            is_nextn=True,
        )
        import os as _os
        if _os.environ.get("SGLANG_DMTP_MTP_META_SHARED") == "1":
            with torch.device("meta"):
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=quant_config,
                    prefix=add_prefix("model.shared_head.head", prefix),
                    use_attn_tp_group=get_parallel().enable_dp_lm_head,
                )
        else:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                prefix=add_prefix("model.shared_head.head", prefix),
                use_attn_tp_group=get_parallel().enable_dp_lm_head,
            )
        self.logits_processor = LogitsProcessor(config)

    def _init_pre_fc_norms(self, config: PretrainedConfig) -> None:
        self.pre_fc_norm_embedding = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        hidden_norm_size = (
            self.hc_count * config.hidden_size
            if self.hc_count > 1
            else config.hidden_size
        )
        self.pre_fc_norm_hidden = GemmaRMSNorm(
            hidden_norm_size, eps=config.rms_norm_eps
        )

    def _init_linear_projections(self, config: PretrainedConfig) -> None:
        self.fc_embedding = nn.Linear(
            config.hidden_size, config.hidden_size, bias=False
        )
        self.fc_hidden = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def _init_standard_fusion(self, config: PretrainedConfig):
        self.fc = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        self._init_pre_fc_norms(config)
        return self._fuse_standard

    def _init_mtp_input_fusion(self, config: PretrainedConfig):
        if self.hc_count <= 1:
            return self._init_standard_fusion(config)

        self._init_linear_projections(config)
        self._init_pre_fc_norms(config)
        return self._fuse_residual_linear_shared

    def _fuse_residual_linear_shared(
        self, input_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        input_embeds = self.fc_embedding(self.pre_fc_norm_embedding(input_embeds))
        orig_shape = hidden_states.shape
        hidden_states = self.pre_fc_norm_hidden(hidden_states)
        decoder_view = hidden_states.view(
            *hidden_states.shape[:-1], self.hc_count, self.hidden_size
        )
        encoder_inputs = self.fc_hidden(decoder_view)
        return (input_embeds.unsqueeze(-2) + encoder_inputs).view(orig_shape)

    def _fuse_standard(
        self, input_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        input_embeds = self.pre_fc_norm_embedding(input_embeds)
        hidden_states = self.pre_fc_norm_hidden(hidden_states)
        return self.fc(torch.cat((input_embeds, hidden_states), dim=-1))

    def _npu_quant_context(self):
        exit_stack = ExitStack()
        if (
            is_npu()
            and self.quant_config is None
            and get_model().quantization is not None
        ):
            exit_stack.enter_context(envs.SGLANG_DEEPEP_BF16_DISPATCH.override(True))
            exit_stack.enter_context(
                envs.DEEP_NORMAL_MODE_USE_INT8_QUANT.override(False)
            )
        return exit_stack

    def _prepare_input_embeds(
        self,
        input_ids: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor],
    ) -> torch.Tensor:
        assert input_embeds is None
        input_embeds = forward_batch.mm_input_embeds
        if (
            forward_batch.forward_mode.is_extend()
            and forward_batch.contains_mm_inputs()
            and not forward_batch.forward_mode.is_draft_extend_v2()
        ):
            assert input_embeds is not None
            last_indices = (
                forward_batch.extend_start_loc + forward_batch.extend_seq_lens - 1
            ).long()
            input_embeds[last_indices] = self.model.embed_tokens(
                input_ids[last_indices]
            )
        if input_embeds is None:
            input_embeds = self.model.embed_tokens(input_ids)
        return input_embeds

    def _set_hc_logits_hidden_states(
        self,
        logits_output,
        hc_hidden_states: Optional[torch.Tensor],
        forward_batch: ForwardBatch,
    ) -> None:
        if hc_hidden_states is None:
            return

        # The EAGLE v2 future map holds one hidden state per request;
        # reduce a token-shaped draft-extend HC tensor to its last token per request.
        if forward_batch.forward_mode.is_draft_extend_v2():
            # Mirror LogitsProcessor: the graph path selects rows via
            # spec_info.select_index and the worker no longer re-indexes them.
            select_index = forward_batch.spec_info.select_index
            if (
                select_index is not None
                and hc_hidden_states.shape[0] != select_index.shape[0]
            ):
                hc_hidden_states = hc_hidden_states[select_index]
        elif (
            forward_batch.extend_seq_lens is not None
            and hc_hidden_states.shape[0] != forward_batch.extend_seq_lens.shape[0]
        ):
            last_index = (
                torch.cumsum(forward_batch.extend_seq_lens.to(torch.int64), dim=0) - 1
            )
            hc_hidden_states = hc_hidden_states[last_index]

        assert hc_hidden_states.shape[-1] == self.hc_count * self.hidden_size
        logits_output.hidden_states = hc_hidden_states

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        **kwargs,
    ):
        with self._npu_quant_context():
            input_embeds = self._prepare_input_embeds(
                input_ids, forward_batch, input_embeds
            )
            hidden_states = forward_batch.spec_info.hidden_states
            if not forward_batch.forward_mode.is_idle():
                hidden_states = self._mtp_input_fusion(input_embeds, hidden_states)

            if getattr(self, "_dmtp_prefill_kv_only", False) or getattr(
                forward_batch.spec_info, "kv_only", False
            ):
                from sglang.srt.speculative.dmtp_qsa_kv_only import forward_kv_only

                return forward_kv_only(self, positions, forward_batch, hidden_states)

            last_tok_out = None
            if (
                getattr(self, "_dmtp_last_token_decode", False)
                and forward_batch.forward_mode.is_draft_extend_v2()
                and not forward_batch.forward_mode.is_idle()
            ):
                from sglang.srt.speculative.dmtp_qsa_last_token import (
                    forward_last_token_decode,
                )

                with get_global_expert_distribution_recorder().disable_this_region():
                    last_tok_out = forward_last_token_decode(
                        self, positions, forward_batch, hidden_states
                    )

            if last_tok_out is not None:
                hidden_states, hc_hidden_states = last_tok_out
            else:
                with get_global_expert_distribution_recorder().disable_this_region():
                    model_output = self.model(
                        input_ids,
                        positions,
                        forward_batch,
                        hidden_states,
                    )

                hc_hidden_states = None
                if isinstance(model_output, tuple):
                    hidden_states, hc_hidden_states = model_output
                else:
                    hidden_states = model_output

        _fast_argmax_mode = getattr(self, "_sm89_fast_argmax_mode", "")
        if (
            _fast_argmax_mode in ("cs_i8", "i8_topk")
            and not forward_batch.forward_mode.is_idle()
            and not getattr(self.logits_processor, "enabled", False)
            and getattr(self.lm_head, "_sm89_cs_i8_w", None) is not None
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.dim() == 2
        ):
            if last_tok_out is not None:
                h_sel = hidden_states
            elif forward_batch.forward_mode.is_draft_extend_v2():
                sel_idx = forward_batch.spec_info.select_index
                if sel_idx is not None and hidden_states.shape[0] != sel_idx.shape[0]:
                    h_sel = hidden_states[sel_idx]
                else:
                    h_sel = hidden_states
            elif (
                forward_batch.forward_mode.is_extend()
                and forward_batch.extend_seq_lens is not None
                and hidden_states.shape[0] != forward_batch.extend_seq_lens.shape[0]
            ):
                last_idx = (
                    torch.cumsum(forward_batch.extend_seq_lens.to(torch.int64), dim=0) - 1
                )
                h_sel = hidden_states[last_idx]
            else:
                h_sel = hidden_states

            from sglang.srt.layers.logits_processor import LogitsProcessorOutput
            from sglang.srt.layers.sm89_qwen4_p5_helpers import (
                sm89_int8_cs_exact_argmax,
                sm89_int8_lmhead_fused_topk,
            )

            _vocab_n = int(self.logits_processor.vocab_size)
            if _fast_argmax_mode == "cs_i8":
                _top1 = sm89_int8_cs_exact_argmax(
                    h_sel, self.lm_head, num_org=_vocab_n
                ).unsqueeze(-1)
            else:
                _, _top1 = sm89_int8_lmhead_fused_topk(
                    h_sel, self.lm_head, k=1, num_org=_vocab_n
                )
            if not getattr(self, "_sm89_fast_argmax_logged", False):
                self._sm89_fast_argmax_logged = True
                logger.info(
                    "[MTP-OPT] Zero-VRAM-overhead MTP fast lm_head+argmax active! mode=%s h_sel=%s vocab=%d",
                    _fast_argmax_mode,
                    tuple(h_sel.shape),
                    _vocab_n,
                )
            logits_output = LogitsProcessorOutput(next_token_logits=_top1)
            self._set_hc_logits_hidden_states(
                logits_output, hc_hidden_states, forward_batch
            )
            return logits_output

        if last_tok_out is not None and not getattr(self.logits_processor, "enabled", False):
            # Non-hidden-only path: hidden_states is already [B, H]; pass 0..B-1 select_index
            fb_sel = copy.copy(forward_batch)
            si_sel = copy.copy(forward_batch.spec_info)
            si_sel.select_index = torch.arange(
                hidden_states.shape[0], device=hidden_states.device, dtype=torch.int64
            )
            fb_sel.spec_info = si_sel
            sel = forward_batch.spec_info.select_index.long().clamp(0, input_ids.shape[0] - 1)
            logits_output = self.logits_processor(
                input_ids.index_select(0, sel), hidden_states, self.lm_head, fb_sel
            )
        else:
            logits_output = self.logits_processor(
                input_ids, hidden_states, self.lm_head, forward_batch
            )
        self._set_hc_logits_hidden_states(
            logits_output, hc_hidden_states, forward_batch
        )
        return logits_output


EntryClass = [Qwen4ExpForCausalLMMTP]
