"""Backward-compatible alias for legacy Qwen4DMTPT1DraftModel exports.

New Qwen4 DMTP checkpoints use standard architectures=["DFlash2DraftModel"]
with mtp/mtp_prefix in dflash_config (defaulting to low-rank T1 residual).
"""

import os

from sglang.srt.models.dflash import DFlash2DraftModel


class Qwen4DMTPT1DraftModel(DFlash2DraftModel):
    def __init__(self, config, quant_config=None, prefix=""):
        if os.getenv("SGLANG_DMTP_T1_RESIDUAL") == "0":
            raise ValueError("This draft requires the QSA DMTP worker; it cannot use ordinary DFlash2")
        super().__init__(config, quant_config=quant_config, prefix=prefix)


EntryClass = Qwen4DMTPT1DraftModel
