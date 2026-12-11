"""Portable loader for Qwen4-35B-A3B SM89 (RTX 4090) CUDA extensions.

Resolution order for each extension:
  1. Explicit file override env var (e.g. SGLANG_QWEN4_SM89_P1_SO)
  2. Directory override env var SGLANG_QWEN4_SM89_EXT_DIR
  3. Bundled precompiled .so in ``<pkg>/sm89_qwen4_ext/lib/<mod_name>.so``
  4. Cached / on-the-fly JIT compilation from bundled ``<pkg>/sm89_qwen4_ext/csrc/<mod_name>.cu``
     (automatically recovers if installed on a different Python/PyTorch/CUDA ABI!)
"""

from __future__ import annotations

import importlib.util
import logging
import os
import sys
from pathlib import Path
from typing import Dict, Optional

import torch

logger = logging.getLogger(__name__)

_PKG_DIR = Path(__file__).resolve().parent
_LIB_DIR = _PKG_DIR / "lib"
_CSRC_DIR = _PKG_DIR / "csrc"

# Logical key -> (module_name, cu_filename, optional_env_override)
EXTENSION_SPECS: Dict[str, tuple[str, str, Optional[str]]] = {
    "p1": ("sm89_qwen4_p1_final", "sm89_qwen4_p1_final.cu", "SGLANG_QWEN4_SM89_P1_SO"),
    "p2": ("sm89_qwen4_p2_qsa", "sm89_qwen4_p2_qsa.cu", "SGLANG_QWEN4_SM89_P2_SO"),
    "p3": ("sm89_qwen4_p3_hc_gdn", "sm89_qwen4_p3_hc_gdn.cu", "SGLANG_QWEN4_SM89_P3_SO"),
    "p4": ("sm89_qwen4_p4", "sm89_qwen4_p4.cu", "SGLANG_QWEN4_SM89_P4_SO"),
    "p5": ("sm89_qwen4_p5", "sm89_qwen4_p5.cu", "SGLANG_QWEN4_SM89_P5_SO"),
    "p5t": ("sm89_qwen4_p5t", "sm89_qwen4_p5t.cu", None),
    "p5_hc": ("sm89_qwen4_p5_hc", "sm89_qwen4_p5_hc.cu", None),
    "p6_dec": ("sm89_qwen4_p6_decode", "sm89_qwen4_p6_decode.cu", None),
    "p7_turbo": ("sm89_qwen4_p7_turbo", "sm89_qwen4_p7_turbo.cu", None),
    "p8_bf16": ("sm89_qwen4_p8_bf16", "sm89_qwen4_p8_bf16.cu", None),
    "p8_gdn": ("sm89_qwen4_p8_gdn", "sm89_qwen4_p8_gdn.cu", None),
    "nvfp4_moe": ("sm89_qwen4_nvfp4_moe", "sm89_qwen4_nvfp4_moe.cu", "SGLANG_QWEN4_SM89_NVFP4_MOE_SO"),
    "fp8_moe_pf": ("sm89_qwen4_fp8_moe_pf_final", "sm89_qwen4_fp8_moe_pf_final.cu", "SGLANG_QWEN4_SM89_FP8_MOE_PF_SO"),
    "bf16_lt_v2": ("sm89_bf16_lt_v2", "sm89_bf16_lt_v2.cu", "SGLANG_QWEN4_SM89_BF16_LT_V2_SO"),
    "p2_final": ("sm89_qwen4_p2_final", "sm89_qwen4_p2_final.cu", "SGLANG_QWEN4_SM89_P2_FINAL_SO"),
    "p2_tc": ("sm89_qwen4_fp8_p2_tc", "sm89_qwen4_fp8_p2_tc.cu", "SGLANG_QWEN4_SM89_P2_TC_SO"),
    "replayssm": ("sm89_qwen4_replayssm", "sm89_qwen4_replayssm.cu", "SGLANG_QWEN4_SM89_REPLAYSSM_SO"),
    "fast_logits": ("sm89_qwen4_fast_logits", "sm89_qwen4_fast_logits.cu", "SGLANG_QWEN4_SM89_FAST_LOGITS_SO"),
    "dmtp_w4_lmhead": ("sm89_dmtp_w4_lmhead", "sm89_dmtp_w4_lmhead.cu", "SGLANG_DMTP_W4_LMHEAD_SO"),
    "suffix_draft": ("sm89_suffix_draft", "sm89_suffix_draft.cu", "SGLANG_QWEN4_SUFFIX_SO"),
    "tree_ops": ("sm89_tree_ops", "sm89_tree_ops.cu", "SGLANG_QWEN4_TREE_OPS_SO"),
    "replayssm_tree": ("sm89_qwen4_replayssm_tree", "sm89_qwen4_replayssm_tree.cu", "SGLANG_QWEN4_REPLAYSSM_TREE_SO"),
    "p7_tree": ("sm89_qwen4_p7_tree", "sm89_qwen4_p7_tree.cu", "SGLANG_QWEN4_P7_TREE_SO"),
}

_EXTRA_LDFLAGS: Dict[str, list[str]] = {
    "p3": ["-lcublasLt"],
    "p8_bf16": ["-lcublasLt"],
    "bf16_lt_v2": ["-lcublasLt", "-lcublas"],
}

_EXT_CACHE: Dict[str, object] = {}


def _is_sm89_gpu() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.get_device_capability() == (8, 9)
    except Exception:
        return False


def _load_so_file(mod_name: str, so_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(so_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot create module spec for {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _jit_cache_dir(mod_name: str) -> Path:
    py_tag = f"py{sys.version_info.major}{sys.version_info.minor}"
    torch_tag = torch.__version__.replace("+", "_")
    cuda_tag = (torch.version.cuda or "nocuda").replace(".", "")
    base = Path(os.environ.get("SGLANG_QWEN4_SM89_CACHE_DIR", Path.home() / ".cache" / "sglang_qwen4_sm89"))
    d = base / f"{py_tag}_torch{torch_tag}_cu{cuda_tag}" / mod_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def build_sm89_ext(key: str, *, into_pkg_lib: bool = False, verbose: bool = False) -> Path:
    """Compile a single SM89 CUDA extension from bundled .cu source."""
    if key not in EXTENSION_SPECS:
        raise KeyError(f"Unknown SM89 extension key: {key}")
    mod_name, cu_file, _ = EXTENSION_SPECS[key]
    src = _CSRC_DIR / cu_file
    if not src.exists():
        raise FileNotFoundError(f"CUDA source not found: {src}")

    from torch.utils.cpp_extension import load

    build_dir = _jit_cache_dir(mod_name)
    load(
        name=mod_name,
        sources=[str(src)],
        build_directory=str(build_dir),
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-gencode=arch=compute_89,code=sm_89",
            "--expt-relaxed-constexpr",
            "-std=c++20",
        ],
        extra_cflags=["-O3"],
        extra_ldflags=_EXTRA_LDFLAGS.get(key, []),
        verbose=verbose,
    )
    so_path = build_dir / f"{mod_name}.so"
    if into_pkg_lib:
        import shutil
        _LIB_DIR.mkdir(parents=True, exist_ok=True)
        dst = _LIB_DIR / f"{mod_name}.so"
        shutil.copy2(so_path, dst)
        return dst
    return so_path


def load_sm89_ext(key: str, *, allow_jit: bool = True, init_scratch: bool = True):
    """Load an SM89 CUDA extension by logical key, with transparent ABI-safe JIT fallback."""
    if key in _EXT_CACHE:
        return _EXT_CACHE[key]
    if not _is_sm89_gpu():
        _EXT_CACHE[key] = None
        return None
    if key not in EXTENSION_SPECS:
        raise KeyError(f"Unknown SM89 extension key: {key}")

    mod_name, cu_file, env_override = EXTENSION_SPECS[key]
    candidates: list[Path] = []

    if env_override and os.environ.get(env_override):
        candidates.append(Path(os.environ[env_override]))

    ext_dir = os.environ.get("SGLANG_QWEN4_SM89_EXT_DIR")
    if ext_dir:
        p = Path(ext_dir) / f"{mod_name}.so"
        candidates.append(p)

    # Bundled wheel .so
    candidates.append(_LIB_DIR / f"{mod_name}.so")

    # Cached JIT .so (for non-bundled Torch/CUDA/Python ABIs)
    candidates.append(_jit_cache_dir(mod_name) / f"{mod_name}.so")

    for cand in candidates:
        if cand.is_file():
            try:
                mod = _load_so_file(mod_name, cand)
                if init_scratch and not torch.cuda.is_current_stream_capturing():
                    if hasattr(mod, "init_scratch"):
                        mod.init_scratch()
                    if hasattr(mod, "init_decode_tc_scratch"):
                        mod.init_decode_tc_scratch()
                    if hasattr(mod, "init_commit_scratch"):
                        mod.init_commit_scratch()
                _EXT_CACHE[key] = mod
                return mod
            except OSError as exc:
                logger.warning(
                    "[SM89-Qwen4] Prebuilt %s failed ABI load (%s); trying next candidate / JIT.",
                    cand,
                    exc,
                )

    if allow_jit and (_CSRC_DIR / cu_file).is_file():
        try:
            logger.info("[SM89-Qwen4] JIT compiling %s from %s (one-time per Torch/CUDA ABI)...", mod_name, cu_file)
            so_path = build_sm89_ext(key, into_pkg_lib=False, verbose=False)
            mod = _load_so_file(mod_name, so_path)
            if init_scratch and not torch.cuda.is_current_stream_capturing():
                if hasattr(mod, "init_scratch"):
                    mod.init_scratch()
                if hasattr(mod, "init_decode_tc_scratch"):
                    mod.init_decode_tc_scratch()
                if hasattr(mod, "init_commit_scratch"):
                    mod.init_commit_scratch()
            _EXT_CACHE[key] = mod
            return mod
        except Exception as exc:
            logger.warning("[SM89-Qwen4] JIT build failed for %s: %s", mod_name, exc)

    _EXT_CACHE[key] = None
    return None
