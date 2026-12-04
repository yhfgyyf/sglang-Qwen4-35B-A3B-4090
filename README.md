# sglang-Qwen4-35B-A3B-4090

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/yhfgyyf/sglang-Qwen4-35B-A3B-4090)](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)
[![ModelScope DFlash2-FP8](https://img.shields.io/badge/ModelScope-DFlash2--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**English** | **[中文](README_zh.md)**

Extreme-performance fork of [**SGLang**](https://github.com/sgl-project/sglang) (day-0 Qwen4 commit `b69214f35`) built for serving **`Qwen4-35B-A3B-FP8`** (text + native BF16 multimodal vision, **zero online target-weight quantization**) on a **single RTX 4090 48GB (`sm_89`)** with full 256-expert GPU residency, custom SM89 CUDA kernels, **DFlash2-FP8** speculative decoding, and native **NVFP4 + QSA + Mamba Unified Radix Prefix Cache & Memory HiCache (`1.64M` L1+L2 context)**.

---

## Measured Performance (Single RTX 4090 48GB, Native Checkpoint Weights)

| Workload | Baseline SGLang | **This Repo (Native Weights)** | Speedup |
|---|---:|---:|---:|
| **Single-Conc Prefill** (20K–48K cold) | `1,950 tok/s` | **`20,140 tok/s`** (peak `20,733 tok/s`, **0% target quantization**) | **10.3×** |
| **Prefix Cache TTFT** (48.5K prompt) | `~24.8 s` (cold) | **`47.5 ms`** L1 GPU hit / **`70.1 ms`** L2 RAM HiCache reload | **36–53× vs cold** |
| **Single-Conc Decode (B=1)** | `33.5 tok/s` | **`203.1 tok/s`** avg (`14.0 ms/step`, up to `380–530 tok/s` high accept) | **6.1–15.8×** |
| **10-Conc Sustained Decode (B=10)** | `~123 tok/s` | **`664–860+ tok/s`** (`39.2 ms/step` full CUDA Graph) | **5.4–7.0×+** |
| **Prefix Cache L1+L2 Capacity** | `1.05M` (with expert swap) | **`1,644,864 tokens`** (`329K` GPU HBM NVFP4 + `1.32M` RAM HiCache + `241` Mamba states) | **Zero swap** |

Key optimizations: zero `paged_experts` PCIe swapping (all 256 experts on GPU), 100% untouched checkpoint weights (no startup quantization of dense/visual/HC/`lm_head`), native **NVFP4 (`fp4_e4m3_block16` + block scales) + QSA Indexer + Mamba Unified Radix Prefix Cache & Memory HiCache**, Decode/Verify/Draft full CUDA Graphs (`98.2%–99.1%` GPU busy), 11 zero-spill SM89 CUDA extensions — including unlocked-4090 large-tile `256×128` BF16 `cuBLASLt` GEMM (`L2 94%→70%`, `TC 61%→91–95%`), SM89 port of [**QwenLM/FlashQLA**](https://github.com/QwenLM/FlashQLA) fused GDN chunked prefill (`2.60×` vs FLA Triton), zero-spill FP32-accum `moe_decode_v5` (`93.9%` DRAM), `qsa_decode_nvfp4_tc_split`, `dflash_draft_splitkv_bf16`, fused `silu_mul_quant_fp8_g128`, and `DFlashDraftKVRing`.

---

## 1. Unlock RTX 4090 Tensor Core / FP8 Throughput (Required)

Stock consumer RTX 4090 GPUs cap Tensor Core throughput at half rate. Unlock full-rate `sm_89` compute (~`654 TFLOPS` FP8 / `330 TFLOPS` BF16) with [**JustAResearcher/gpu-unlock-ada**](https://github.com/JustAResearcher/gpu-unlock-ada).

One-click install & GRUB setup (Linux, cold reboot required afterward):

```bash
bash scripts/unlock_4090_fp8.sh
# Cold power-off and power back on, then verify:
sglang-qwen4-check-env
```

---

## 2. Weights (ModelScope & HuggingFace)

| Model | ModelScope | HuggingFace |
|---|---|---|
| **Qwen4-35B-A3B-FP8** (Target) | [Qwen/Qwen4-35B-A3B-FP8](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B-FP8) | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) |
| **Qwen4-35B-A3B-Dflash2-FP8** (Draft, 534 MB, recommended) | [yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) | [yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) |
| **Qwen4-35B-A3B-Dflash2** (Original BF16, 790 MB) | [RadixArk/Qwen4-35B-A3B-Dflash2](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-Dflash2) | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) |

Download via ModelScope:

```bash
pip install -U modelscope
modelscope download --model Qwen/Qwen4-35B-A3B-FP8 --local_dir ./models/Qwen4-35B-A3B-FP8
modelscope download --model yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8 --local_dir ./models/Qwen4-35B-A3B-Dflash2-FP8
```

---

## 3. Environment & Installation

Requirements: Linux x86_64, RTX 4090 **48GB** (`sm_89`, unlocked), **60+ GB Host RAM** (for pinned PLE N-gram table + lazy host KV), Python 3.12, CUDA 12.8/13.0, PyTorch (with `sglang-kernel` and `triton`).

### Option A: Install Prebuilt Wheel from Releases (Recommended)

```bash
conda create -n qwen4 python=3.12 -y && conda activate qwen4

# Install PyTorch + Triton + sglang-kernel (matching your CUDA toolkit)
pip install torch triton sglang-kernel transformers

# Install prebuilt wheel (Python 3.12 + CUDA 13.0; bundles precompiled SM89 .so kernels + auto-JIT fallback)
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v1.0.0/sglang_qwen4_4090_cu130-1.0.0-cp312-cp312-linux_x86_64.whl
```

### Option B: Install from Source

```bash
git clone https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090.git
cd sglang-Qwen4-35B-A3B-4090
pip install --no-build-isolation -e .
sglang-qwen4-build-ext --into-pkg-lib
```

Verify GPU unlock & all 11 SM89 extensions:

```bash
sglang-qwen4-check-env
```

---

## 4. Launch Server

Three KV / prefix cache launch modes are supported (all preserve `10` concurrent requests, full `bs=[1,2,4,6,8,10]` CUDA Graphs, and 0% target-weight quantization):

| Mode | Active GPU Context | Total Prefix Cache (KV / Mamba) | Best For |
|---|---:|---:|---|
| **Mode 1: Memory HiCache (Default)** | `329K` HBM | `1.64M` (`329K` GPU + `1.32M` RAM) / `241` Mamba | Multi-turn chat, coding agents, shared prefixes, lowest TTFT (`47–70 ms`) & 100% HBM decode |
| **Mode 2: HiCache + Host-Only Mamba** | `~430K` HBM | `~2.1M` (`~430K` GPU + `~1.7M` RAM) / `~96` Mamba | Longer active context (`330K–430K`) while retaining Memory HiCache |
| **Mode 3: Lazy-Pinned Host UVA** | `1.32M–1.53M` (GPU+UVA) | `274K` GPU + `1.05M` UVA (`1.32M`, Radix on) or `480K` + `1.05M` (`1.53M`, Radix off) | Single-request `500K–1M` context, `10×105K` unshared concurrent long prompts, `0 B` pinned at boot |

### Mode 1: Native NVFP4 Radix Prefix Cache + Memory HiCache (Recommended Default)

```bash
# CLI (after pip install)
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --host 0.0.0.0 --port 30000

# Or via script
MODEL_PATH=./models/Qwen4-35B-A3B-FP8 \
DRAFT_MODEL_PATH=./models/Qwen4-35B-A3B-Dflash2-FP8 \
PORT=30000 bash scripts/launch_server.sh
```

### Mode 2: Memory HiCache + Host-Only Mamba Checkpoint (`~430K` Active GPU KV)

Offloads Mamba radix checkpoints to Host RAM (`SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1`), allowing `--max-mamba-cache-size 24` (`ratio=2`, still supports 10 concurrent requests) and freeing `~0.77 GiB` VRAM for larger L1 GPU KV:

```bash
# CLI
SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --max-mamba-cache-size 24 --hicache-ratio 4.0 \
  --host 0.0.0.0 --port 30000

# Or via script
SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT=1 \
MAX_MAMBA_CACHE_SIZE=24 HICACHE_RATIO=4.0 \
MODEL_PATH=./models/Qwen4-35B-A3B-FP8 \
DRAFT_MODEL_PATH=./models/Qwen4-35B-A3B-Dflash2-FP8 \
PORT=30000 bash scripts/launch_server.sh
```

### Mode 3: Lazy-Pinned Host UVA Dual-Tier KV (`1M` Single-Request / `10×105K` Concurrent)

Allocates `0 B` host RAM at boot and expands on demand via zero-copy UVA (`SGLANG_QSA_LAZY_HOST_KV=1`):

```bash
# CLI (with GPU Radix Cache: 274K GPU hot + 1.05M UVA = 1.32M total)
SGLANG_QSA_LAZY_HOST_KV=1 sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --hicache-ratio 0 --max-mamba-cache-size 48 \
  --host 0.0.0.0 --port 30000

# CLI (max GPU hot KV without Radix Cache: 480K GPU hot + 1.05M UVA = 1.53M total)
SGLANG_QSA_LAZY_HOST_KV=1 sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --hicache-ratio 0 --disable-radix-cache --max-mamba-cache-size 10 \
  --host 0.0.0.0 --port 30000

# Or via script (add DISABLE_RADIX_CACHE=1 MAX_MAMBA_CACHE_SIZE=10 for 480K+1.05M mode)
SGLANG_QSA_LAZY_HOST_KV=1 ENABLE_HICACHE=0 \
MODEL_PATH=./models/Qwen4-35B-A3B-FP8 \
DRAFT_MODEL_PATH=./models/Qwen4-35B-A3B-Dflash2-FP8 \
PORT=30000 bash scripts/launch_server.sh
```

---

## 5. Tests & Benchmarks

```bash
# Kernel parity + CUDA Graph changed-input replay tests
python3 tests/test_sm89_kernels.py

# End-to-end Prefill / B=1 Decode / B=10 Pure Decode / Vision FP8 benchmark (add --stress-1m for 10x105K UVA test)
python3 tests/bench_server.py --base-url http://127.0.0.1:30000
```

## License

Apache License 2.0 (see [LICENSE](LICENSE)). Forked from [sgl-project/sglang](https://github.com/sgl-project/sglang) (Apache-2.0).
