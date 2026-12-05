# sglang-Qwen4-35B-A3B-4090

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/yhfgyyf/sglang-Qwen4-35B-A3B-4090)](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)
[![ModelScope DFlash2-FP8](https://img.shields.io/badge/ModelScope-DFlash2--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**English** | **[中文](README_zh.md)**

Extreme-performance fork of [**SGLang**](https://github.com/sgl-project/sglang) (day-0 Qwen4 commit `b69214f35`) built for serving **`Qwen4-35B-A3B-FP8`** (text + native BF16 multimodal vision, **zero online target-weight quantization**) on a **single RTX 4090 48GB (`sm_89`)** with full 256-expert GPU residency, custom SM89 CUDA kernels, **DFlash2-FP8** speculative decoding, **ReplaySSM** (`-2.46 GB` VRAM & `27.6 ms/step` B=10), and native **NVFP4 + QSA + Mamba Unified Radix Prefix Cache & Memory HiCache (`665K` GPU / `2.66M` L1+L2 context)**.

---

## Measured Performance (Single RTX 4090 48GB, Native Checkpoint Weights)

| Workload | Baseline SGLang | **This Repo (Native Weights)** | Speedup |
|---|---:|---:|---:|
| **Single-Conc Prefill** (20K–48K cold) | `1,950 tok/s` | **`20,140 tok/s`** avg (peak **`20,733 tok/s`**, **0% target quantization**) | **10.3–10.6×** |
| **Prefix Cache TTFT** (48.5K / 434K) | `~24.8 s` (48.5K cold) | **`47.5 ms`** L1 / **`70.1 ms`** L2 RAM (48.5K); **`212.9 ms`** L1 (434K) | **36–113× vs cold** |
| **Single-Conc Decode (B=1)** | `33.5 tok/s` | **Up to `530.4 tok/s`** (`13.4–14.0 ms/step`, typical `203–380 tok/s`, `245.6 tok/s` @ 634K HBM) | **6.1–15.8×** |
| **10-Conc Decode (B=10)** | `~123 tok/s` | **Up to `2,462.5 tok/s`** (`27.6 ms/step` w/ ReplaySSM, full CUDA Graph) | **Up to 20.0×** |
| **KV Cache Capacity (Pure HBM / L1+L2)** | `1.05M` (with expert swap) | **`665,088` GPU HBM** / **`2.66M` HiCache** (or **`~1.66M–1.86M`** Lazy-Host UVA) | **Zero swap** |

Key optimizations: zero `paged_experts` PCIe swapping (all 256 experts on GPU), 100% untouched checkpoint weights (no startup quantization of dense/visual/HC/`lm_head`), **`--enable-linear-replayssm-spec`** (`-2.46 GB` VRAM, doubles GPU HBM KV `329K→665K` & speeds up B=10 decode `39.2→27.6 ms/step`), native **NVFP4 (`fp4_e4m3_block16` + block scales) + QSA Indexer + Mamba Unified Radix Prefix Cache & Memory HiCache**, Decode/Verify/Draft full CUDA Graphs (`98.2%–99.1%` GPU busy), 11 zero-spill SM89 CUDA extensions — including unlocked-4090 large-tile `256×128` BF16 `cuBLASLt` GEMM (`L2 94%→70%`, `TC 61%→91–95%`), SM89 port of [**QwenLM/FlashQLA**](https://github.com/QwenLM/FlashQLA) fused GDN chunked prefill (`2.60×` vs FLA Triton), zero-spill FP32-accum `moe_decode_v5` (`93.9%` DRAM), `qsa_decode_nvfp4_tc_split`, `dflash_draft_splitkv_bf16`, fused `silu_mul_quant_fp8_g128`, and `DFlashDraftKVRing`.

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

Requirements: Linux x86_64, RTX 4090 **48GB** (`sm_89`, unlocked), **60+ GB Host RAM** (for pinned PLE N-gram table + Memory HiCache / Lazy-Host UVA), Python 3.12, CUDA 12.8/13.0, PyTorch (with `sglang-kernel` and `triton`).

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

Default launch parameters use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `--mem-fraction-static 0.93`, and `--enable-linear-replayssm-spec` (freeing `2.46 GB` VRAM, doubling GPU HBM KV `329K→665K`, accelerating B=10 decode `39.2→27.6 ms/step`, and passing 4/4 worst-case burst/634K/vision stress tests with `>=647 MiB` free VRAM). Both modes below support `10` concurrent requests, full `bs=[1,2,4,6,8,10]` CUDA Graphs, and 0% target-weight quantization:

> **Note:** `scripts/launch_server.sh` and source installs already enable these defaults. The `sglang-qwen4-4090` CLI examples below pass them explicitly so they work directly with the prebuilt `v1.0.0` `.whl` without rebuilding.

### Context Length & Concurrency Comparison: HiCache vs. Lazy-Host UVA

| Dimension | **Mode 1: Memory HiCache (Default)** | **Mode 2: Lazy-Pinned Host UVA** |
|---|---|---|
| **Single-Request Active Context** | Up to **`665K`** pure GPU HBM (verified `634K` @ `245.6 tok/s`, exact needle recall) | Up to **`1M`** single request (`~610K–816K` GPU hot + `1.05M` UVA) |
| **Total KV / Prefix Cache Capacity** | **`2.66M`** (`665K` GPU L1 + `2.00M` RAM L2) + **`193`** Mamba slots (`48` GPU + `145` RAM) | **`~1.66M`** (`~610K` GPU + `1.05M` UVA, Radix on) or **`~1.86M`** (`~816K` GPU + `1.05M` UVA, Radix off) |
| **10-Conc (Shared Prefix)** | **Best** — 10 reqs share 1 HBM KV copy (`2,462.5 tok/s`), `47–70 ms` L1/L2 prefix TTFT | Supported with Radix on (`48` GPU Mamba slots only; no L2 RAM prefix cache) |
| **10-Conc (Unshared / Independent)** | Up to **`~66K/req`** active concurrently (`665K` active HBM total); larger bursts auto-queue | Up to **`10×105K` (`1.05M` active tokens)** concurrently without queuing |
| **Decode Speed & Boot Host RAM** | **Always 100% HBM speed**; pre-allocates `~16.9 GB` RAM (`--hicache-ratio 3.0`) | Hot tokens at HBM speed, cold UVA spill read over PCIe; **`0 B` pinned at boot** |
| **Recommended For** | Multi-turn chat, coding agents, RAG/shared prefixes, peak multi-conc throughput (`<=665K` active) | Single-request `700K–1M` ultra-long docs, `10×100K` completely unshared concurrent bursts, low-RAM hosts |

### Mode 1: Native NVFP4 Radix Prefix Cache + Memory HiCache (Default)

```bash
# CLI (works directly with the v1.0.0 prebuilt wheel & source installs)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --mem-fraction-static 0.93 --hicache-ratio 3.0 \
  --enable-linear-replayssm-spec \
  --host 0.0.0.0 --port 30000

# Or via script (mem=0.93, expandable_segments, ReplaySSM, hicache-ratio=3.0 are defaults)
MODEL_PATH=./models/Qwen4-35B-A3B-FP8 \
DRAFT_MODEL_PATH=./models/Qwen4-35B-A3B-Dflash2-FP8 \
PORT=30000 bash scripts/launch_server.sh
```

### Mode 2: Lazy-Pinned Host UVA Dual-Tier KV (`1M` Single-Request / `10×105K` Unshared)

Sets `SGLANG_QSA_LAZY_HOST_KV=1` and disables HiCache (`--hicache-ratio 0`). Allocates `0 B` host RAM at boot and lazily pins UVA cold NVFP4 KV pages only when active KV exceeds GPU HBM:

```bash
# CLI — with GPU Radix Prefix Cache (~610K GPU hot + 1.05M UVA = ~1.66M active KV)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True SGLANG_QSA_LAZY_HOST_KV=1 sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --mem-fraction-static 0.93 --hicache-ratio 0 --max-mamba-cache-size 48 \
  --enable-linear-replayssm-spec \
  --host 0.0.0.0 --port 30000

# CLI — max GPU hot KV without Radix Cache (~816K GPU hot + 1.05M UVA = ~1.86M active KV)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True SGLANG_QSA_LAZY_HOST_KV=1 sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --mem-fraction-static 0.93 --hicache-ratio 0 --disable-radix-cache --max-mamba-cache-size 10 \
  --enable-linear-replayssm-spec \
  --host 0.0.0.0 --port 30000

# Or via script (add DISABLE_RADIX_CACHE=1 MAX_MAMBA_CACHE_SIZE=10 for ~816K+1.05M mode)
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
