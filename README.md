# sglang-Qwen4-35B-A3B-4090

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/yhfgyyf/sglang-Qwen4-35B-A3B-4090)](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases)
[![HuggingFace DMTP-FP8](https://img.shields.io/badge/HuggingFace-DMTP--FP8-orange.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8)
[![ModelScope DMTP-FP8](https://img.shields.io/badge/ModelScope-DMTP--FP8-indigo.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)
[![ModelScope DFlash2-FP8](https://img.shields.io/badge/ModelScope-DFlash2--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**English** | **[中文](README_zh.md)**

Extreme-performance fork of [**SGLang**](https://github.com/sgl-project/sglang) (day-0 Qwen4 commit `b69214f35`) built for serving **`Qwen4-35B-A3B-NVFP4`** and **`Qwen4-35B-A3B-FP8`** (text + native BF16 multimodal vision, **100% lossless target weights & 100% Bit-Exact greedy target `lm_head`**) on a **single RTX 4090 48GB (`sm_89`)** with full 256-expert GPU residency, **19 custom zero-spill SM89 CUDA extensions** + **`FI-SM89-Opt`** CuTe-DSL GDN kernels, and **tri-mode speculative decoding support (auto-detected)**:

- **DMTP-FP8 (`D-MTP` = Native QSA MTP + Parallel DFlash2 Draft — Best Daily Single-Stream `temp=0` Speed)**: Combines Qwen4's native MTP first-token predictor with parallel DFlash2 block-8 drafting, accelerated by **DMTP-1..7 SM89 extreme kernels** + **Hybrid SWA Ring + 1-Layer Full KV** (**`1.46M` NVFP4 / `345K` FP8 GPU KV**). Achieves highest real-world daily acceptance length (**`al=3.555` NVFP4 / `3.270` FP8**, **`333.3 tok/s` NVFP4 / `265.3 tok/s` FP8** daily `temp=0` mean — **+22% over DFlash2 on NVFP4**, **+13% over DFlash2 on FP8**) and **`3,990` FP8 `B=10` / `8,197` NVFP4 `B=32`** pure-VRAM high-hit wall throughput (up to **`11,100` NVFP4 / `4,535` FP8** peak).
- **DFlash2-FP8 (`block_size=8` — Max GPU KV Capacity, Fastest Prefill & High-Hit / Math / Code)**: Legacy `Qwen4-35B-A3B-Dflash2-FP8` with zero target MTP dependency, delivering the largest pure-VRAM KV capacity (**`1.97M` NVFP4 `@0.89` / `~2.14M` `@0.91`**, **`554.6K` FP8 `@0.93`**), fastest Cold Prefill (**`26.8K` NVFP4 / `26.4K` FP8**), and top high-hit / math / code throughput (**`749.9` NVFP4 / `632.8` FP8 `B=1`**, **`9,752` NVFP4 `B=32` wall / `11,089` peak**, Math **`590.5` NVFP4 / `509.7` FP8**).
- **Zero-Extra-VRAM Optimized Native MTP (`NEXTN`, `steps=3, topk=1, draft_tokens=4` — Best Concurrent Unshared Coding & Zero External Draft Weights)**: Uses only Qwen4's built-in MTP layer with **5 zero-extra-VRAM SM89 optimizations** (`MTP-0` early `embed_tokens`/`lm_head` sharing + SM89 Block-128 FP8 MTP MoE saving **`-865 MB`** permanent VRAM on NVFP4 and **`+2.21×`** KV on FP8, `MTP-1` QSA-aligned KV-only split prefill, `MTP-2` Last-Token Draft Extend + QSA index sharing + Split QKV, `MTP-3` Target Verify 100% Bit-Exact CS-INT8 ArgMax + Fused BF16 Sparse Top-K, `MTP-4` zero-VRAM MTP CS-INT8 `lm_head+argmax`). Expands GPU KV from **`1.44M → 1.86M` (+29.4% NVFP4)** and **`242.6K → 535.2K` (+120.6% FP8)**, speeds up stock MTP by **+17% to +26%** across all workloads, and **ranks #1 in unshared concurrent coding** (**`3,135 tok/s` NVFP4 `B=32` [+21% vs DFlash2, +18% vs DMTP]**, **`1,088 tok/s` FP8 `B=10` [+13% vs DFlash2, +10% vs DMTP]**) and **warmed `B=8` concurrent daily mix** (**`792.8` NVFP4 / `532.3` FP8** wall, **`1,102` / `831`** peak)!

---

## Measured 3-Way Comparison (Single RTX 4090 48GB, Pure-VRAM Apples-to-Apples)

> All three speculative decoding modes are benchmarked on identical **Pure-VRAM** target configs (**NVFP4**: `MEM_FRAC=0.89, B=32, Mamba=128`; **FP8**: `MEM_FRAC=0.93, B=10, Mamba=48`; no HiCache) using the exact same prompts and scripts. Target weights stay **100% checkpoint-native** and greedy Target `lm_head` uses **100.000% Bit-Exact Cauchy-Schwarz INT8 Screening + BF16 Verification**.
> Note on metrics: `al` = average accepted tokens per target step (incl. 1 bonus token; max `4.0` for MTP `s3/d4`, max `8.0` for DFlash2/DMTP `b8`); `ar` = per-draft-slot hit rate `= (al - 1) / (draft_width - 1)`.

### 1. `Qwen4-35B-A3B-NVFP4` — Native MTP (Stock → Opt) vs DFlash2-FP8 vs DMTP-FP8 (`MEM_FRAC=0.89`, `B=32`)

| Workload (`NVFP4`, Pure-VRAM `0.89`) | Stock MTP (`s3/d4`) | **Opt MTP (`s3/d4`, 0 extra VRAM)** *(tps / `al` / `ar`)* | **DFlash2-FP8 (`b8`)** *(tps / `al` / `ar`)* | **DMTP-FP8 (`b8`)** *(tps / `al` / `ar`)* |
|---|---:|---:|---:|---:|
| **GPU KV Capacity (tokens)** | `1,440,512` | **`1,863,808`** (`+29.4%`, `-865 MB`) | **`1,972,352`** 🏆 | `1,464,640` |
| **Cold Prefill `47.2K / 55.1K / 70.7K / 117.6K`** | `25.4K / 24.3K / 25.2K / 24.7K` | `26.6K / 26.2K / 26.4K / 25.8K` | **`26.8K / 26.5K / 26.5K / 26.0K`** 🏆 | `25.7K / 25.7K / 25.9K / 25.4K` |
| **Batched Prefill `B=4 × 6K` / Prefix `68.4K` TTFT `B=1`** | `24.6K` / `53.2 ms` | `25.3K` / **`58.8 ms`** 🏆 | **`25.5K`** 🏆 / `64.4 ms` | `23.9K` / `115.7 ms` |
| **Math / CN+Code Quality (`temp=0`)** | `281.3` / `256.8` | `311.6` (`3.47`/`82%`) / `323.5` (`3.46`/`82%`) | **`590.5`** (`5.38`/`63%`) / **`552.5`** (`5.53`/`65%`) 🏆 | `446.4` (`4.46`/`50%`) / `417.9` (`4.48`/`50%`) |
| **`B=1` Standard Median (`temp=0`)** | `194.4` | `222.9` / `2.393` / `46.3%` | **`268.3`** / **`3.134`** / `30.4%` 🏆 | `234.1` / `2.510` / `21.4%` |
| **Unshared Coding `B=10` (per-req)** | `1,129` (`136.4`) | **`1,380.0`** (`162.6`) / `2.680` / `56.0%` 🏆 | `1,285.4` (`155.7`) / `2.907` / `27.3%` | `1,245.6` (`143.9`) / `2.760` / `25.5%` |
| **Unshared Coding `B=24` (per-req)** | `2,242` (`108.5`) | **`2,598.4`** (`124.4`) / `2.670` / `55.7%` 🏆 | `2,284.2` (`112.1`) / `2.650` / `23.7%` | `2,294.6` (`108.9`) / `2.820` / `26.0%` |
| **Unshared Coding `B=32` (per-req)** | `2,741` (`97.0`) | **`3,134.7`** (`113.6`) / `2.593` / `53.3%` 🏆 | `2,589.3` (`97.6`) / `2.715` / `24.5%` | `2,662.0` (`96.7`) / `2.795` / `25.5%` |
| **High-Hit `B=1` (`bench_true_hh`)** | `295.7` (`13.53ms`) | `356.0` (`11.24ms`) / `4.000` / `100%` | **`749.9`** (`10.60ms`) / `7.950` / `99.3%` 🏆 | `735.7` (`10.84ms`) / `7.975` / `99.6%` |
| **High-Hit `B=10 / B=24 / B=32`** | `2,484 / 4,096 / 5,225` | `2,645 / 5,163 / 6,188` (`al=4.000`) | **`4,453 / 8,706 / 9,752`** (`al≈7.99`) 🏆 | `4,215 / 8,012 / 8,197` (`al≈7.94`) |
| **Daily `temp=0` (11 prompts mean)** | `210.7` (`2.853`/`61.7%`) | `264.8` (`+25.7%`) / `3.008` / `67.0%` | `273.1` / `2.807` / `25.8%` | **`333.3`** / **`3.555`** / `36.6%` 🏆 |
| **Daily `temp=0` Ultra-Long `232K–245K`** | `200.5` (`2.778`/`59.3%`) | `252.8` (`+26.1%`) / `2.945` / `64.8%` | **`336.8`** / `3.537` / `36.3%` 🏆 | `325.3` / **`3.663`** / `38.2%` |
| **Daily `temp=1` (11 prompts mean)** | `194.5` (`2.687`/`56.2%`) | `228.0` (`+17.2%`) / `2.739` / `58.0%` | **`261.3`** / `2.897` / `27.1%` 🏆 | `260.6` / **`2.933`** / `27.6%` |
| **Daily Concurrent `B=8` (`temp=1.0`, warmed)** | `752.1` (pk `894`) | **`792.8`** (pk **`1,049–1,102`**) / `2.58–2.86` / `53–62%` 🏆 | `661–673` (pk `854–967`) / `2.33–2.58` / `19–23%` | `743–768` (pk `985–1,027`) / `2.82–3.05` / `26–29%` |
| **Vision + Logprob + NIH (`64K/128K/256K`)** | PASS | **PASS (NIH 3/3)** | **PASS** *(NIH 2/3)* | **PASS** *(NIH 2/3)* |

### 2. `Qwen4-35B-A3B-FP8` — Native MTP (Stock → Opt) vs DFlash2-FP8 vs DMTP-FP8 (`MEM_FRAC=0.93`, `B=10`)

| Workload (`FP8`, Pure-VRAM `0.93`) | Stock MTP (`s3/d4`) | **Opt MTP (`s3/d4`, 0 extra VRAM)** *(tps / `al` / `ar`)* | **DFlash2-FP8 (`b8`)** *(tps / `al` / `ar`)* | **DMTP-FP8 (`b8`)** *(tps / `al` / `ar`)* |
|---|---:|---:|---:|---:|
| **GPU KV Capacity (tokens)** | `242,624` *(OOM >242K)* | **`535,168`** (**`2.21×`** vs stock!) | **`554,624`** 🏆 | `345,216` *(`1.38M` w/ 3× HiCache)* |
| **Cold Prefill `47.2K / 55.1K / 70.7K / 117.6K`** | `25.6K / 25.5K / 25.6K / 24.9K` | `26.2K / 26.0K / 26.0K / 25.4K` | **`26.4K / 26.2K / 26.2K / 25.6K`** 🏆 | `25.6K / 25.4K / 25.6K / 25.1K` |
| **Batched Prefill `B=4 × 6K` / Prefix `68.4K` TTFT `B=1`** | `24.7K` / — | **`25.1K`** 🏆 / **`76.1 ms`** 🏆 | `24.9K` / `84.6 ms` | `23.5K` / `89.3 ms` |
| **Math / CN+Code Quality (`temp=0`)** | `270.2` / `226.5` | `320.2` (`3.50`/`83%`) / `278.5` (`3.22`/`74%`) | **`509.7`** (`5.73`/`67%`) / **`394.1`** (`5.02`/`58%`) 🏆 | `400.6` (`4.69`/`53%`) / `330.1` (`3.84`/`41%`) |
| **`B=1` Standard Median (`temp=0`)** | `202.7` | **`221.1`** / **`2.516`** / `50.4%` 🏆 | `200.1` / `2.381` / `19.8%` | `199.6` / `2.405` / `20.3%` |
| **Unshared Coding `B=10` (per-req)** | `943.8` (`105.4`) | **`1,087.9`** (`125.6`) / `2.803` / `60.3%` 🏆 | `963.3` (`112.3`) / `3.080` / `30.0%` | `987.7` (`112.3`) / `2.960` / `28.3%` |
| **High-Hit `B=1` (`bench_true_hh`)** | `297.9` (`13.43ms`) | `353.6` (`11.31ms`) / `4.000` / `100%` | **`632.8`** (`12.41ms`) / `7.850` / `97.9%` 🏆 | `618.8` (`12.85ms`) / `7.950` / `99.3%` |
| **High-Hit `B=10` (`bench_true_hh`)** | `2,270` (`17.62ms`) | `2,614` (`15.30ms`) / `4.000` / `100%` | `3,669` (`21.64ms`) / `7.940` / `99.1%` | **`3,989.5`** (`19.91ms`) / `7.942` / `99.2%` 🏆 |
| **Daily `temp=0` (11 prompts mean)** | `229.6` *(n=8)* | `256.0` / `2.881` / `62.7%` | `234.8` / `2.830` / `26.1%` | **`265.3`** / **`3.270`** / `32.4%` 🏆 |
| **Daily `temp=0` Ultra-Long `232K–245K`** | OOM (`<245K`) | `254.9` / `2.892` / `63.0%` | **`285.8`** / **`3.535`** / `36.0%` 🏆 | `266.9` / `3.505` / `35.7%` |
| **Daily `temp=1` (11 prompts mean)** | `197.7` *(n=8)* | **`229.8`** / `2.744` / `58.3%` 🏆 | `214.2` / `2.757` / `25.0%` | `228.5` / **`2.998`** / `28.6%` |
| **Daily `temp=1` Ultra-Long `232K–245K`** | OOM (`<245K`) | **`241.3`** / `2.929` / `64.4%` 🏆 | `214.7` / `2.827` / `26.1%` | `218.3` / **`3.217`** / `31.7%` |
| **Daily Concurrent `B=8` (`temp=1.0`, warmed)** | `579.2` (pk `783`) | **`532.3`** (pk **`830.9`**) / `2.46–2.75` / `49–58%` 🏆 | `511.9` (pk `726.0`) / `2.31–2.44` / `19–21%` | `334.6` *(Pure-VRAM evict; w/ 3× HiCache `549.1`)* / pk `813.1` |
| **Vision + Logprob + NIH (`64K/128K/256K`)** | PASS | **PASS (NIH 3/3)** | **PASS (NIH 3/3)** | **PASS (NIH 3/3)** |

> **Which speculative mode to choose?**
> - **DMTP-FP8**: Best for **single-user daily conversations (`temp=0`) and medium/long interactive chat (`2K–128K`)** (`333.3` NVFP4 / `265.3` FP8 daily mean) while still hitting `~736 / 8,197` NVFP4 and `3,990` FP8 `B=10` high-hit.
> - **DFlash2-FP8**: Best for **maximum GPU KV capacity (`1.97M–2.14M` NVFP4 / `555K` FP8)**, **fastest Prefill (`26.8K`)**, **high-hit editing/math/code (`750 / 9,752` NVFP4)**, and **232K–245K `temp=0`**.
> - **Optimized Native MTP (`--spec-mode mtp`, no extra draft download)**: Best for **high-concurrency unshared coding (`B=10/24/32` #1 on both NVFP4 `3,135` & FP8 `1,088`)**, **concurrent daily mix (`B=8` #1)**, **zero extra VRAM overhead** (`1.86M` NVFP4 / `535K` FP8 KV), and **FP8 `temp=1` daily & standard `B=1`**.

---

## 1. Unlock RTX 4090 Tensor Core / FP8 Throughput (Required)

Stock consumer RTX 4090 GPUs cap Tensor Core throughput at half rate. Unlock full-rate `sm_89` compute (~`654 TFLOPS` FP8 / `330 TFLOPS` BF16) with [**JustAResearcher/gpu-unlock-ada**](https://github.com/JustAResearcher/gpu-unlock-ada).

```bash
bash scripts/unlock_4090_fp8.sh
# Cold power-off and power back on, then verify:
sglang-qwen4-check-env
```

---

## 2. Weights (ModelScope & HuggingFace)

> **Note for DMTP**: Ensure your `Qwen4-35B-A3B-NVFP4` or `Qwen4-35B-A3B-FP8` target checkpoint includes the updated native MTP weights (`mtp.*` tensors). Legacy `DFlash2-FP8` works with or without target MTP weights.

| Model | ModelScope | HuggingFace | Notes |
|---|---|---|---|
| **Qwen4-35B-A3B-NVFP4** (Target, Recommended) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | `24.6 GB` VRAM, `B=32`, up to `1.46M` (DMTP) / `2.14M` (DFlash2) GPU KV |
| **Qwen4-35B-A3B-FP8** (Target) | [Qwen/Qwen4-35B-A3B-FP8](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B-FP8) | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | `37.7 GB` VRAM, `B=10`, `345K–554K` GPU / `1.38M–2.22M` HiCache |
| **Qwen4-35B-A3B-DMTP-FP8** (Draft, **Recommended**) | [yhfgyyf/Qwen4-35B-A3B-DMTP-FP8](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8) | [yhfgyyf/Qwen4-35B-A3B-DMTP-FP8](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8) | `520 MB`, Per-Channel MSE FP8, best daily hit rate (**+9–18%** daily decode) |
| **Qwen4-35B-A3B-dmtp** (Original BF16 DMTP) | [piggyshen/Qwen4_35B_A3B_dmtp](https://modelscope.cn/models/piggyshen/Qwen4_35B_A3B_dmtp) | [Piggy12/Qwen4-35B-A3B-dmtp](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) | `685 MB` BF16 DMTP draft |
| **Qwen4-35B-A3B-Dflash2-FP8** (Legacy Draft) | [yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) | [yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) | `534 MB`, max pure-VRAM KV (`~2.14M` NVFP4), no target MTP needed |

Download via ModelScope:

```bash
pip install -U modelscope
# Recommended NVFP4 target (or swap with Qwen/Qwen4-35B-A3B-FP8 for FP8)
modelscope download --model RadixArk/Qwen4-35B-A3B-NVFP4 --local_dir ./models/Qwen4-35B-A3B-NVFP4

# Recommended DMTP-FP8 draft (best real-world daily/coding/long-context speed)
modelscope download --model yhfgyyf/Qwen4-35B-A3B-DMTP-FP8 --local_dir ./models/Qwen4-35B-A3B-DMTP-FP8

# Optional: legacy DFlash2-FP8 draft (max pure-VRAM KV)
modelscope download --model yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8 --local_dir ./models/Qwen4-35B-A3B-Dflash2-FP8
```

---

## 3. Environment & Installation

Requirements: Linux x86_64, RTX 4090 **48GB** (`sm_89`, unlocked), **60+ GB Host RAM** (for pinned PLE N-gram table + optional HiCache / Lazy-Host UVA), Python 3.12, CUDA 12.8/13.0, PyTorch (with `sglang-kernel`, `triton`, and `flashinfer-python >= 0.7.4` + `nvidia-cutlass-dsl >= 4.8.0` for `FI-SM89-Opt`).

### Option A: Install Prebuilt Wheels from Releases (Recommended)

```bash
conda create -n qwen4 python=3.12 -y && conda activate qwen4

# 1. Install PyTorch + Triton + sglang-kernel + transformers (matching your CUDA toolkit)
pip install torch triton sglang-kernel transformers

# 2. Install FlashInfer 0.7.6.post1 (pulls nvidia-cutlass-dsl>=4.8.0 & apache-tvm-ffi for FI-SM89-Opt)
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.5.0/flashinfer_python-0.7.6.post1-py3-none-any.whl

# 3. Install prebuilt sglang-qwen4-4090 v2.5.0 wheel (Python 3.12 + CUDA 13.0; bundles all 19 SM89 .so kernels + auto-JIT fallback)
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.5.0/sglang_qwen4_4090_cu130-2.5.0-cp312-cp312-linux_x86_64.whl
```

### Option B: Install from Source

```bash
git clone https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090.git
cd sglang-Qwen4-35B-A3B-4090
pip install -U "flashinfer-python>=0.7.4"
pip install --no-build-isolation -e .
sglang-qwen4-build-ext --into-pkg-lib
```

Verify GPU unlock, `FI-SM89-Opt`, and all **19 SM89 CUDA extensions**:

```bash
sglang-qwen4-check-env
```

---

## 4. Launch Server (DMTP, DFlash2 & Native MTP Auto-Detected)

Both `sglang-qwen4-4090` and `scripts/launch_server.sh` **automatically detect**:
1. **Target precision (`NVFP4` vs `FP8`)** from `hf_quant_config.json` / model path (`--quant-mode nvfp4|fp8`), and
2. **Speculative decoding mode (`DMTP` vs `DFlash2` vs `Native MTP`)** (`--spec-mode dmtp|dflash2|mtp`; omitting `--draft-model-path` automatically launches zero-extra-VRAM Native MTP `steps=3, topk=1, draft_tokens=4`!).

### Mode A: DMTP-FP8 (Best Real-World Daily `temp=0` & Medium/Long Interactive Chat)

```bash
# NVFP4 + DMTP-FP8 (B=32, 1.46M GPU KV @ 0.89; add --hicache-ratio 1.5 for 3.66M L1+L2)
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-NVFP4 \
  --draft-model-path ./models/Qwen4-35B-A3B-DMTP-FP8 \
  --host 0.0.0.0 --port 30000

# FP8 + DMTP-FP8 (B=10, 345K GPU KV + 1.04M HiCache = 1.38M L1+L2 @ 0.93)
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-DMTP-FP8 \
  --host 0.0.0.0 --port 30000

# Or via script (just swap MODEL_PATH / DRAFT_MODEL_PATH):
MODEL_PATH=./models/Qwen4-35B-A3B-NVFP4 \
DRAFT_MODEL_PATH=./models/Qwen4-35B-A3B-DMTP-FP8 \
PORT=30000 bash scripts/launch_server.sh
```

### Mode B: DFlash2-FP8 (Max Pure-VRAM KV Capacity, Fastest Prefill & High-Hit / Math / Code)

```bash
# NVFP4 + DFlash2-FP8 (B=32, 1.97M @ 0.89 / ~2.14M @ 0.91 Pure-VRAM KV)
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-NVFP4 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --host 0.0.0.0 --port 30000

# FP8 + DFlash2-FP8 (B=10, 554.6K GPU KV + 1.66M HiCache = 2.22M L1+L2 @ 0.93)
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --host 0.0.0.0 --port 30000
```

### Mode C: Zero-Extra-VRAM Native MTP (`steps=3, topk=1, draft_tokens=4` — Best High-Concurrency Coding, No Draft Download)

```bash
# NVFP4 + Optimized Native MTP (B=32, 1.86M Pure-VRAM KV @ 0.89, 3,135 tok/s Coding B=32!)
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-NVFP4 \
  --host 0.0.0.0 --port 30000

# FP8 + Optimized Native MTP (B=10, 535.2K Pure-VRAM KV @ 0.93, 1,088 tok/s Coding B=10!)
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --host 0.0.0.0 --port 30000

# Or via script (omit DRAFT_MODEL_PATH or set SPEC_MODE=mtp):
MODEL_PATH=./models/Qwen4-35B-A3B-NVFP4 SPEC_MODE=mtp PORT=30000 bash scripts/launch_server.sh
```

### Mode D: FP8 Lazy-Pinned Host UVA Dual-Tier KV (`1M` Single-Request / `10×105K` Unshared)

```bash
SGLANG_QSA_LAZY_HOST_KV=1 sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-DMTP-FP8 \
  --hicache-ratio 0 --max-mamba-cache-size 48 \
  --host 0.0.0.0 --port 30000
```

> **Tip (FP8 Max-KV Mode)**: Under FP8 DMTP, setting `SGLANG_QWEN4_SM89_CS_LM_HEAD=0` frees the `489 MB` Cauchy-Schwarz INT8 Target `lm_head` cache (while keeping the `256 MB` W4 Draft `lm_head` active), adding `~+55K` extra GPU KV tokens (`+220K` with 3× HiCache).

---

## 5. Tests & Benchmarks

```bash
# SM89 shared kernel parity + CUDA Graph changed-input replay tests
python3 tests/test_sm89_kernels.py

# SM89 NVFP4 MoE real-weight parity & latency benchmark (vs FP32 ref & Marlin)
python3 tests/test_sm89_nvfp4_moe.py --model-dir ./models/Qwen4-35B-A3B-NVFP4

# End-to-end Prefill / B=1 Decode / Multi-Conc Decode / Vision benchmark (add --stress-1m for 10x105K UVA test)
python3 tests/bench_server.py --base-url http://127.0.0.1:30000
```

## License

Apache License 2.0 (see [LICENSE](LICENSE)). Forked from [sgl-project/sglang](https://github.com/sgl-project/sglang) (Apache-2.0). DMTP algorithm credits: [D-MTP (arXiv:2611.37561)](https://sylvan820.github.io/D-MTP/).
