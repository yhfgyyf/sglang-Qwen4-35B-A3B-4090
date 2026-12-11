# sglang-Qwen4-35B-A3B-4090

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/yhfgyyf/sglang-Qwen4-35B-A3B-4090)](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases)
[![HuggingFace DMTP-FP8](https://img.shields.io/badge/HuggingFace-DMTP--FP8-orange.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8)
[![ModelScope DMTP-FP8](https://img.shields.io/badge/ModelScope-DMTP--FP8-indigo.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)
[![ModelScope DFlash2-FP8](https://img.shields.io/badge/ModelScope-DFlash2--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**English** | **[中文](README_zh.md)**

Extreme-performance fork of [**SGLang**](https://github.com/sgl-project/sglang) (day-0 Qwen4 commit `b69214f35`) built for serving **`Qwen4-35B-A3B-NVFP4`** and **`Qwen4-35B-A3B-FP8`** (text + native BF16 multimodal vision, **100% lossless target weights & 100% Bit-Exact greedy target `lm_head`**) on a **single RTX 4090 48GB (`sm_89`)** with full 256-expert GPU residency, **19 custom zero-spill SM89 CUDA extensions** + **`FI-SM89-Opt`** CuTe-DSL GDN kernels, and **tri-mode speculative decoding support (auto-detected)**:

- **What's New in `v2.6.0` (Nsight Roofline SM89 Pass — 100% Bit-Exact / Lossless Target)**:
  - **Prefill (`+3.5% ~ +5.5%` across all 6 modes -> `27.8K` cold / `30.8K` 128K Chat-NIH)**: Fixed `QSA_PF_V24` (`FWHT-256` + `535 TOPS` INT8 QK + `660 TFLOPS` FP8 PV, enabled by default, `-8.96 ms/chunk`, 32K–256K Needle **100% PASS**), enabled `FI-SM89-Opt` Prefill GDN **Sigmoid** Fused Gated RMSNorm (`gdn_ln: 120× → 0×`, `-13.85 ms / 4×8K`) + full startup prewarm (zero cold JIT stall), added NVFP4 MoE Prefill `mslab_w2` `Ws` prefetch (`-3.30 ms`), and tightened QSA indexer L2 workspace budget (`128 → 64 MB`).
  - **Decode (`NVFP4 HH B=32` breaks `10,335 wall / 11,818 peak tok/s`!)**: Added `FWHT-2048` + `1-Barrier v26` Bit-Exact CS-INT8 Target `lm_head` (`M=256: 920 → 691 μs`) & zero-spill `1bar_v26_topk` Draft `lm_head`, routed fused `in_proj_qkvzba` (`N=12352, K=2048`) to `sm89_bf16_lt_v2` (`B=32: 97.4 → 69.6 μs`, `-0.83 ~ -1.14 ms/step`), and wired greedy Draft `M <= 192` (`B=1..24`) in DFlash2/DMTP to W4 Group-32 + exact BF16 Top-64 rerank (`-214 μs/step @ B=1`, `-177..261 μs/step @ B=10`, while `B=32 M=224` stays on faster `1bar_v26_topk`).
- **DMTP-FP8 (`D-MTP` = Native QSA MTP + Parallel DFlash2 Draft — Best Daily Single-Stream `temp=0` & `temp=1` Speed)**: Combines Qwen4's native MTP first-token predictor with parallel DFlash2 block-8 drafting, accelerated by **DMTP-1..7 SM89 extreme kernels** + **Hybrid SWA Ring + 1-Layer Full KV** (**`1.46M` NVFP4 / `345K` FP8 GPU KV**). Achieves highest real-world daily acceptance length (**`al=3.407` NVFP4 / `3.432` FP8**, **`320.4 tok/s` NVFP4 / `277.3 tok/s` FP8** daily `temp=0` mean and **`282.0` NVFP4 / `239.5` FP8** daily `temp=1` mean), plus **`10,220` NVFP4 `B=32`** and **`3,834` FP8 `B=10`** (`4,583` peak) pure-VRAM high-hit wall throughput.
- **DFlash2-FP8 (`block_size=8` — Fastest Prefill, Highest High-Hit / Math / Code & Largest KV)**: Zero target MTP dependency, delivering **`1.93M` NVFP4 `@0.89` (`1.97M` w/ `W4=0`, `~2.10M` `@0.91`)** and **`509K` FP8 `@0.93` (`554.6K` w/ `W4=0`)** GPU KV, fastest Cold Prefill (**`27.8K` NVFP4 / `27.5K` FP8**, **`30.8K`** on 128K Chat-NIH), and top high-hit / math / code throughput (**`756.6` NVFP4 / `661.9` FP8 `B=1`**, **`10,335` NVFP4 `B=32` wall / `11,818` peak**, Math **`612.4` NVFP4 / `461.3` FP8**).
- **Zero-Extra-VRAM Optimized Native MTP (`NEXTN`, `steps=3, topk=1, draft_tokens=4` — Best High-Concurrency Unshared Coding & Zero External Draft Weights)**: Uses only Qwen4's built-in MTP layer with **5 zero-extra-VRAM SM89 optimizations** (`MTP-0..4`), expanding GPU KV from **`1.44M → 1.86M` (+29.4% NVFP4)** and **`242.6K → 535.2K` (+120.6% FP8)**, and **ranking #1 in high-concurrency unshared coding** (**`3,195 tok/s` NVFP4 `B=32`**, **`1,075 tok/s` FP8 `B=10`**) and **warmed `B=8` concurrent daily mix** (**`798.4` NVFP4 / `571.6` FP8** wall, **`1,134` / `905`** peak)!

---

## Measured 3-Way Comparison (`v2.6.0`, Single RTX 4090 48GB, Pure-VRAM Apples-to-Apples)

> All three speculative decoding modes are benchmarked on identical **Pure-VRAM** target configs (**NVFP4**: `MEM_FRAC=0.89, B=32, Mamba=128`; **FP8**: `MEM_FRAC=0.93, B=10, Mamba=48`; no HiCache) using the exact same prompts and scripts. Target weights stay **100% checkpoint-native** and greedy Target `lm_head` uses **100.000% Bit-Exact FWHT-2048 Cauchy-Schwarz INT8 Screening + BF16 Verification**.
> Note on metrics: `al` = average accepted tokens per target step (incl. 1 bonus token; max `4.0` for MTP `s3/d4`, max `8.0` for DFlash2/DMTP `b8`); `ar` = per-draft-slot hit rate `= (al - 1) / (draft_width - 1)`.

### 1. `Qwen4-35B-A3B-NVFP4` — Native MTP (Stock → Opt) vs DFlash2-FP8 vs DMTP-FP8 (`MEM_FRAC=0.89`, `B=32`)

| Workload (`NVFP4`, Pure-VRAM `0.89`) | Stock MTP (`s3/d4`) | **Opt MTP (`s3/d4`, 0 extra VRAM)** *(tps / `al` / `ar`)* | **DFlash2-FP8 (`b8`)** *(tps / `al` / `ar`)* | **DMTP-FP8 (`b8`)** *(tps / `al` / `ar`)* |
|---|---:|---:|---:|---:|
| **GPU KV Capacity (tokens)** | `1,440,512` | **`1,863,808`** (`+29.4%`, `-865 MB`) | **`1,927,168`** 🏆 *(`1.97M` w/ `W4=0`)* | `1,464,640` |
| **Cold Prefill `47.2K / 55.1K / 70.7K / 117.6K`** | `25.4K / 24.3K / 25.2K / 24.7K` | `27.2K / 27.3K / 27.1K / 26.7K` | **`27.6K / 27.8K / 27.6K / 27.3K`** 🏆 *(128K `30.8K`)* | `27.0K / 27.0K / 26.9K / 26.6K` |
| **Batched Prefill `B=4 × 6K` / Prefix `68.4K` TTFT `B=1`** | `24.6K` / `53.2 ms` | `25.4K` / **`64.9 ms`** 🏆 | **`25.7K`** 🏆 / `74.7 ms` | `24.4K` / `70.1 ms` |
| **Math / CN+Code Quality (`temp=0`)** | `281.3` / `256.8` | `331.2` (`3.58`/`86%`) / `315.4` (`3.34`/`78%`) | **`612.4`** (`5.64`/`66%`) / **`498.8`** (`4.85`/`55%`) 🏆 | `455.5` (`4.77`/`54%`) / `432.4` (`4.19`/`46%`) |
| **`B=1` Standard Median (`temp=0`)** | `194.4` | `238.7` / `2.694` / `56.6%` | **`271.5`** / **`2.724`** / `24.6%` 🏆 | `254.8` / `2.533` / `21.9%` |
| **Unshared Coding `B=10` (per-req)** | `1,129` (`136.4`) | `1,360.5` (`152.8`) / `2.633` / `54.7%` | **`1,363.5`** (`154.6`) / `2.840` / `26.5%` 🏆 | `1,272.3` (`148.0`) / `2.847` / `26.3%` |
| **Unshared Coding `B=24` (per-req)** | `2,242` (`108.5`) | **`2,588.1`** (`124.8`) / `2.633` / `54.3%` 🏆 | `2,386.8` (`113.7`) / `2.750` / `25.0%` | `2,403.2` (`113.8`) / `2.800` / `26.0%` |
| **Unshared Coding `B=32` (per-req)** | `2,741` (`97.0`) | **`3,194.7`** (`115.7`) / `2.650` / `55.0%` 🏆 | `2,868.9` (`106.8`) / `2.770` / `25.3%` | `2,789.4` (`101.5`) / `2.743` / `25.0%` |
| **High-Hit `B=1` (`bench_true_hh`)** | `295.7` (`13.53ms`) | `357.8` (`11.18ms`) / `4.000` / `100%` | **`756.6`** (`10.44ms`) / `7.900` / `98.6%` 🏆 | `733.7` (`10.83ms`) / `7.950` / `99.3%` |
| **High-Hit `B=10 / B=24 / B=32`** | `2,484 / 4,096 / 5,225` | `2,967 / 5,190 / 6,494` (`al=4.000`, pk `6,916`) | **`4,544 / 8,691 / 10,335`** (`al≈7.96`, pk **`11,818`**) 🏆 | `4,283 / 8,547 / 10,220` (`al≈7.94`) |
| **Daily `temp=0` (11 prompts mean)** | `210.7` (`2.853`/`61.7%`) | `259.7` / `2.903` / `63.5%` | `282.1` / `2.817` / `26.0%` | **`320.4`** / **`3.407`** / `34.5%` 🏆 |
| **Daily `temp=0` Ultra-Long `232K–245K`** | `200.5` (`2.778`/`59.3%`) | `249.9` / `2.847` / `61.7%` | **`293.5`** / `3.130` / `30.5%` 🏆 | `287.9` / **`3.535`** / `36.3%` |
| **Daily `temp=1` (11 prompts mean)** | `194.5` (`2.687`/`56.2%`) | `235.0` / `2.803` / `60.0%` | `276.2` *(n=10)* / `3.033` / `29.1%` | **`282.0`** / **`3.164`** / `30.9%` 🏆 |
| **Daily Concurrent `B=8` (`temp=1.0`, warmed)** | `752.1` (pk `894`) | **`798.4`** (pk **`1,133.5`**) / `2.613` / `53.7%` 🏆 | `722.5` (pk `972.6`) / `2.440` / `20.7%` | `762.5` (pk `1,080.7`) / `2.857` / `26.7%` |
| **Vision + Logprob + NIH (`64K–256K`) + Chat-NIH (`32K–256K`)** | PASS | **PASS (NIH 3/3 + Chat-NIH 4/4)** | **PASS (NIH 3/3 + Chat-NIH 4/4)** | **PASS (NIH 3/3 + Chat-NIH 4/4)** |

### 2. `Qwen4-35B-A3B-FP8` — Native MTP (Stock → Opt) vs DFlash2-FP8 vs DMTP-FP8 (`MEM_FRAC=0.93`, `B=10`)

| Workload (`FP8`, Pure-VRAM `0.93`) | Stock MTP (`s3/d4`) | **Opt MTP (`s3/d4`, 0 extra VRAM)** *(tps / `al` / `ar`)* | **DFlash2-FP8 (`b8`)** *(tps / `al` / `ar`)* | **DMTP-FP8 (`b8`)** *(tps / `al` / `ar`)* |
|---|---:|---:|---:|---:|
| **GPU KV Capacity (tokens)** | `242,624` *(OOM >242K)* | **`535,168`** (**`2.21×`** vs stock!) 🏆 | `509,120` *(`554.6K` w/ `W4=0`, `2.04M` 3× HiCache)* | `344,960` *(`1.38M` w/ 3× HiCache)* |
| **Cold Prefill `47.2K / 55.1K / 70.7K / 117.6K`** | `25.6K / 25.5K / 25.6K / 24.9K` | `27.1K / 27.2K / 27.0K / 26.6K` | **`27.5K / 27.5K / 27.4K / 26.9K`** 🏆 *(128K `30.3K`)* | `26.5K / 26.8K / 26.7K / 26.4K` |
| **Batched Prefill `B=4 × 6K` / Prefix `68.4K` TTFT `B=1`** | `24.7K` / — | `24.9K` / `84.8 ms` | **`25.4K`** 🏆 / **`71.2 ms`** 🏆 | `23.7K` / `107.7 ms` |
| **Math / CN+Code Quality (`temp=0`)** | `270.2` / `226.5` | `315.8` (`3.45`/`82%`) / `308.1` (`3.40`/`80%`) | **`461.3`** (`4.79`/`54%`) / **`384.1`** (`4.53`/`50%`) 🏆 | `382.8` (`4.18`/`45%`) / `310.5` (`4.25`/`47%`) |
| **`B=1` Standard Median (`temp=0`)** | `202.7` | `228.5` / `2.496` / `49.7%` | **`239.9`** / **`2.906`** / `27.4%` 🏆 | `231.0` / `2.790` / `25.5%` |
| **Unshared Coding `B=10` (per-req)** | `943.8` (`105.4`) | **`1,074.8`** (`121.7`) / `2.700` / `56.7%` 🏆 | `1,018.4` (`117.0`) / `2.863` / `26.3%` | `939.6` (`110.1`) / `2.805` / `26.0%` |
| **High-Hit `B=1` (`bench_true_hh`)** | `297.9` (`13.43ms`) | `356.1` (`11.23ms`) / `4.000` / `100%` | **`661.9`** (`12.09ms`) / `8.000` / `100%` 🏆 | `630.3` (`12.65ms`) / `7.975` / `99.6%` |
| **High-Hit `B=10` (`bench_true_hh`)** | `2,270` (`17.62ms`) | `2,606` (`15.35ms`, pk `2,827`) / `4.000` / `100%` | `3,745` (`21.25ms`, pk `4,296`) / `7.960` / `99.4%` | **`3,834.4`** (`20.76ms`, pk **`4,583`**) / `7.960` / `99.4%` 🏆 |
| **Daily `temp=0` (11 prompts mean)** | `229.6` *(n=8)* | `252.7` / `2.827` / `61.0%` | `242.2` / `2.897` / `27.1%` | **`277.3`** / **`3.432`** / `34.7%` 🏆 |
| **Daily `temp=0` Ultra-Long `232K–245K`** | OOM (`<245K`) | `252.8` / `2.926` / `64.2%` | **`278.8`** / `3.323` / `33.2%` 🏆 | `268.7` / **`3.522`** / `36.0%` |
| **Daily `temp=1` (11 prompts mean)** | `197.7` *(n=8)* | `230.5` / `2.721` / `57.4%` | `225.9` / `2.869` / `26.8%` | **`239.5`** / **`3.280`** / `32.6%` 🏆 |
| **Daily `temp=1` Ultra-Long `232K–245K`** | OOM (`<245K`) | `239.6` / `2.878` / `62.6%` | **`253.7`** / **`3.262`** / `32.3%` 🏆 | `219.7` / `3.157` / `30.8%` |
| **Daily Concurrent `B=8` (`temp=1.0`, warmed)** | `579.2` (pk `783`) | **`571.6`** (pk **`904.9`**) / `2.493` / `49.7%` 🏆 | `415.1` *(Pure-VRAM evict)* / pk `746.4` | `343.5` *(Pure-VRAM evict; w/ 3× HiCache `549`+)* / pk `796.1` |
| **Vision + Logprob + NIH (`64K–256K`) + Chat-NIH (`32K–128K`)** | PASS | **PASS (NIH 3/3 + Chat-NIH 3/3)** | **PASS (NIH 3/3 + Chat-NIH 3/3)** | **PASS (NIH 3/3 + Chat-NIH 3/3)** |

> **Which speculative mode to choose?**
> - **DMTP-FP8**: Best for **single-user daily conversations (`temp=0` & `temp=1`) and medium/long interactive chat (`2K–128K`)** (`320.4 / 282.0` NVFP4 and `277.3 / 239.5` FP8 daily means) while still hitting **`10,220` NVFP4 `B=32`** and **`3,834` FP8 `B=10`** (`4,583` peak) high-hit.
> - **DFlash2-FP8**: Best for **fastest Prefill (`27.8K` / `30.8K` 128K)**, **high-hit editing / math / code (`757 / 10,335` wall / `11,818` peak NVFP4, `662` FP8 `B=1`)**, **`B=1` std**, **`232K–245K` ultra-long**, and **maximum KV capacity** (`1.93M–2.10M` NVFP4; set `SGLANG_DMTP_DRAFT_W4_LM_HEAD=0` for `+45K` extra pure-VRAM KV).
> - **Optimized Native MTP (`--spec-mode mtp`, no extra draft download)**: Best for **high-concurrency unshared coding (`B=24/32` NVFP4 `3,195` & `B=10` FP8 `1,075` #1)**, **concurrent daily mix (`B=8` #1: `798` NVFP4 / `572` FP8)**, and **zero extra VRAM overhead** (`1.86M` NVFP4 / `535K` FP8 KV).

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
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.6.0/flashinfer_python-0.7.6.post1-py3-none-any.whl

# 3. Install prebuilt sglang-qwen4-4090 v2.6.0 wheel (Python 3.12 + CUDA 13.0; bundles all 19 SM89 .so kernels + auto-JIT fallback)
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.6.0/sglang_qwen4_4090_cu130-2.6.0-cp312-cp312-linux_x86_64.whl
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
# NVFP4 + DFlash2-FP8 (B=32, 1.93M @ 0.89 / ~2.10M @ 0.91 Pure-VRAM KV)
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-NVFP4 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --host 0.0.0.0 --port 30000

# FP8 + DFlash2-FP8 (B=10, 509K GPU KV + 1.53M HiCache = 2.04M L1+L2 @ 0.93; set SGLANG_DMTP_DRAFT_W4_LM_HEAD=0 for 554.6K GPU / 2.22M L1+L2)
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --host 0.0.0.0 --port 30000
```

### Mode C: Zero-Extra-VRAM Native MTP (`steps=3, topk=1, draft_tokens=4` — Best High-Concurrency Coding, No Draft Download)

```bash
# NVFP4 + Optimized Native MTP (B=32, 1.86M Pure-VRAM KV @ 0.89, 3,195 tok/s Coding B=32!)
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-NVFP4 \
  --host 0.0.0.0 --port 30000

# FP8 + Optimized Native MTP (B=10, 535.2K Pure-VRAM KV @ 0.93, 1,075 tok/s Coding B=10!)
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

> **Tip (Max-KV Mode)**: Under FP8 DMTP, setting `SGLANG_QWEN4_SM89_CS_LM_HEAD=0` frees the `489 MB` Cauchy-Schwarz INT8 Target `lm_head` cache (while keeping the `244 MB` W4 Draft `lm_head` active), adding `~+55K` extra GPU KV tokens (`+220K` with 3× HiCache). Under DFlash2, setting `SGLANG_DMTP_DRAFT_W4_LM_HEAD=0` frees the `244 MB` W4 Draft cache (`+45K` GPU KV: `1.97M` NVFP4 / `554.6K` FP8).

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
