# sglang-Qwen4-35B-A3B-4090

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/yhfgyyf/sglang-Qwen4-35B-A3B-4090)](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases)
[![HuggingFace DMTP-FP8](https://img.shields.io/badge/HuggingFace-DMTP--FP8-orange.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8)
[![ModelScope DMTP-FP8](https://img.shields.io/badge/ModelScope-DMTP--FP8-indigo.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)
[![ModelScope DFlash2-FP8](https://img.shields.io/badge/ModelScope-DFlash2--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**English** | **[中文](README_zh.md)**

Extreme-performance fork of [**SGLang**](https://github.com/sgl-project/sglang) (day-0 Qwen4 commit `b69214f35`) built for serving **`Qwen4-35B-A3B-NVFP4`** and **`Qwen4-35B-A3B-FP8`** (text + native BF16 multimodal vision, **100% lossless target weights & 100% Bit-Exact greedy target `lm_head`**) on a **single RTX 4090 48GB (`sm_89`)** with full 256-expert GPU residency, **23 custom zero-spill SM89 CUDA extensions** + **`FI-SM89-Opt`** CuTe-DSL GDN kernels, and **tri-mode speculative decoding support (auto-detected)**:

- **What's New in `v2.7.0` (Lossless Speculative Decoding Triple Upgrade — `KL = 0.0`, 4 New SM89 CUDA Extensions, 0% Prefill Regression)**:
  - **Zero-Sync GPU Suffix Hybrid Drafter (`sm89_suffix_draft.cu`, Mode 1A `min_match=6`, `6.6–10.1 μs`, `8.5 MB` NVFP4 / `3.0 MB` FP8 VRAM)**: Maintains a 64K-token GPU ring per request with 64-bit multimodal hash protection and exact Dirac `q_row=1.0` sampling support. Accelerates code/JSON/config/doc revision (`EDIT t=1.0`) by **`+28.7%`** (`506.4 → 651.8 tok/s` NVFP4, `cn_doc_revise +54.7%`; `566.8 tok/s` FP8), lifts warmed concurrent daily `B=8` (`t=1.0`) by **`+14.8%`** (`689.1 → 791.0`, peak `1,025.8`), and pushes High-Hit verbatim repetition to a perfect `al=8.000` (**`10,660` wall / `12,108` peak tok/s** on NVFP4 `B=32`, **`4,232 tok/s`** on FP8 `B=10`!).
  - **SM89 CUDA `c=1` `W=8` Confidence-Pruned Tree Verify (`sm89_tree_ops.cu` + `sm89_qwen4_replayssm_tree.cu` + `sm89_qwen4_p7_tree.cu`, 0 extra MoE bandwidth, 0 extra KV VRAM)**: Packs confidence-pruned branching trees into the exact same `W=8` CUDA Graph slot across ReplaySSM v8 (bit-exact `0.000000` max error), GDN Conv1D, QSA FP4 KV + compressed indexer ring, and PLE N-gram/ShortConv. Rockets **DFlash2-FP8 Daily `temp=0` (11 prompts mean)** from **`282.1 → 341.9 tok/s` (`+21.2%`)** on NVFP4 and **`242.2 → 292.9 tok/s` (`+20.9%`)** on FP8 — **surpassing DMTP-FP8 (`320.4` / `277.3`) by `+5.6% ~ +6.7%` while retaining `1.93M` NVFP4 / `468K` FP8 pure-VRAM KV and zero target MTP weight dependency!** Ultra-Long `232K–245K` `temp=0` jumps to **`355.9 tok/s` NVFP4 (`+21.3%`)** and **`289.7 tok/s` FP8**!
  - **Lightweight Static `W=1` Zero-Sync Auto-Bypass (`B >= 8`, 0 scatter/gather, 0 `COMPACT` regression)**: Replaces SGLang's heavy `RaggedVerifyMode.COMPACT` (which regressed ReplaySSM v8 Coding/High-Hit by `-6% ~ -17%`) with 1-step-delayed async pinned `event.query()` acceptance tracking and native static `W=1` `TARGET_VERIFY` CUDA graphs. Accelerates Low-Accept Prose `B=10 / B=32` to **`977.5` pure / `881.8` wall (`+11.6% ~ +21.7%`)** & **`2,170` steady-state (`1,794` wall)** on NVFP4 and **`856.6` steady-state (`794.6` wall)** on FP8, while improving **Unshared Coding** (`3,071.2` NVFP4 `B=32`, **`1,204.4` FP8 `B=10` #1!**) and keeping **High-Hit** at all-time highs (`10,660` NVFP4 `B=32`, **`4,232` FP8 `B=10` #1!**).
  - **Strict Losslessness Verification**: Same-boot Target-Model Self-Consistency `top5 = 99.6%–99.9%` (`B=1` Tree+Suffix & `B=10` `W=1` Bypass greedy/sampling), Vision PASS, Logprob PASS, **Chat-NIH 32K–256K 4/4 PASS (NVFP4, 128K Prefill `31.1K tok/s`) & 32K–128K 3/3 PASS (FP8, 128K Prefill `30.7K tok/s`)**.
- **Built on `v2.6.0` Nsight Roofline SM89 Pass**: Lossless `QSA_PF_V24` (`FWHT-256` INT8 QK + FP8 PV, `27.7K–31.1K tok/s` Prefill), `FI-SM89-Opt` Prefill GDN Sigmoid Fused Gated RMSNorm + startup prewarm, `FWHT-2048` + `1-Barrier v26` Bit-Exact CS-INT8 Target `lm_head` & `1bar_v26_topk` Draft `lm_head`, W4 Group-32 + exact BF16 Top-64 rerank Draft `lm_head` (`M<=192`), `sm89_bf16_lt_v2` fused `in_proj_qkvzba`, and NVFP4 MoE `mslab_w2` `Ws` prefetch.
- **DFlash2-FP8 (`v2.7.0` — Now #1 Overall: Daily `temp=0`, Ultra-Long `232K–245K`, EDIT, High-Hit, Math/Code, FP8 Coding & Max KV!)**: Zero target MTP dependency, **`1.93M` NVFP4 `@0.89` (`1.97M` w/ `W4=0`, `~2.10M` `@0.91`)** and **`468K` FP8 `@0.925` (`1.87M` w/ 3× HiCache)** GPU KV, fastest Prefill (**`27.7K–31.1K`**), **`341.9` NVFP4 / `292.9` FP8** daily `temp=0` mean, **`355.9` NVFP4 / `289.7` FP8** `232K–245K` ultra-long, **`651.8` / `566.8`** EDIT `t=1.0`, **`771.9` / `652.8`** `B=1` high-hit, and **`10,660` wall / `12,108` peak** NVFP4 `B=32` & **`4,232`** FP8 `B=10`!
- **DMTP-FP8 (`D-MTP` = Native QSA MTP + Parallel DFlash2 Draft — Best Daily Single-Stream `temp=1.0` Sampling)**: Combines Qwen4's native MTP first-token predictor with parallel DFlash2 block-8 drafting (**DMTP-1..7 SM89 kernels** + **Hybrid SWA Ring + 1-Layer Full KV**, **`1.46M` NVFP4 / `345K` FP8 GPU KV**), delivering top single-stream `temp=1.0` daily sampling (**`282.0` NVFP4 / `239.5` FP8**).
- **Zero-Extra-VRAM Optimized Native MTP (`NEXTN`, `steps=3, topk=1, draft_tokens=4` — Best NVFP4 `B=32` Unshared Coding & Zero External Draft Weights)**: Uses only Qwen4's built-in MTP layer with **5 zero-extra-VRAM SM89 optimizations** (`MTP-0..4`), **`1.86M` NVFP4 / `535.2K` FP8** pure-VRAM KV, and **`3,195 tok/s`** NVFP4 `B=32` unshared coding!

---

## Measured 3-Way Comparison (`v2.7.0`, Single RTX 4090 48GB, Pure-VRAM Apples-to-Apples)

> All three speculative decoding modes are benchmarked on **Pure-VRAM** target configs (**NVFP4**: `MEM_FRAC=0.89, B=32, Mamba=128`; **FP8**: `MEM_FRAC=0.925` for DFlash2 `v2.7.0` / `0.93` for MTP & DMTP, `B=10, Mamba=48`; no HiCache) using identical prompts and harnesses. Target weights stay **100% checkpoint-native** and greedy Target `lm_head` uses **100.000% Bit-Exact FWHT-2048 Cauchy-Schwarz INT8 Screening + BF16 Verification**.
> Note on metrics: `al` = average accepted tokens per target step (incl. 1 bonus token; max `4.0` for MTP `s3/d4`, max `8.0` for DFlash2/DMTP `b8`); `ar` = per-draft-slot hit rate `= (al - 1) / (draft_width - 1)`.

### 1. `Qwen4-35B-A3B-NVFP4` — Native MTP (Stock → Opt) vs **DFlash2-FP8 (`v2.7.0`)** vs DMTP-FP8 (`MEM_FRAC=0.89`, `B=32`)

| Workload (`NVFP4`, Pure-VRAM `0.89`) | Stock MTP (`s3/d4`) | **Opt MTP (`s3/d4`, 0 extra VRAM)** *(tps / `al` / `ar`)* | **DFlash2-FP8 `v2.7.0` (`b8`+Suffix+Tree+W1)** *(tps / `al` / `ar`)* | **DMTP-FP8 (`b8`)** *(tps / `al` / `ar`)* |
|---|---:|---:|---:|---:|
| **GPU KV Capacity (tokens)** | `1,440,512` | `1,863,808` (`+29.4%`, `-865 MB`) | **`1,927,168`** 🏆 *(`1.97M` w/ `W4=0`, 0 loss vs v2.6)* | `1,464,640` |
| **Cold Prefill `55K / 95K / 110K` & 128K Chat-NIH** | `24.3K / — / —` | `27.3K / — / —` | **`27.6K / 27.7K / 27.4K`** 🏆 *(128K **`31.1K`**)* | `27.0K / — / —` |
| **Math / CN+Code Quality (`temp=0`)** | `281.3` / `256.8` | `331.2` (`3.58`/`86%`) / `315.4` (`3.34`/`78%`) | **`557.1–612.4`** / **`542.0`** 🏆 | `455.5` / `432.4` |
| **Code/JSON/Cfg/Doc Edit (`EDIT t=0 / t=1.0`)** | — | — | **`706.4` (`7.22`) / `651.8` (`7.04`, `+28.7%`)** 🏆 | — |
| **Unshared Coding `B=10` (wall / steady)** | `1,129` | `1,360.5` | **`1,640.4`** *(steady `1,961`)* / `3.465` 🏆 | `1,272.3` |
| **Unshared Coding `B=24` (wall / steady)** | `2,242` | `2,588.1` | **`2,679.7`** *(steady `3,136`)* / `3.455` 🏆 | `2,403.2` |
| **Unshared Coding `B=32` (wall / steady)** | `2,741` | **`3,194.7`** (`115.7`/req) 🏆 | `3,071.2` *(steady `3,555`, `+3.3%` vs v2.6)* | `2,789.4` |
| **Low-Accept Prose `B=10 / B=32` (`W=1` Bypass)** | — | — | **`881.8` (pure `977.5`) / `1,793.8` (steady `2,170`)** 🏆 | — |
| **High-Hit `B=1` (`bench_true_hh`)** | `295.7` (`13.53ms`) | `357.8` (`11.18ms`) / `4.000` / `100%` | **`771.9`** (`10.36ms`) / **`8.000`** / **`100%`** 🏆 | `733.7` (`10.83ms`) / `7.950` |
| **High-Hit `B=10 / B=24 / B=32`** | `2,484 / 4,096 / 5,225` | `2,967 / 5,190 / 6,494` (`al=4.000`) | **`4,597 / 8,910 / 10,660`** (`al=8.000`, pk **`12,108`**) 🏆 | `4,283 / 8,547 / 10,220` |
| **Daily `temp=0` (11 prompts mean)** | `210.7` (`2.853`) | `259.7` / `2.903` / `63.5%` | **`341.9`** (`+21.2%` vs v2.6!) / `3.362` / `33.7%` 🏆 | `320.4` / `3.407` / `34.5%` |
| **Daily `temp=0` Ultra-Long `232K–245K`** | `200.5` (`2.778`) | `249.9` / `2.847` / `61.7%` | **`355.9`** (`+21.3%` vs v2.6!) / **`3.647`** / `38.0%` 🏆 | `287.9` / `3.535` / `36.3%` |
| **Daily `temp=1` (11 prompts mean)** | `194.5` (`2.687`) | `235.0` / `2.803` / `60.0%` | `269.9` / `2.802` / `25.8%` | **`282.0`** / **`3.164`** / `30.9%` 🏆 |
| **Daily Concurrent `B=8` (`temp=1.0`, warmed)** | `752.1` (pk `894`) | **`798.4`** (pk **`1,133.5`**) 🏆 | `791.0` (pk `1,025.8`, **`+14.8%`** vs v2.6!) / `2.630` | `762.5` (pk `1,080.7`) |
| **Vision + Logprob + Chat-NIH (`32K–256K`) + Audit** | PASS | **PASS (Chat-NIH 4/4)** | **PASS (Vision + Logprob + Chat-NIH 4/4 + `top5 99.9%`)** | **PASS (Chat-NIH 4/4)** |

### 2. `Qwen4-35B-A3B-FP8` — Native MTP (Stock → Opt) vs **DFlash2-FP8 (`v2.7.0`)** vs DMTP-FP8 (`B=10`)

| Workload (`FP8`, Pure-VRAM) | Stock MTP (`0.93`) | **Opt MTP (`0.93`, 0 extra VRAM)** *(tps / `al` / `ar`)* | **DFlash2-FP8 `v2.7.0` (`0.925`, Suffix+Tree+W1)** *(tps / `al` / `ar`)* | **DMTP-FP8 (`0.93`)** *(tps / `al` / `ar`)* |
|---|---:|---:|---:|---:|
| **GPU KV Capacity (tokens)** | `242,624` *(OOM >242K)* | **`535,168`** (**`2.21×`** vs stock!) 🏆 | `467,712` *(`1.87M` w/ 3× HiCache, +240MB multimodal margin)* | `344,960` *(`1.38M` w/ 3× HiCache)* |
| **Cold Prefill `55.1K` / 128K Chat-NIH** | `25.5K` / — | `27.2K` / — | **`27.8K`** / **`30.7K`** 🏆 | `26.8K` / — |
| **Math / CN+Code Quality (`temp=0`)** | `270.2` / `226.5` | `315.8` / `308.1` | **`509.9`** (`5.16`) / **`393.9`** (`4.45`) 🏆 | `382.8` / `310.5` |
| **Code/JSON/Cfg/Doc Edit (`EDIT t=0 / t=1.0`)** | — | — | **`587.5` (`7.40`) / `566.8` (`7.38`)** 🏆 | — |
| **Unshared Coding `B=10`** | `943.8` | `1,074.8` / `2.700` | **`1,204.4`** (`+18.3%` vs v2.6!) / `3.180` 🏆 | `939.6` |
| **Low-Accept Prose `B=10` (`W=1` Bypass)** | — | — | **`794.6` wall / `856.6` steady** (`temp=1.0` `715.9`) 🏆 | — |
| **High-Hit `B=1` (`bench_true_hh`)** | `297.9` (`13.43ms`) | `356.1` (`11.23ms`) / `4.000` | **`652.8`** (`12.25ms`) / **`8.000`** / **`100%`** 🏆 | `630.3` (`12.65ms`) |
| **High-Hit `B=10` (`bench_true_hh`)** | `2,270` (`17.62ms`) | `2,606` (`15.35ms`, pk `2,827`) | **`4,231.6`** (`18.49ms`, **`+13.0%`** vs v2.6!) 🏆 | `3,834.4` (`20.76ms`, pk `4,583`) |
| **Daily `temp=0` (11 prompts mean)** | `229.6` *(n=8)* | `252.7` / `2.827` / `61.0%` | **`292.9`** (`+20.9%` vs v2.6!) / **`3.471`** / `35.2%` 🏆 | `277.3` / `3.432` / `34.7%` |
| **Daily `temp=0` Ultra-Long `232K–245K`** | OOM (`<245K`) | `252.8` / `2.926` / `64.2%` | **`289.7`** / **`3.688`** / `38.3%` 🏆 | `268.7` / `3.522` / `36.0%` |
| **Daily `temp=1` (11 prompts mean)** | `197.7` *(n=8)* | `230.5` / `2.721` / `57.4%` | `230.4` / `2.920` / `27.4%` | **`239.5`** / **`3.280`** / `32.6%` 🏆 |
| **Daily `temp=1` Ultra-Long `232K–245K`** | OOM (`<245K`) | `239.6` / `2.878` / `62.6%` | `237.4` / `2.987` / `28.3%` | `219.7` / `3.157` / `30.8%` |
| **Vision + Logprob + Chat-NIH (`32K–128K`) + Audit** | PASS | **PASS (Chat-NIH 3/3)** | **PASS (Vision + Logprob + Chat-NIH 3/3 + `top5 99.7%`)** | **PASS (Chat-NIH 3/3)** |

> **Which speculative mode to choose (`v2.7.0`)?**
> - **DFlash2-FP8 (`v2.7.0` Default, Recommended Overall)**: Now **#1 across almost every workload** — Daily `temp=0` (`341.9` NVFP4 / `292.9` FP8), Ultra-Long `232K–245K` (`355.9` / `289.7`), Code/Doc Edit (`651.8` / `566.8` at `t=1.0`), High-Hit (`10,660` wall / `12,108` peak NVFP4 `B=32`, `4,232` FP8 `B=10`), Math/Code, FP8 `B=10` Coding (`1,204`), fastest Prefill (`27.8K–31.1K`), and maximum NVFP4 KV (`1.93M–2.10M`, zero target MTP dependency).
> - **DMTP-FP8**: Best if your primary workload is **single-user `temp=1.0` open-ended creative sampling** (`282.0` NVFP4 / `239.5` FP8).
> - **Optimized Native MTP (`--spec-mode mtp`, no extra draft download)**: Best for **zero extra draft weights / max FP8 pure-VRAM KV (`535K`)** and peak **NVFP4 `B=32` unshared coding (`3,195 tok/s`)**.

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
| **Qwen4-35B-A3B-Dflash2-FP8** (Draft, **Recommended Default in `v2.7.0`**) | [yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) | [yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) | `534 MB`, **#1 overall in `v2.7.0`** (Daily `t=0`, `232K–245K`, EDIT, High-Hit, Math, FP8 Coding) & max pure-VRAM KV (`1.93M–2.10M` NVFP4); no target MTP needed |
| **Qwen4-35B-A3B-DMTP-FP8** (Draft, Best `t=1.0` Creative) | [yhfgyyf/Qwen4-35B-A3B-DMTP-FP8](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8) | [yhfgyyf/Qwen4-35B-A3B-DMTP-FP8](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8) | `520 MB`, Per-Channel MSE FP8, top single-stream `temp=1.0` daily sampling (`282.0` NVFP4 / `239.5` FP8) |
| **Qwen4-35B-A3B-dmtp** (Original BF16 DMTP) | [piggyshen/Qwen4_35B_A3B_dmtp](https://modelscope.cn/models/piggyshen/Qwen4_35B_A3B_dmtp) | [Piggy12/Qwen4-35B-A3B-dmtp](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) | `685 MB` BF16 DMTP draft |

Download via ModelScope:

```bash
pip install -U modelscope
# Recommended NVFP4 target (or swap with Qwen/Qwen4-35B-A3B-FP8 for FP8)
modelscope download --model RadixArk/Qwen4-35B-A3B-NVFP4 --local_dir ./models/Qwen4-35B-A3B-NVFP4

# Recommended DFlash2-FP8 draft (v2.7.0 #1 overall: Suffix + W=8 Tree + W=1 Auto-Bypass + max pure-VRAM KV)
modelscope download --model yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8 --local_dir ./models/Qwen4-35B-A3B-Dflash2-FP8

# Optional: DMTP-FP8 draft (best single-stream temp=1.0 open-ended sampling)
modelscope download --model yhfgyyf/Qwen4-35B-A3B-DMTP-FP8 --local_dir ./models/Qwen4-35B-A3B-DMTP-FP8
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
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.7.0/flashinfer_python-0.7.6.post1-py3-none-any.whl

# 3. Install prebuilt sglang-qwen4-4090 v2.7.0 wheel (Python 3.12 + CUDA 13.0; bundles all 23 SM89 .so kernels + auto-JIT fallback)
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.7.0/sglang_qwen4_4090_cu130-2.7.0-cp312-cp312-linux_x86_64.whl
```

### Option B: Install from Source

```bash
git clone https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090.git
cd sglang-Qwen4-35B-A3B-4090
pip install -U "flashinfer-python>=0.7.4"
pip install --no-build-isolation -e .
sglang-qwen4-build-ext --into-pkg-lib
```

Verify GPU unlock, `FI-SM89-Opt`, and all **23 SM89 CUDA extensions**:

```bash
sglang-qwen4-check-env
```

---

## 4. Launch Server (DMTP, DFlash2 & Native MTP Auto-Detected)

Both `sglang-qwen4-4090` and `scripts/launch_server.sh` **automatically detect**:
1. **Target precision (`NVFP4` vs `FP8`)** from `hf_quant_config.json` / model path (`--quant-mode nvfp4|fp8`), and
2. **Speculative decoding mode (`DMTP` vs `DFlash2` vs `Native MTP`)** (`--spec-mode dmtp|dflash2|mtp`; omitting `--draft-model-path` automatically launches zero-extra-VRAM Native MTP `steps=3, topk=1, draft_tokens=4`!).

### Mode A: DFlash2-FP8 (`v2.7.0` Default — #1 Overall: Daily `t=0`, Ultra-Long, EDIT, High-Hit, Math, FP8 Coding & Max KV)

```bash
# NVFP4 + DFlash2-FP8 (B=32, 1.93M @ 0.89 / ~2.10M @ 0.91 Pure-VRAM KV; Suffix + W=8 Tree + W=1 Auto-Bypass ON by default)
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-NVFP4 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --host 0.0.0.0 --port 30000

# FP8 + DFlash2-FP8 (B=10, 468K GPU KV + 1.40M HiCache = 1.87M L1+L2 @ 0.925; v2.7.0 Suffix+Tree+W1 Auto-Bypass ON by default)
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --host 0.0.0.0 --port 30000

# Or via script (just swap MODEL_PATH / DRAFT_MODEL_PATH):
MODEL_PATH=./models/Qwen4-35B-A3B-NVFP4 \
DRAFT_MODEL_PATH=./models/Qwen4-35B-A3B-Dflash2-FP8 \
PORT=30000 bash scripts/launch_server.sh
```

### Mode B: DMTP-FP8 (Best Single-Stream `temp=1.0` Open-Ended Sampling)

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
