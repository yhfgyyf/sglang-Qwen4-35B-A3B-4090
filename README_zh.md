# sglang-Qwen4-35B-A3B-4090

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/yhfgyyf/sglang-Qwen4-35B-A3B-4090)](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases)
[![HuggingFace DMTP-FP8](https://img.shields.io/badge/HuggingFace-DMTP--FP8-orange.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8)
[![ModelScope DMTP-FP8](https://img.shields.io/badge/ModelScope-DMTP--FP8-indigo.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)
[![ModelScope DFlash2-FP8](https://img.shields.io/badge/ModelScope-DFlash2--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**[English](README.md)** | **中文**

基于 [**SGLang**](https://github.com/sgl-project/sglang)（Qwen4 day-0 commit `b69214f35`）深度定制的单卡 **RTX 4090 48GB (`sm_89`)** 极限推理分支，原生支持 **`Qwen4-35B-A3B-NVFP4`** 与 **`Qwen4-35B-A3B-FP8`**（纯文本 + 原生 BF16 视觉多模态，**主模型权重 100% 原生无损 & Target Greedy `lm_head` 100% Bit-Exact**）：256 专家全驻留 GPU、**19 个零寄存器溢出定制 SM89 CUDA 扩展** + **`FI-SM89-Opt`** CuTe-DSL GDN 算子，**完整支持 DMTP-FP8 / DFlash2-FP8 / 零额外显存优化版原生 MTP 三种投机解码模式（自动识别切换）**：

- **`v2.6.0` Nsight Roofline SM89 极限优化亮点（主模型 100% Bit-Exact / 无损）**：
  - **Prefill 全线提速 `+3.5% ~ +5.5%`（冷启动 `27.8K` / 128K Chat-NIH `30.8K tok/s`）**：修复并默认开启无损 `QSA_PF_V24`（`FWHT-256` + `535 TOPS` INT8 QK + `660 TFLOPS` FP8 PV，`-8.96 ms/chunk`，32K–256K Needle **100% 全通**）；解锁 `FI-SM89-Opt` Prefill GDN **Sigmoid** 融合 Gated RMSNorm（`gdn_ln: 120× → 0×`，`-13.85 ms / 4×8K`）并补全启动预热（消除首次长文冷编译卡顿）；新增 NVFP4 MoE Prefill `mslab_w2` `Ws` 预取（`-3.30 ms`）与 QSA Indexer L2 工作区收紧（`128 → 64 MB`）。
  - **Decode 全面提速（`NVFP4` 高命中 `B=32` 整批突破 `10,335` / 峰值 `11,818 tok/s`！）**：新增 `FWHT-2048` + `1-Barrier v26` Bit-Exact CS-INT8 Target `lm_head`（`M=256: 920 → 691 μs`）与零溢出 `1bar_v26_topk` Draft `lm_head`；将融合 `in_proj_qkvzba`（`N=12352, K=2048`）路由至 `sm89_bf16_lt_v2`（`B=32: 97.4 → 69.6 μs`，`-0.83 ~ -1.14 ms/step`）；为 DFlash2/DMTP `M <= 192`（`B=1..24`）贪婪 Draft 接入 W4 Group-32 粗筛 + BF16 Top-64 精确重排（`B=1 -214 μs/step`、`B=10 -177~261 μs/step`，`B=32 M=224` 自动走更快的 `1bar_v26_topk`）。
- **DMTP-FP8（`D-MTP` = 原生 QSA MTP + 并行 DFlash2 — 日常单路 `temp=0` & `temp=1` 对话王者）**：集成 **DMTP-1..7 SM89 极限算子** 与 **Draft 混合 SWA Ring + 1 层 Full KV**（NVFP4 **`1.46M`** / FP8 **`345K`** 纯显存 KV），在 11 条真实日常对话中取得最高平均接收长度（NVFP4 `temp=0` **`320.4 tok/s`** `al=3.407`、`temp=1` **`282.0 tok/s`**；FP8 `temp=0` **`277.3 tok/s`** `al=3.432`、`temp=1` **`239.5 tok/s`**），同时 NVFP4 高命中 `B=32` 整批达 **`10,220 tok/s`**、FP8 `B=10` 整批 **`3,834.4 tok/s`**（峰值 **`4,583`**）。
- **DFlash2-FP8（`block_size=8` — 最快 Prefill、最高高命中 / 数学 / 代码吞吐与超大 GPU KV）**：无需主模型 MTP 权重，纯显存 KV 达 NVFP4 **`1.93M` `@0.89`（`W4=0` 时 `1.97M` / `@0.91` 约 `2.10M`）**、FP8 **`509K` `@0.93`（`W4=0` 时 `554.6K`）**；冷启动 Prefill 三方最快（NVFP4 **`27.8K`** / FP8 **`27.5K`**，128K Chat-NIH 达 **`30.8K`**）；高命中 `B=1` **`756.6` NVFP4 / `661.9` FP8**、`B=32` 整批 **`10,335` / 峰值 `11,818 tok/s`**，Math **`612.4` NVFP4 / `461.3` FP8**。
- **零额外显存优化版原生 MTP（`NEXTN`, `steps=3, topk=1, draft_tokens=4` — 高并发非共享编码 & 免额外草稿权重王者）**：仅使用 Qwen4 主模型内置 MTP 层，集成 **5 项严格零额外显存 SM89 优化**（`MTP-0..4`），GPU KV 扩展至 NVFP4 **`1.86M`（`+29.4%`）**、FP8 **`535.2K`（`2.21×`）**，并在 **非共享高并发编码（NVFP4 `B=32` `3,194.7 tok/s`，FP8 `B=10` `1,074.8 tok/s`）** 与 **预热 `B=8` 日常并发混合（NVFP4 `798.4` / FP8 `571.6` 整批，峰值 `1,134 / 905`）** 斩获三方第一！

---

## 同环境三方实测对比（`v2.6.0`，单卡 RTX 4090 48GB，Pure-VRAM 严格对齐）

> 三种投机解码方案均在**完全一致的 Pure-VRAM 主模型配置**（NVFP4：`MEM_FRAC=0.89, B=32, Mamba=128`；FP8：`MEM_FRAC=0.93, B=10, Mamba=48`；关闭 HiCache）与相同数据集下实测。主模型权重 **100% 原生无损**，Target Greedy `lm_head` 采用 **100.000% Bit-Exact FWHT-2048 Cauchy-Schwarz INT8 粗筛 + BF16 精确复核**。
> 指标口径：`al` 为每轮 Target Verify 平均接收 token 数（含 1 个 bonus token；MTP `s3/d4` 上限 `4.0`，DFlash2/DMTP `b8` 上限 `8.0`）；`ar` 为草稿槽位命中率 `= (al - 1) / (draft_width - 1)`。

### 1. `Qwen4-35B-A3B-NVFP4` — 原版 MTP（优化前 → 后）vs DFlash2-FP8 vs DMTP-FP8（`MEM_FRAC=0.89`，`B=32`）

| 测试场景（`NVFP4`，Pure-VRAM `0.89`） | Stock MTP (`s3/d4`) | **Opt MTP (`s3/d4`，零额外显存)** *(速度 / `al` / `ar`)* | **DFlash2-FP8 (`b8`)** *(速度 / `al` / `ar`)* | **DMTP-FP8 (`b8`)** *(速度 / `al` / `ar`)* |
|---|---:|---:|---:|---:|
| **GPU KV 上下文容量（tokens）** | `1,440,512` | **`1,863,808`**（`+29.4%`，净省 `865 MB`） | **`1,927,168`** 🏆 *（`W4=0` 时 `1.97M`）* | `1,464,640` |
| **冷启动 Prefill `47.2K / 55.1K / 70.7K / 117.6K`** | `25.4K / 24.3K / 25.2K / 24.7K` | `27.2K / 27.3K / 27.1K / 26.7K` | **`27.6K / 27.8K / 27.6K / 27.3K`** 🏆 *(128K `30.8K`)* | `27.0K / 27.0K / 26.9K / 26.6K` |
| **批量 Prefill `B=4×6K` / 前缀 `68.4K` `B=1` TTFT** | `24.6K` / `53.2 ms` | `25.4K` / **`64.9 ms`** 🏆 | **`25.7K`** 🏆 / `74.7 ms` | `24.4K` / `70.1 ms` |
| **Math / CN+Code 质量题 (`temp=0`)** | `281.3` / `256.8` | `331.2` (`3.58`/`86%`) / `315.4` (`3.34`/`78%`) | **`612.4`** (`5.64`/`66%`) / **`498.8`** (`4.85`/`55%`) 🏆 | `455.5` (`4.77`/`54%`) / `432.4` (`4.19`/`46%`) |
| **`B=1` 常规技术长文（中位数）** | `194.4` | `238.7` / `2.694` / `56.6%` | **`271.5`** / **`2.724`** / `24.6%` 🏆 | `254.8` / `2.533` / `21.9%` |
| **非共享并发编码 `B=10`（单路）** | `1,129` (`136.4`) | `1,360.5` (`152.8`) / `2.633` / `54.7%` | **`1,363.5`** (`154.6`) / `2.840` / `26.5%` 🏆 | `1,272.3` (`148.0`) / `2.847` / `26.3%` |
| **非共享并发编码 `B=24`（单路）** | `2,242` (`108.5`) | **`2,588.1`** (`124.8`) / `2.633` / `54.3%` 🏆 | `2,386.8` (`113.7`) / `2.750` / `25.0%` | `2,403.2` (`113.8`) / `2.800` / `26.0%` |
| **非共享并发编码 `B=32`（单路）** | `2,741` (`97.0`) | **`3,194.7`** (`115.7`) / `2.650` / `55.0%` 🏆 | `2,868.9` (`106.8`) / `2.770` / `25.3%` | `2,789.4` (`101.5`) / `2.743` / `25.0%` |
| **高命中 `B=1` (`bench_true_hh`)** | `295.7` (`13.53ms`) | `357.8` (`11.18ms`) / `4.000` / `100%` | **`756.6`** (`10.44ms`) / `7.900` / `98.6%` 🏆 | `733.7` (`10.83ms`) / `7.950` / `99.3%` |
| **高命中 `B=10 / B=24 / B=32`** | `2,484 / 4,096 / 5,225` | `2,967 / 5,190 / 6,494` (`al=4.000`, 峰 `6,916`) | **`4,544 / 8,691 / 10,335`** (`al≈7.96`, 峰 **`11,818`**) 🏆 | `4,283 / 8,547 / 10,220` (`al≈7.94`) |
| **日常对话 `temp=0`（11 条均值）** | `210.7` (`2.853`/`61.7%`) | `259.7` / `2.903` / `63.5%` | `282.1` / `2.817` / `26.0%` | **`320.4`** / **`3.407`** / `34.5%` 🏆 |
| **日常超长多轮 `232K–245K` (`temp=0`)** | `200.5` (`2.778`/`59.3%`) | `249.9` / `2.847` / `61.7%` | **`293.5`** / `3.130` / `30.5%` 🏆 | `287.9` / **`3.535`** / `36.3%` |
| **日常对话 `temp=1`（11 条均值）** | `194.5` (`2.687`/`56.2%`) | `235.0` / `2.803` / `60.0%` | `276.2` *(n=10)* / `3.033` / `29.1%` | **`282.0`** / **`3.164`** / `30.9%` 🏆 |
| **日常并发混合 `B=8`（`temp=1.0`，预热稳态）** | `752.1`（峰 `894`） | **`798.4`**（峰 **`1,133.5`**）/ `2.613` / `53.7%` 🏆 | `722.5`（峰 `972.6`）/ `2.440` / `20.7%` | `762.5`（峰 `1,080.7`）/ `2.857` / `26.7%` |
| **Vision + Logprob + NIH (`64K–256K`) + Chat-NIH (`32K–256K`)** | 通过 | **全部通过（NIH 3/3 + Chat-NIH 4/4）** | **全部通过（NIH 3/3 + Chat-NIH 4/4）** | **全部通过（NIH 3/3 + Chat-NIH 4/4）** |

### 2. `Qwen4-35B-A3B-FP8` — 原版 MTP（优化前 → 后）vs DFlash2-FP8 vs DMTP-FP8（`MEM_FRAC=0.93`，`B=10`）

| 测试场景（`FP8`，Pure-VRAM `0.93`） | Stock MTP (`s3/d4`) | **Opt MTP (`s3/d4`，零额外显存)** *(速度 / `al` / `ar`)* | **DFlash2-FP8 (`b8`)** *(速度 / `al` / `ar`)* | **DMTP-FP8 (`b8`)** *(速度 / `al` / `ar`)* |
|---|---:|---:|---:|---:|
| **GPU KV 上下文容量（tokens）** | `242,624` *(放不下 245K)* | **`535,168`**（较原版 **`2.21×`**！）🏆 | `509,120` *（`W4=0` 时 `554.6K`，3× HiCache `2.04M`）* | `344,960` *（3× HiCache `1.38M`）* |
| **冷启动 Prefill `47.2K / 55.1K / 70.7K / 117.6K`** | `25.6K / 25.5K / 25.6K / 24.9K` | `27.1K / 27.2K / 27.0K / 26.6K` | **`27.5K / 27.5K / 27.4K / 26.9K`** 🏆 *(128K `30.3K`)* | `26.5K / 26.8K / 26.7K / 26.4K` |
| **批量 Prefill `B=4×6K` / 前缀 `68.4K` `B=1` TTFT** | `24.7K` / — | `24.9K` / `84.8 ms` | **`25.4K`** 🏆 / **`71.2 ms`** 🏆 | `23.7K` / `107.7 ms` |
| **Math / CN+Code 质量题 (`temp=0`)** | `270.2` / `226.5` | `315.8` (`3.45`/`82%`) / `308.1` (`3.40`/`80%`) | **`461.3`** (`4.79`/`54%`) / **`384.1`** (`4.53`/`50%`) 🏆 | `382.8` (`4.18`/`45%`) / `310.5` (`4.25`/`47%`) |
| **`B=1` 常规技术长文（中位数）** | `202.7` | `228.5` / `2.496` / `49.7%` | **`239.9`** / **`2.906`** / `27.4%` 🏆 | `231.0` / `2.790` / `25.5%` |
| **非共享并发编码 `B=10`（单路）** | `943.8` (`105.4`) | **`1,074.8`** (`121.7`) / `2.700` / `56.7%` 🏆 | `1,018.4` (`117.0`) / `2.863` / `26.3%` | `939.6` (`110.1`) / `2.805` / `26.0%` |
| **高命中 `B=1` (`bench_true_hh`)** | `297.9` (`13.43ms`) | `356.1` (`11.23ms`) / `4.000` / `100%` | **`661.9`** (`12.09ms`) / `8.000` / `100%` 🏆 | `630.3` (`12.65ms`) / `7.975` / `99.6%` |
| **高命中 `B=10` (`bench_true_hh`)** | `2,270` (`17.62ms`) | `2,606` (`15.35ms`, 峰 `2,827`) / `4.000` / `100%` | `3,745` (`21.25ms`, 峰 `4,296`) / `7.960` / `99.4%` | **`3,834.4`** (`20.76ms`, 峰 **`4,583`**) / `7.960` / `99.4%` 🏆 |
| **日常对话 `temp=0`（11 条均值）** | `229.6` *(前 8 条)* | `252.7` / `2.827` / `61.0%` | `242.2` / `2.897` / `27.1%` | **`277.3`** / **`3.432`** / `34.7%` 🏆 |
| **日常超长多轮 `232K–245K` (`temp=0`)** | 显存不足 | `252.8` / `2.926` / `64.2%` | **`278.8`** / `3.323` / `33.2%` 🏆 | `268.7` / **`3.522`** / `36.0%` |
| **日常对话 `temp=1`（11 条均值）** | `197.7` *(前 8 条)* | `230.5` / `2.721` / `57.4%` | `225.9` / `2.869` / `26.8%` | **`239.5`** / **`3.280`** / `32.6%` 🏆 |
| **日常超长多轮 `232K–245K` (`temp=1`)** | 显存不足 | `239.6` / `2.878` / `62.6%` | **`253.7`** / **`3.262`** / `32.3%` 🏆 | `219.7` / `3.157` / `30.8%` |
| **日常并发混合 `B=8`（`temp=1.0`，预热稳态）** | `579.2`（峰 `783`） | **`571.6`**（峰 **`904.9`**）/ `2.493` / `49.7%` 🏆 | `415.1` *（纯显存淘汰）* / 峰 `746.4` | `343.5` *（纯显存淘汰；3× HiCache `549+`）* / 峰 `796.1` |
| **Vision + Logprob + NIH (`64K–256K`) + Chat-NIH (`32K–128K`)** | 通过 | **全部通过（NIH 3/3 + Chat-NIH 3/3）** | **全部通过（NIH 3/3 + Chat-NIH 3/3）** | **全部通过（NIH 3/3 + Chat-NIH 3/3）** |

> **如何选型？**
> - **DMTP-FP8**：单路日常对话（`temp=0` 与 `temp=1` 均列第一）及 `2K–128K` 中长交互问答最快（NVFP4 **`320.4 / 282.0`**、FP8 **`277.3 / 239.5 tok/s`**），同时高命中保持 **`10,220`（NVFP4 `B=32`）** 与 **`3,834`（FP8 `B=10`，峰 `4,583`）**。
> - **DFlash2-FP8**：追求最快冷启动 Prefill（`27.8K` / 128K `30.8K`）、高命中/代码编辑/数学推理（NVFP4 `757 / 10,335` 整批 / `11,818` 峰值，FP8 `B=1` `662`）、`232K–245K` 超长文以及最大纯显存 KV（NVFP4 `1.93M–2.10M`，设 `SGLANG_DMTP_DRAFT_W4_LM_HEAD=0` 可再增 `+45K` 纯显存 KV）首选。
> - **优化版原生 MTP（`--spec-mode mtp`，免下载草稿权重）**：**高并发非共享编码（NVFP4 `B=24/32` `3,195`、FP8 `B=10` `1,075` 均列第一）**、**`B=8` 日常并发混合（NVFP4 `798` / FP8 `572`）** 以及追求**严格零额外显存开销**（NVFP4 `1.86M` / FP8 `535K` KV）时的首选。

---

## 1. 解锁 RTX 4090 FP8 / Tensor Core 算力（必需）

消费级 RTX 4090 默认限制半速 Tensor Core，需先通过 [**JustAResearcher/gpu-unlock-ada**](https://github.com/JustAResearcher/gpu-unlock-ada) 解锁全速算力（实测 FP8 `654 TFLOPS` / BF16 `330 TFLOPS`）。

```bash
bash scripts/unlock_4090_fp8.sh
# 彻底断电关机后再开机，验证解锁状态：
sglang-qwen4-check-env
```

---

## 2. 模型与投机解码权重地址（ModelScope / HuggingFace）

> **DMTP 模式说明**：使用 DMTP 时需确保主模型（`Qwen4-35B-A3B-NVFP4` 或 `Qwen4-35B-A3B-FP8`）包含最新版的原生 MTP 权重（`mtp.*` 张量）；旧版 `DFlash2-FP8` 对主模型是否含 MTP 无要求。

| 权重名称 | ModelScope | HuggingFace | 说明 |
|---|---|---|---|
| **Qwen4-35B-A3B-NVFP4**（主模型，推荐） | [RadixArk/Qwen4-35B-A3B-NVFP4](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 显存 `24.6 GB`，支持 `B=32`，GPU KV 达 `1.46M`（DMTP）/ `2.14M`（DFlash2） |
| **Qwen4-35B-A3B-FP8**（主模型） | [Qwen/Qwen4-35B-A3B-FP8](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B-FP8) | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | 显存 `37.7 GB`，支持 `B=10`，`345K–554K` GPU / `1.38M–2.22M` HiCache |
| **Qwen4-35B-A3B-DMTP-FP8**（草稿，**推荐**） | [yhfgyyf/Qwen4-35B-A3B-DMTP-FP8](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8) | [yhfgyyf/Qwen4-35B-A3B-DMTP-FP8](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8) | `520 MB`，Per-Channel MSE FP8，真实日常任务命中率最高（日常解码 **+9–18%**） |
| **Qwen4-35B-A3B-dmtp**（原版 BF16 DMTP） | [piggyshen/Qwen4_35B_A3B_dmtp](https://modelscope.cn/models/piggyshen/Qwen4_35B_A3B_dmtp) | [Piggy12/Qwen4-35B-A3B-dmtp](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) | `685 MB` 原版 BF16 DMTP 草稿 |
| **Qwen4-35B-A3B-Dflash2-FP8**（旧版草稿） | [yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) | [yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) | `534 MB`，纯显存 KV 容量最大（NVFP4 `~2.14M`），不依赖主模型 MTP |

ModelScope 一键下载：

```bash
pip install -U modelscope
# 推荐下载 NVFP4 主模型（如需 FP8 改为 Qwen/Qwen4-35B-A3B-FP8）
modelscope download --model RadixArk/Qwen4-35B-A3B-NVFP4 --local_dir ./models/Qwen4-35B-A3B-NVFP4

# 推荐下载 DMTP-FP8 草稿模型（日常对话/代码/超长文提速最明显）
modelscope download --model yhfgyyf/Qwen4-35B-A3B-DMTP-FP8 --local_dir ./models/Qwen4-35B-A3B-DMTP-FP8

# 可选：下载旧版 DFlash2-FP8 草稿模型（追求最大纯显存 KV）
modelscope download --model yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8 --local_dir ./models/Qwen4-35B-A3B-Dflash2-FP8
```

---

## 3. 环境安装

硬件与环境要求：Linux x86_64、已解锁的 **RTX 4090 48GB** (`sm_89`)、**60GB+ 主机内存**（用于 PLE N-gram 锁页表与可选 HiCache / 惰性 Host UVA）、Python 3.12、CUDA 12.8/13.0、PyTorch（含 `sglang-kernel`、`triton`，以及支持 `FI-SM89-Opt` 所需的 `flashinfer-python >= 0.7.4` 与 `nvidia-cutlass-dsl >= 4.8.0`）。

### 方式 A：直接安装 Release 预编译 `.whl`（推荐）

```bash
conda create -n qwen4 python=3.12 -y && conda activate qwen4

# 1. 安装与本地 CUDA 匹配的 PyTorch / Triton / sglang-kernel / transformers
pip install torch triton sglang-kernel transformers

# 2. 安装最新版 FlashInfer (0.7.6.post1，自动拉取 nvidia-cutlass-dsl>=4.8.0 与 apache-tvm-ffi)
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.6.0/flashinfer_python-0.7.6.post1-py3-none-any.whl

# 3. 安装 Release 推理引擎 v2.6.0 whl（Python 3.12 + CUDA 13.0，内置 19 个预编译 SM89 .so + 自动 JIT 兜底）
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.6.0/sglang_qwen4_4090_cu130-2.6.0-cp312-cp312-linux_x86_64.whl
```

### 方式 B：从源码安装

```bash
git clone https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090.git
cd sglang-Qwen4-35B-A3B-4090
pip install -U "flashinfer-python>=0.7.4"
pip install --no-build-isolation -e .
sglang-qwen4-build-ext --into-pkg-lib
```

运行环境、算力解锁、`FI-SM89-Opt` 及全部 **19 个 SM89 算子**检测：

```bash
sglang-qwen4-check-env
```

---

## 4. 启动 Server（自动识别 DMTP / DFlash2 / 原生 MTP 三模式）

`sglang-qwen4-4090` 与 `scripts/launch_server.sh` 会自动完成两项识别：
1. **自动识别主模型精度（`NVFP4` / `FP8`）**（可通过 `--quant-mode nvfp4|fp8` 手动指定）；
2. **自动识别投机解码模式（`DMTP` / `DFlash2` / `Native MTP`）**（可通过 `--spec-mode dmtp|dflash2|mtp` 手动指定；省略 `--draft-model-path` 时自动启动零额外显存优化版原生 MTP `steps=3, topk=1, draft_tokens=4`）。

### 模式 A：DMTP-FP8（单路日常对话 `temp=0` 与 `2K–128K` 问答最快）

```bash
# NVFP4 + DMTP-FP8（B=32，0.89 下 1.46M GPU KV；加 --hicache-ratio 1.5 可扩至 3.66M L1+L2）
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-NVFP4 \
  --draft-model-path ./models/Qwen4-35B-A3B-DMTP-FP8 \
  --host 0.0.0.0 --port 30000

# FP8 + DMTP-FP8（B=10，0.93 下 345K GPU KV + 1.04M HiCache = 1.38M L1+L2）
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-DMTP-FP8 \
  --host 0.0.0.0 --port 30000

# 或通过启动脚本（自由替换 MODEL_PATH / DRAFT_MODEL_PATH）：
MODEL_PATH=./models/Qwen4-35B-A3B-NVFP4 \
DRAFT_MODEL_PATH=./models/Qwen4-35B-A3B-DMTP-FP8 \
PORT=30000 bash scripts/launch_server.sh
```

### 模式 B：DFlash2-FP8（最大纯显存 KV、最快 Prefill 与高命中 / 数学 / 代码）

```bash
# NVFP4 + DFlash2-FP8（B=32，0.89 下 1.93M / 0.91 下 ~2.10M 纯显存 KV）
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-NVFP4 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --host 0.0.0.0 --port 30000

# FP8 + DFlash2-FP8（B=10，0.93 下 509K GPU KV + 1.53M HiCache = 2.04M L1+L2；设 SGLANG_DMTP_DRAFT_W4_LM_HEAD=0 可达 554.6K GPU / 2.22M L1+L2）
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --host 0.0.0.0 --port 30000
```

### 模式 C：零额外显存优化版原生 MTP（`steps=3, topk=1, draft_tokens=4`，高并发编码第一，免草稿权重）

```bash
# NVFP4 + 优化版原生 MTP（B=32，0.89 下 1.86M 纯显存 KV，Coding B=32 达 3,195 tok/s）
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-NVFP4 \
  --host 0.0.0.0 --port 30000

# FP8 + 优化版原生 MTP（B=10，0.93 下 535.2K 纯显存 KV，Coding B=10 达 1,075 tok/s）
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --host 0.0.0.0 --port 30000

# 或通过脚本启动（省略 DRAFT_MODEL_PATH 或指定 SPEC_MODE=mtp）：
MODEL_PATH=./models/Qwen4-35B-A3B-NVFP4 SPEC_MODE=mtp PORT=30000 bash scripts/launch_server.sh
```

### 模式 D：FP8 — Lazy-Pinned Host UVA 双层 KV（单条 `1M` / `10×105K` 互不共享并发）

```bash
SGLANG_QSA_LAZY_HOST_KV=1 sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-DMTP-FP8 \
  --hicache-ratio 0 --max-mamba-cache-size 48 \
  --host 0.0.0.0 --port 30000
```

> **提示（极限容量开关）**：在 FP8 DMTP 模式下，设置 `SGLANG_QWEN4_SM89_CS_LM_HEAD=0` 可释放 `489 MB` 的 Target INT8 CS `lm_head` 缓存（同时保持 `244 MB` W4 Draft `lm_head` 正常运行），可额外换取约 `+55K` GPU KV（3× HiCache 下 `+220K`）；在 DFlash2 模式下，设置 `SGLANG_DMTP_DRAFT_W4_LM_HEAD=0` 可释放 `244 MB` W4 Draft 缓存（`+45K` 纯显存 KV：NVFP4 `1.97M` / FP8 `554.6K`）。

---

## 5. 测试与压测

```bash
# SM89 通用算子精度与 CUDA Graph 变输入回放测试
python3 tests/test_sm89_kernels.py

# SM89 NVFP4 MoE 真实权重精度（vs FP32 / Marlin）与性能基准测试
python3 tests/test_sm89_nvfp4_moe.py --model-dir ./models/Qwen4-35B-A3B-NVFP4

# 端到端 Prefill / 单并发 Decode / 多并发 Decode / 多模态视觉测试（加 --stress-1m 可测 10×105K 1M 上下文）
python3 tests/bench_server.py --base-url http://127.0.0.1:30000
```

## 开源协议

Apache-2.0 协议（详见 [LICENSE](LICENSE)）。Fork 自 [sgl-project/sglang](https://github.com/sgl-project/sglang)（Apache-2.0）。DMTP 算法致谢：[D-MTP (arXiv:2611.37561)](https://sylvan820.github.io/D-MTP/)。
