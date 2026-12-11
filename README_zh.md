# sglang-Qwen4-35B-A3B-4090

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/yhfgyyf/sglang-Qwen4-35B-A3B-4090)](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases)
[![HuggingFace DMTP-FP8](https://img.shields.io/badge/HuggingFace-DMTP--FP8-orange.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8)
[![ModelScope DMTP-FP8](https://img.shields.io/badge/ModelScope-DMTP--FP8-indigo.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)
[![ModelScope DFlash2-FP8](https://img.shields.io/badge/ModelScope-DFlash2--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**[English](README.md)** | **中文**

基于 [**SGLang**](https://github.com/sgl-project/sglang)（Qwen4 day-0 commit `b69214f35`）深度定制的单卡 **RTX 4090 48GB (`sm_89`)** 极限推理分支，原生支持 **`Qwen4-35B-A3B-NVFP4`** 与 **`Qwen4-35B-A3B-FP8`**（纯文本 + 原生 BF16 视觉多模态，**主模型权重 100% 原生无损 & Target Greedy `lm_head` 100% Bit-Exact**）：256 专家全驻留 GPU、**23 个零寄存器溢出定制 SM89 CUDA 扩展** + **`FI-SM89-Opt`** CuTe-DSL GDN 算子，**完整支持 DFlash2-FP8（`v2.7.0` 全能默认）/ DMTP-FP8 / 零额外显存优化版原生 MTP 三种投机解码模式（自动识别切换）**：

- **`v2.7.0` 严格无损投机解码三重升级（`KL = 0.0`，新增 4 个 SM89 CUDA 扩展，Prefill 零回退）**：
  - **零同步 GPU Suffix 混合草稿器（`sm89_suffix_draft.cu`，Mode 1A `min_match=6`，耗时 `6.6–10.1 μs`，显存仅 `8.5 MB` NVFP4 / `3.0 MB` FP8）**：每请求维护 64K-token GPU 环形历史表，内建 64-bit 多模态伪 token 哈希防护与精确 Dirac `q_row=1.0` 采样支持。代码/JSON/配置/文档修改（`EDIT t=1.0`）暴涨 **`+28.7%`**（NVFP4 `506.4 → 651.8 tok/s`，`cn_doc_revise +54.7%`；FP8 `566.8 tok/s`），预热日常并发 `B=8`（`t=1.0`）提速 **`+14.8%`**（`689.1 → 791.0`，峰 `1,025.8`），高命中原文复写达成满分 `al=8.000`（NVFP4 `B=32` 整批 **`10,660` / 峰值 `12,108 tok/s`**，FP8 `B=10` **`4,232 tok/s`**！）。
  - **SM89 CUDA `c=1` `W=8` 置信度剪枝 Tree Verify（`sm89_tree_ops.cu` + `sm89_qwen4_replayssm_tree.cu` + `sm89_qwen4_p7_tree.cu`，零额外 MoE 带宽，零额外 KV 显存）**：把高置信度分支树无损塞入现有 `W=8` CUDA Graph 槽位，贯通 ReplaySSM v8（`0.000000` bit-exact 误差）、GDN Conv1D、QSA FP4 KV + 压缩 Indexer Ring 与 PLE N-gram/ShortConv。将 **DFlash2-FP8 日常对话 `temp=0`（11 条均值）** 从 NVFP4 **`282.1 → 341.9 tok/s`（`+21.2%`）**、FP8 **`242.2 → 292.9 tok/s`（`+20.9%`）** — **双双反超 DMTP-FP8（`320.4` / `277.3`）达 `+5.6% ~ +6.7%`，同时完整保留 `1.93M` NVFP4 / `468K` FP8 纯显存 KV 且无需主模型 MTP 权重！** 超长多轮 `232K–245K` `temp=0` 飙升至 NVFP4 **`355.9 tok/s`（`+21.3%`）** / FP8 **`289.7 tok/s`**！
  - **轻量静态 `W=1` 零同步 Auto-Bypass（`B >= 8`，零 scatter/gather，彻底消除 `COMPACT` 回退）**：摒弃 SGLang 较重的 `RaggedVerifyMode.COMPACT`（曾令 ReplaySSM v8 编码/高命中回退 `-6% ~ -17%`），改用 1-step-delayed 异步 pinned `event.query()` 命中率追踪 + 原生静态 `W=1` `TARGET_VERIFY` CUDA Graph。低命中散文 `B=10 / B=32` 提速至 NVFP4 **`977.5` 纯解码 / `881.8` 整批（`+11.6% ~ +21.7%`）** 与 **`2,170` 稳态（`1,794` 整批）**、FP8 **`856.6` 稳态（`794.6` 整批）**；同时提升 **非共享编码**（NVFP4 `B=32` `3,071.2`，**FP8 `B=10` `1,204.4` 登顶第一！**）并将 **高命中** 推至历史新高（NVFP4 `B=32` `10,660`，**FP8 `B=10` `4,232` 登顶第一！**）。
  - **严格无损精度验收**：同进程主模型自洽审计 `top5 = 99.6%–99.9%`（覆盖 `B=1` Tree+Suffix 及 `B=10` `W=1` Bypass 贪婪与采样）、Vision PASS、Logprob PASS、**Chat-NIH 32K–256K 4/4 全通（NVFP4，128K Prefill `31.1K tok/s`）& 32K–128K 3/3 全通（FP8，128K Prefill `30.7K tok/s`）**。
- **继承 `v2.6.0` Nsight Roofline SM89 底层优化**：无损 `QSA_PF_V24`（`FWHT-256` INT8 QK + FP8 PV，Prefill `27.7K–31.1K tok/s`）、`FI-SM89-Opt` Prefill GDN Sigmoid 融合 Gated RMSNorm 与启动预热、`FWHT-2048` + `1-Barrier v26` Bit-Exact CS-INT8 Target `lm_head` 与 `1bar_v26_topk` Draft `lm_head`、W4 Group-32 + BF16 Top-64 精确重排 Draft `lm_head`（`M<=192`）、`sm89_bf16_lt_v2` 融合 `in_proj_qkvzba` 及 NVFP4 MoE `mslab_w2` `Ws` 预取。
- **DFlash2-FP8（`v2.7.0` — 现已全面登顶：日常 `temp=0`、超长文 `232K–245K`、EDIT、高命中、数学/代码、FP8 编码与最大 KV！）**：无需主模型 MTP 权重，纯显存 KV 达 NVFP4 **`1.93M` `@0.89`（`W4=0` 时 `1.97M` / `@0.91` 约 `2.10M`）**、FP8 **`468K` `@0.925`（3× HiCache `1.87M`）**；Prefill 最快（**`27.7K–31.1K`**），日常 `temp=0` 均值 **`341.9` NVFP4 / `292.9` FP8**，超长文 `232K–245K` **`355.9` / `289.7`**，EDIT `t=1.0` **`651.8` / `566.8`**，高命中 `B=1` **`771.9` / `652.8`**，高命中并发 NVFP4 `B=32` **`10,660` 整批 / `12,108` 峰值**、FP8 `B=10` **`4,232 tok/s`**！
- **DMTP-FP8（`D-MTP` = 原生 QSA MTP + 并行 DFlash2 — 单路 `temp=1.0` 开放采样最快）**：集成 **DMTP-1..7 SM89 极限算子** 与 **Draft 混合 SWA Ring + 1 层 Full KV**（NVFP4 **`1.46M`** / FP8 **`345K`** 纯显存 KV），单路 `temp=1.0` 开放采样日常对话最快（NVFP4 **`282.0`** / FP8 **`239.5 tok/s`**）。
- **零额外显存优化版原生 MTP（`NEXTN`, `steps=3, topk=1, draft_tokens=4` — 免草稿权重 & NVFP4 `B=32` 非共享编码第一）**：仅使用 Qwen4 主模型内置 MTP 层，集成 **5 项严格零额外显存 SM89 优化**（`MTP-0..4`），GPU KV 达 NVFP4 **`1.86M`** / FP8 **`535.2K`**，NVFP4 `B=32` 非共享编码达 **`3,195 tok/s`**！

---

## 同环境三方实测对比（`v2.7.0`，单卡 RTX 4090 48GB，Pure-VRAM 严格对齐）

> 三种投机解码方案均在 **Pure-VRAM** 主模型配置（NVFP4：`MEM_FRAC=0.89, B=32, Mamba=128`；FP8：DFlash2 `v2.7.0` `MEM_FRAC=0.925` / MTP & DMTP `0.93`，`B=10, Mamba=48`；关闭 HiCache）与相同数据集下实测。主模型权重 **100% 原生无损**，Target Greedy `lm_head` 采用 **100.000% Bit-Exact FWHT-2048 Cauchy-Schwarz INT8 粗筛 + BF16 精确复核**。
> 指标口径：`al` 为每轮 Target Verify 平均接收 token 数（含 1 个 bonus token；MTP `s3/d4` 上限 `4.0`，DFlash2/DMTP `b8` 上限 `8.0`）；`ar` 为草稿槽位命中率 `= (al - 1) / (draft_width - 1)`。

### 1. `Qwen4-35B-A3B-NVFP4` — 原版 MTP（优化前 → 后）vs **DFlash2-FP8（`v2.7.0`）** vs DMTP-FP8（`MEM_FRAC=0.89`，`B=32`）

| 测试场景（`NVFP4`，Pure-VRAM `0.89`） | Stock MTP (`s3/d4`) | **Opt MTP (`s3/d4`，零额外显存)** *(速度 / `al` / `ar`)* | **DFlash2-FP8 `v2.7.0` (`b8`+Suffix+Tree+W1)** *(速度 / `al` / `ar`)* | **DMTP-FP8 (`b8`)** *(速度 / `al` / `ar`)* |
|---|---:|---:|---:|---:|
| **GPU KV 上下文容量（tokens）** | `1,440,512` | `1,863,808`（`+29.4%`，净省 `865 MB`） | **`1,927,168`** 🏆 *（`W4=0` 时 `1.97M`，相对 v2.6 零损失）* | `1,464,640` |
| **冷启动 Prefill `55K / 95K / 110K` & 128K Chat-NIH** | `24.3K / — / —` | `27.3K / — / —` | **`27.6K / 27.7K / 27.4K`** 🏆 *(128K **`31.1K`**)* | `27.0K / — / —` |
| **Math / CN+Code 质量题 (`temp=0`)** | `281.3` / `256.8` | `331.2` (`3.58`/`86%`) / `315.4` (`3.34`/`78%`) | **`557.1–612.4`** / **`542.0`** 🏆 | `455.5` / `432.4` |
| **代码/JSON/配置/文档修改 (`EDIT t=0 / t=1.0`)** | — | — | **`706.4` (`7.22`) / `651.8` (`7.04`, `+28.7%`)** 🏆 | — |
| **非共享并发编码 `B=10`（整批 / 稳态）** | `1,129` | `1,360.5` | **`1,640.4`** *(稳态 `1,961`)* / `3.465` 🏆 | `1,272.3` |
| **非共享并发编码 `B=24`（整批 / 稳态）** | `2,242` | `2,588.1` | **`2,679.7`** *(稳态 `3,136`)* / `3.455` 🏆 | `2,403.2` |
| **非共享并发编码 `B=32`（整批 / 稳态）** | `2,741` | **`3,194.7`** (`115.7`/路) 🏆 | `3,071.2` *(稳态 `3,555`，较 v2.6 `+3.3%`)* | `2,789.4` |
| **低命中散文 `B=10 / B=32`（`W=1` Bypass）** | — | — | **`881.8` (纯 `977.5`) / `1,793.8` (稳态 `2,170`)** 🏆 | — |
| **高命中 `B=1` (`bench_true_hh`)** | `295.7` (`13.53ms`) | `357.8` (`11.18ms`) / `4.000` / `100%` | **`771.9`** (`10.36ms`) / **`8.000`** / **`100%`** 🏆 | `733.7` (`10.83ms`) / `7.950` |
| **高命中 `B=10 / B=24 / B=32`** | `2,484 / 4,096 / 5,225` | `2,967 / 5,190 / 6,494` (`al=4.000`) | **`4,597 / 8,910 / 10,660`** (`al=8.000`, 峰 **`12,108`**) 🏆 | `4,283 / 8,547 / 10,220` |
| **日常对话 `temp=0`（11 条均值）** | `210.7` (`2.853`) | `259.7` / `2.903` / `63.5%` | **`341.9`** (`+21.2%` vs v2.6!) / `3.362` / `33.7%` 🏆 | `320.4` / `3.407` / `34.5%` |
| **日常超长多轮 `232K–245K` (`temp=0`)** | `200.5` (`2.778`) | `249.9` / `2.847` / `61.7%` | **`355.9`** (`+21.3%` vs v2.6!) / **`3.647`** / `38.0%` 🏆 | `287.9` / `3.535` / `36.3%` |
| **日常对话 `temp=1`（11 条均值）** | `194.5` (`2.687`) | `235.0` / `2.803` / `60.0%` | `269.9` / `2.802` / `25.8%` | **`282.0`** / **`3.164`** / `30.9%` 🏆 |
| **日常并发混合 `B=8`（`temp=1.0`，预热稳态）** | `752.1`（峰 `894`） | **`798.4`**（峰 **`1,133.5`**）🏆 | `791.0`（峰 `1,025.8`，较 v2.6 **`+14.8%`**!）/ `2.630` | `762.5`（峰 `1,080.7`） |
| **Vision + Logprob + Chat-NIH (`32K–256K`) + 审计** | 通过 | **全部通过（Chat-NIH 4/4）** | **全部通过（Vision + Logprob + Chat-NIH 4/4 + `top5 99.9%`）** | **全部通过（Chat-NIH 4/4）** |

### 2. `Qwen4-35B-A3B-FP8` — 原版 MTP（优化前 → 后）vs **DFlash2-FP8（`v2.7.0`）** vs DMTP-FP8（`B=10`）

| 测试场景（`FP8`，Pure-VRAM） | Stock MTP (`0.93`) | **Opt MTP (`0.93`，零额外显存)** *(速度 / `al` / `ar`)* | **DFlash2-FP8 `v2.7.0` (`0.925`, Suffix+Tree+W1)** *(速度 / `al` / `ar`)* | **DMTP-FP8 (`0.93`)** *(速度 / `al` / `ar`)* |
|---|---:|---:|---:|---:|
| **GPU KV 上下文容量（tokens）** | `242,624` *(放不下 245K)* | **`535,168`**（较原版 **`2.21×`**！）🏆 | `467,712` *（3× HiCache `1.87M`，+240MB 多模态安全余量）* | `344,960` *（3× HiCache `1.38M`）* |
| **冷启动 Prefill `55.1K` / 128K Chat-NIH** | `25.5K` / — | `27.2K` / — | **`27.8K`** / **`30.7K`** 🏆 | `26.8K` / — |
| **Math / CN+Code 质量题 (`temp=0`)** | `270.2` / `226.5` | `315.8` / `308.1` | **`509.9`** (`5.16`) / **`393.9`** (`4.45`) 🏆 | `382.8` / `310.5` |
| **代码/JSON/配置/文档修改 (`EDIT t=0 / t=1.0`)** | — | — | **`587.5` (`7.40`) / `566.8` (`7.38`)** 🏆 | — |
| **非共享并发编码 `B=10`** | `943.8` | `1,074.8` / `2.700` | **`1,204.4`**（较 v2.6 **`+18.3%`**!）/ `3.180` 🏆 | `939.6` |
| **低命中散文 `B=10`（`W=1` Bypass）** | — | — | **`794.6` 整批 / `856.6` 稳态**（`temp=1.0` `715.9`）🏆 | — |
| **高命中 `B=1` (`bench_true_hh`)** | `297.9` (`13.43ms`) | `356.1` (`11.23ms`) / `4.000` | **`652.8`** (`12.25ms`) / **`8.000`** / **`100%`** 🏆 | `630.3` (`12.65ms`) |
| **高命中 `B=10` (`bench_true_hh`)** | `2,270` (`17.62ms`) | `2,606` (`15.35ms`, 峰 `2,827`) | **`4,231.6`** (`18.49ms`，较 v2.6 **`+13.0%`**!) 🏆 | `3,834.4` (`20.76ms`, 峰 `4,583`) |
| **日常对话 `temp=0`（11 条均值）** | `229.6` *(前 8 条)* | `252.7` / `2.827` / `61.0%` | **`292.9`**（较 v2.6 **`+20.9%`**!）/ **`3.471`** / `35.2%` 🏆 | `277.3` / `3.432` / `34.7%` |
| **日常超长多轮 `232K–245K` (`temp=0`)** | 显存不足 | `252.8` / `2.926` / `64.2%` | **`289.7`** / **`3.688`** / `38.3%` 🏆 | `268.7` / `3.522` / `36.0%` |
| **日常对话 `temp=1`（11 条均值）** | `197.7` *(前 8 条)* | `230.5` / `2.721` / `57.4%` | `230.4` / `2.920` / `27.4%` | **`239.5`** / **`3.280`** / `32.6%` 🏆 |
| **日常超长多轮 `232K–245K` (`temp=1`)** | 显存不足 | `239.6` / `2.878` / `62.6%` | `237.4` / `2.987` / `28.3%` | `219.7` / `3.157` / `30.8%` |
| **Vision + Logprob + Chat-NIH (`32K–128K`) + 审计** | 通过 | **全部通过（Chat-NIH 3/3）** | **全部通过（Vision + Logprob + Chat-NIH 3/3 + `top5 99.7%`）** | **全部通过（Chat-NIH 3/3）** |

> **如何选型（`v2.7.0`）？**
> - **DFlash2-FP8（`v2.7.0` 默认，综合首选）**：现已在几乎所有核心场景全面登顶 — 日常 `temp=0`（NVFP4 **`341.9`** / FP8 **`292.9`**）、超长文 `232K–245K`（**`355.9`** / **`289.7`**）、代码/文档编辑 `EDIT t=1.0`（**`651.8`** / **`566.8`**）、高命中（NVFP4 `B=32` **`10,660`** 整批 / **`12,108`** 峰值，FP8 `B=10` **`4,232`**）、数学/代码、FP8 `B=10` 非共享编码（**`1,204`**）、最快 Prefill（`27.8K–31.1K`）以及最大 NVFP4 纯显存 KV（`1.93M–2.10M`，无需主模型 MTP 权重）。
> - **DMTP-FP8**：主打**单用户 `temp=1.0` 开放创意采样**时的首选（NVFP4 **`282.0`** / FP8 **`239.5 tok/s`**）。
> - **优化版原生 MTP（`--spec-mode mtp`，免下载草稿权重）**：追求**免额外草稿权重 / FP8 最大纯显存 KV（`535K`）**及 **NVFP4 `B=32` 峰值非共享编码（`3,195 tok/s`）** 时的首选。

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
| **Qwen4-35B-A3B-Dflash2-FP8**（草稿，**`v2.7.0` 综合推荐**） | [yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) | [yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) | `534 MB`，**`v2.7.0` 全能第一**（日常 `t=0`、`232K–245K`、EDIT、高命中、数学、FP8 编码）且纯显存 KV 最大（NVFP4 `1.93M–2.10M`），不依赖主模型 MTP |
| **Qwen4-35B-A3B-DMTP-FP8**（草稿，`t=1.0` 创意采样） | [yhfgyyf/Qwen4-35B-A3B-DMTP-FP8](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8) | [yhfgyyf/Qwen4-35B-A3B-DMTP-FP8](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8) | `520 MB`，Per-Channel MSE FP8，单路 `temp=1.0` 开放采样日常最快（NVFP4 `282.0` / FP8 `239.5`） |
| **Qwen4-35B-A3B-dmtp**（原版 BF16 DMTP） | [piggyshen/Qwen4_35B_A3B_dmtp](https://modelscope.cn/models/piggyshen/Qwen4_35B_A3B_dmtp) | [Piggy12/Qwen4-35B-A3B-dmtp](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) | `685 MB` 原版 BF16 DMTP 草稿 |

ModelScope 一键下载：

```bash
pip install -U modelscope
# 推荐下载 NVFP4 主模型（如需 FP8 改为 Qwen/Qwen4-35B-A3B-FP8）
modelscope download --model RadixArk/Qwen4-35B-A3B-NVFP4 --local_dir ./models/Qwen4-35B-A3B-NVFP4

# 推荐下载 DFlash2-FP8 草稿模型（v2.7.0 全能第一：Suffix + W=8 Tree + W=1 Auto-Bypass + 最大纯显存 KV）
modelscope download --model yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8 --local_dir ./models/Qwen4-35B-A3B-Dflash2-FP8

# 可选：下载 DMTP-FP8 草稿模型（单路 temp=1.0 开放创意采样最快）
modelscope download --model yhfgyyf/Qwen4-35B-A3B-DMTP-FP8 --local_dir ./models/Qwen4-35B-A3B-DMTP-FP8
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
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.7.0/flashinfer_python-0.7.6.post1-py3-none-any.whl

# 3. 安装 Release 推理引擎 v2.7.0 whl（Python 3.12 + CUDA 13.0，内置 23 个预编译 SM89 .so + 自动 JIT 兜底）
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.7.0/sglang_qwen4_4090_cu130-2.7.0-cp312-cp312-linux_x86_64.whl
```

### 方式 B：从源码安装

```bash
git clone https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090.git
cd sglang-Qwen4-35B-A3B-4090
pip install -U "flashinfer-python>=0.7.4"
pip install --no-build-isolation -e .
sglang-qwen4-build-ext --into-pkg-lib
```

运行环境、算力解锁、`FI-SM89-Opt` 及全部 **23 个 SM89 算子**检测：

```bash
sglang-qwen4-check-env
```

---

## 4. 启动 Server（自动识别 DMTP / DFlash2 / 原生 MTP 三模式）

`sglang-qwen4-4090` 与 `scripts/launch_server.sh` 会自动完成两项识别：
1. **自动识别主模型精度（`NVFP4` / `FP8`）**（可通过 `--quant-mode nvfp4|fp8` 手动指定）；
2. **自动识别投机解码模式（`DMTP` / `DFlash2` / `Native MTP`）**（可通过 `--spec-mode dmtp|dflash2|mtp` 手动指定；省略 `--draft-model-path` 时自动启动零额外显存优化版原生 MTP `steps=3, topk=1, draft_tokens=4`）。

### 模式 A：DFlash2-FP8（`v2.7.0` 默认，全能第一：日常 `t=0`、超长文、EDIT、高命中、数学、FP8 编码与最大 KV）

```bash
# NVFP4 + DFlash2-FP8（B=32，0.89 下 1.93M / 0.91 下 ~2.10M 纯显存 KV；默认开启 Suffix + W=8 Tree + W=1 Auto-Bypass）
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-NVFP4 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --host 0.0.0.0 --port 30000

# FP8 + DFlash2-FP8（B=10，0.925 下 468K GPU KV + 1.40M HiCache = 1.87M L1+L2；默认开启 v2.7.0 Suffix + Tree + W=1 Auto-Bypass）
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --host 0.0.0.0 --port 30000

# 或通过启动脚本（自由替换 MODEL_PATH / DRAFT_MODEL_PATH）：
MODEL_PATH=./models/Qwen4-35B-A3B-NVFP4 \
DRAFT_MODEL_PATH=./models/Qwen4-35B-A3B-Dflash2-FP8 \
PORT=30000 bash scripts/launch_server.sh
```

### 模式 B：DMTP-FP8（单路 `temp=1.0` 开放采样最快）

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
