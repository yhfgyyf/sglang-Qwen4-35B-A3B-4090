# sglang-Qwen4-35B-A3B-4090

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/yhfgyyf/sglang-Qwen4-35B-A3B-4090)](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases)
[![HuggingFace DMTP-FP8](https://img.shields.io/badge/HuggingFace-DMTP--FP8-orange.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8)
[![ModelScope DMTP-FP8](https://img.shields.io/badge/ModelScope-DMTP--FP8-indigo.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)
[![ModelScope DFlash2-FP8](https://img.shields.io/badge/ModelScope-DFlash2--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**[English](README.md)** | **中文**

基于 [**SGLang**](https://github.com/sgl-project/sglang)（Qwen4 day-0 commit `b69214f35`）深度定制的单卡 **RTX 4090 48GB (`sm_89`)** 极限推理分支，原生支持 **`Qwen4-35B-A3B-NVFP4`** 与 **`Qwen4-35B-A3B-FP8`**（纯文本 + 原生 BF16 视觉多模态，**主模型权重 100% 原生无损 & Target Greedy `lm_head` 100% Bit-Exact**）：256 专家全驻留 GPU、**19 个零寄存器溢出定制 SM89 CUDA 扩展** + **`FI-SM89-Opt`** CuTe-DSL GDN 算子，**完整支持 DMTP-FP8 / DFlash2-FP8 / 零额外显存优化版原生 MTP 三种投机解码模式（自动识别切换）**：

- **DMTP-FP8（`D-MTP` = 原生 QSA MTP + 并行 DFlash2 — 日常单路 `temp=0` 对话王者）**：集成 **DMTP-1..7 SM89 极限算子** 与 **Draft 混合 SWA Ring + 1 层 Full KV**（NVFP4 **`1.46M`** / FP8 **`345K`** 纯显存 KV），在 11 条真实日常对话中取得最高平均接收长度（NVFP4 **`al=3.555` / `333.3 tok/s`**、FP8 **`al=3.270` / `265.3 tok/s`**，较 DFlash2 分别领先 **`+22.0%` / `+13.0%`**），FP8 高命中 `B=10` 整批达 **`3,989.5 tok/s`**（峰值 `4,535`），NVFP4 `B=32` 峰值可达 **`11,100 tok/s`**。
- **DFlash2-FP8（`block_size=8` — 最大 GPU KV 容量、最快 Prefill 与高命中 / 数学 / 代码王者）**：无需主模型 MTP 权重，拥有三者最大纯显存 KV 容量（NVFP4 **`1.97M` `@0.89` / `~2.14M` `@0.91`**、FP8 **`554.6K` `@0.93`**）、最快冷启动 Prefill（NVFP4 **`26.8K`** / FP8 **`26.4K`**）及最高高命中/数学/代码吞吐（NVFP4 高命中 `B=1` **`749.9`** / `B=32` **`9,752` 整批 / `11,089` 峰值**，FP8 `B=1` **`632.8`**，Math **`590.5` NVFP4 / `509.7` FP8**）。
- **零额外显存优化版原生 MTP（`NEXTN`, `steps=3, topk=1, draft_tokens=4` — 高并发非共享编码 & 免额外草稿权重王者）**：仅使用 Qwen4 主模型内置 MTP 层，集成 **5 项严格零额外显存 SM89 优化**（`MTP-0` 提前共享 `embed_tokens`/`lm_head` + MTP MoE 转 SM89 Block-128 FP8，NVFP4 永久净省 **`-865 MB`**、FP8 KV 容量暴增 **`2.21×`**；`MTP-1` QSA 块对齐 KV-Only Split Prefill；`MTP-2` Last-Token Draft Extend + QSA 索引共享捕获 + Split BF16 QKV；`MTP-3` Target Verify 100% Bit-Exact CS-INT8 ArgMax + Fused BF16 Sparse Top-K；`MTP-4` 零额外显存 MTP CS-INT8 `lm_head+argmax`）。GPU KV 从 **`1.44M → 1.86M`（NVFP4 `+29.4%`）**、**`242.6K → 535.2K`（FP8 `+120.6%`）**，全场景较原版 MTP 提速 **+15% ~ +26%**，并在 **非共享高并发编码（NVFP4 `B=32` `3,134.7 tok/s` [+21% vs DFlash2, +18% vs DMTP]，FP8 `B=10` `1,087.9 tok/s` [+13% vs DFlash2, +10% vs DMTP]）** 与 **并发日常混合 `B=8`（NVFP4 `792.8` / FP8 `532.3` 整批，峰值 `1,102 / 831`）** 斩获三方第一！

---

## 同环境三方实测对比（单卡 RTX 4090 48GB，Pure-VRAM 严格对齐）

> 三种投机解码方案均在**完全一致的 Pure-VRAM 主模型配置**（NVFP4：`MEM_FRAC=0.89, B=32, Mamba=128`；FP8：`MEM_FRAC=0.93, B=10, Mamba=48`；关闭 HiCache）与相同数据集下实测。主模型权重 **100% 原生无损**，Target Greedy `lm_head` 采用 **100.000% Bit-Exact Cauchy-Schwarz INT8 粗筛 + BF16 精确复核**。
> 指标口径：`al` 为每轮 Target Verify 平均接收 token 数（含 1 个 bonus token；MTP `s3/d4` 上限 `4.0`，DFlash2/DMTP `b8` 上限 `8.0`）；`ar` 为草稿槽位命中率 `= (al - 1) / (draft_width - 1)`。

### 1. `Qwen4-35B-A3B-NVFP4` — 原版 MTP（优化前 → 后）vs DFlash2-FP8 vs DMTP-FP8（`MEM_FRAC=0.89`，`B=32`）

| 测试场景（`NVFP4`，Pure-VRAM `0.89`） | Stock MTP (`s3/d4`) | **Opt MTP (`s3/d4`，零额外显存)** *(速度 / `al` / `ar`)* | **DFlash2-FP8 (`b8`)** *(速度 / `al` / `ar`)* | **DMTP-FP8 (`b8`)** *(速度 / `al` / `ar`)* |
|---|---:|---:|---:|---:|
| **GPU KV 上下文容量（tokens）** | `1,440,512` | **`1,863,808`**（`+29.4%`，净省 `865 MB`） | **`1,972,352`** 🏆 | `1,464,640` |
| **冷启动 Prefill `47.2K / 55.1K / 70.7K / 117.6K`** | `25.4K / 24.3K / 25.2K / 24.7K` | `26.6K / 26.2K / 26.4K / 25.8K` | **`26.8K / 26.5K / 26.5K / 26.0K`** 🏆 | `25.7K / 25.7K / 25.9K / 25.4K` |
| **批量 Prefill `B=4×6K` / 前缀 `68.4K` `B=1` TTFT** | `24.6K` / `53.2 ms` | `25.3K` / **`58.8 ms`** 🏆 | **`25.5K`** 🏆 / `64.4 ms` | `23.9K` / `115.7 ms` |
| **Math / CN+Code 质量题 (`temp=0`)** | `281.3` / `256.8` | `311.6` (`3.47`/`82%`) / `323.5` (`3.46`/`82%`) | **`590.5`** (`5.38`/`63%`) / **`552.5`** (`5.53`/`65%`) 🏆 | `446.4` (`4.46`/`50%`) / `417.9` (`4.48`/`50%`) |
| **`B=1` 常规技术长文（中位数）** | `194.4` | `222.9` / `2.393` / `46.3%` | **`268.3`** / **`3.134`** / `30.4%` 🏆 | `234.1` / `2.510` / `21.4%` |
| **非共享并发编码 `B=10`（单路）** | `1,129` (`136.4`) | **`1,380.0`** (`162.6`) / `2.680` / `56.0%` 🏆 | `1,285.4` (`155.7`) / `2.907` / `27.3%` | `1,245.6` (`143.9`) / `2.760` / `25.5%` |
| **非共享并发编码 `B=24`（单路）** | `2,242` (`108.5`) | **`2,598.4`** (`124.4`) / `2.670` / `55.7%` 🏆 | `2,284.2` (`112.1`) / `2.650` / `23.7%` | `2,294.6` (`108.9`) / `2.820` / `26.0%` |
| **非共享并发编码 `B=32`（单路）** | `2,741` (`97.0`) | **`3,134.7`** (`113.6`) / `2.593` / `53.3%` 🏆 | `2,589.3` (`97.6`) / `2.715` / `24.5%` | `2,662.0` (`96.7`) / `2.795` / `25.5%` |
| **高命中 `B=1` (`bench_true_hh`)** | `295.7` (`13.53ms`) | `356.0` (`11.24ms`) / `4.000` / `100%` | **`749.9`** (`10.60ms`) / `7.950` / `99.3%` 🏆 | `735.7` (`10.84ms`) / `7.975` / `99.6%` |
| **高命中 `B=10 / B=24 / B=32`** | `2,484 / 4,096 / 5,225` | `2,645 / 5,163 / 6,188` (`al=4.000`) | **`4,453 / 8,706 / 9,752`** (`al≈7.99`) 🏆 | `4,215 / 8,012 / 8,197` (`al≈7.94`) |
| **日常对话 `temp=0`（11 条均值）** | `210.7` (`2.853`/`61.7%`) | `264.8`（`+25.7%`）/ `3.008` / `67.0%` | `273.1` / `2.807` / `25.8%` | **`333.3`** / **`3.555`** / `36.6%` 🏆 |
| **日常超长多轮 `232K–245K` (`temp=0`)** | `200.5` (`2.778`/`59.3%`) | `252.8`（`+26.1%`）/ `2.945` / `64.8%` | **`336.8`** / `3.537` / `36.3%` 🏆 | `325.3` / **`3.663`** / `38.2%` |
| **日常对话 `temp=1`（11 条均值）** | `194.5` (`2.687`/`56.2%`) | `228.0`（`+17.2%`）/ `2.739` / `58.0%` | **`261.3`** / `2.897` / `27.1%` 🏆 | `260.6` / **`2.933`** / `27.6%` |
| **日常并发混合 `B=8`（`temp=1.0`，预热稳态）** | `752.1`（峰 `894`） | **`792.8`**（峰 **`1,049–1,102`**）/ `2.58–2.86` / `53–62%` 🏆 | `661–673`（峰 `854–967`）/ `2.33–2.58` / `19–23%` | `743–768`（峰 `985–1,027`）/ `2.82–3.05` / `26–29%` |
| **Vision + Logprob + NIH (`64K/128K/256K`)** | 通过 | **全部通过（NIH 3/3）** | **通过** *(NIH 2/3)* | **通过** *(NIH 2/3)* |

### 2. `Qwen4-35B-A3B-FP8` — 原版 MTP（优化前 → 后）vs DFlash2-FP8 vs DMTP-FP8（`MEM_FRAC=0.93`，`B=10`）

| 测试场景（`FP8`，Pure-VRAM `0.93`） | Stock MTP (`s3/d4`) | **Opt MTP (`s3/d4`，零额外显存)** *(速度 / `al` / `ar`)* | **DFlash2-FP8 (`b8`)** *(速度 / `al` / `ar`)* | **DMTP-FP8 (`b8`)** *(速度 / `al` / `ar`)* |
|---|---:|---:|---:|---:|
| **GPU KV 上下文容量（tokens）** | `242,624` *(放不下 245K)* | **`535,168`**（较原版 **`2.21×`**！） | **`554,624`** 🏆 | `345,216` *（3× HiCache `1.38M`）* |
| **冷启动 Prefill `47.2K / 55.1K / 70.7K / 117.6K`** | `25.6K / 25.5K / 25.6K / 24.9K` | `26.2K / 26.0K / 26.0K / 25.4K` | **`26.4K / 26.2K / 26.2K / 25.6K`** 🏆 | `25.6K / 25.4K / 25.6K / 25.1K` |
| **批量 Prefill `B=4×6K` / 前缀 `68.4K` `B=1` TTFT** | `24.7K` / — | **`25.1K`** 🏆 / **`76.1 ms`** 🏆 | `24.9K` / `84.6 ms` | `23.5K` / `89.3 ms` |
| **Math / CN+Code 质量题 (`temp=0`)** | `270.2` / `226.5` | `320.2` (`3.50`/`83%`) / `278.5` (`3.22`/`74%`) | **`509.7`** (`5.73`/`67%`) / **`394.1`** (`5.02`/`58%`) 🏆 | `400.6` (`4.69`/`53%`) / `330.1` (`3.84`/`41%`) |
| **`B=1` 常规技术长文（中位数）** | `202.7` | **`221.1`** / **`2.516`** / `50.4%` 🏆 | `200.1` / `2.381` / `19.8%` | `199.6` / `2.405` / `20.3%` |
| **非共享并发编码 `B=10`（单路）** | `943.8` (`105.4`) | **`1,087.9`** (`125.6`) / `2.803` / `60.3%` 🏆 | `963.3` (`112.3`) / `3.080` / `30.0%` | `987.7` (`112.3`) / `2.960` / `28.3%` |
| **高命中 `B=1` (`bench_true_hh`)** | `297.9` (`13.43ms`) | `353.6` (`11.31ms`) / `4.000` / `100%` | **`632.8`** (`12.41ms`) / `7.850` / `97.9%` 🏆 | `618.8` (`12.85ms`) / `7.950` / `99.3%` |
| **高命中 `B=10` (`bench_true_hh`)** | `2,270` (`17.62ms`) | `2,614` (`15.30ms`) / `4.000` / `100%` | `3,669` (`21.64ms`) / `7.940` / `99.1%` | **`3,989.5`** (`19.91ms`) / `7.942` / `99.2%` 🏆 |
| **日常对话 `temp=0`（11 条均值）** | `229.6` *(前 8 条)* | `256.0` / `2.881` / `62.7%` | `234.8` / `2.830` / `26.1%` | **`265.3`** / **`3.270`** / `32.4%` 🏆 |
| **日常超长多轮 `232K–245K` (`temp=0`)** | 显存不足 | `254.9` / `2.892` / `63.0%` | **`285.8`** / **`3.535`** / `36.0%` 🏆 | `266.9` / `3.505` / `35.7%` |
| **日常对话 `temp=1`（11 条均值）** | `197.7` *(前 8 条)* | **`229.8`** / `2.744` / `58.3%` 🏆 | `214.2` / `2.757` / `25.0%` | `228.5` / **`2.998`** / `28.6%` |
| **日常超长多轮 `232K–245K` (`temp=1`)** | 显存不足 | **`241.3`** / `2.929` / `64.4%` 🏆 | `214.7` / `2.827` / `26.1%` | `218.3` / **`3.217`** / `31.7%` |
| **日常并发混合 `B=8`（`temp=1.0`，预热稳态）** | `579.2`（峰 `783`） | **`532.3`**（峰 **`830.9`**）/ `2.46–2.75` / `49–58%` 🏆 | `511.9`（峰 `726.0`）/ `2.31–2.44` / `19–21%` | `334.6` *（纯显存淘汰；3× HiCache `549.1`）* / 峰 `813.1` |
| **Vision + Logprob + NIH (`64K/128K/256K`)** | 通过 | **全部通过（NIH 3/3）** | **全部通过（NIH 3/3）** | **全部通过（NIH 3/3）** |

> **如何选型？**
> - **DMTP-FP8**：单路日常对话（`temp=0`）与 `2K–128K` 中长交互问答最快（NVFP4 **`333.3`** / FP8 **`265.3 tok/s`**，平均接收长度领先 DFlash2 `+16%~+27%`），且高命中同样保持 `736 / 8,197`（NVFP4）与 `3,990`（FP8 `B=10`）。
> - **DFlash2-FP8**：追求最大纯显存 KV（NVFP4 `1.97M–2.14M` / FP8 `555K`）、最快冷启动 Prefill（`26.8K`）与高命中/代码编辑/数学推理（NVFP4 `750 / 9,752`，Math `590.5`）首选。
> - **优化版原生 MTP（`--spec-mode mtp`，免下载草稿权重）**：**高并发非共享编码（NVFP4 `B=32` `3,135`、FP8 `B=10` `1,088` 均列第一）**、**`B=8` 日常并发混合**、**FP8 `temp=1` 日常/常规 `B=1`** 以及追求**严格零额外显存开销**（NVFP4 `1.86M` / FP8 `535K` KV）时的首选。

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
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.5.0/flashinfer_python-0.7.6.post1-py3-none-any.whl

# 3. 安装 Release 推理引擎 v2.5.0 whl（Python 3.12 + CUDA 13.0，内置 19 个预编译 SM89 .so + 自动 JIT 兜底）
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.5.0/sglang_qwen4_4090_cu130-2.5.0-cp312-cp312-linux_x86_64.whl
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
# NVFP4 + DFlash2-FP8（B=32，0.89 下 1.97M / 0.91 下 ~2.14M 纯显存 KV）
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-NVFP4 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --host 0.0.0.0 --port 30000

# FP8 + DFlash2-FP8（B=10，0.93 下 554.6K GPU KV + 1.66M HiCache = 2.22M L1+L2）
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --host 0.0.0.0 --port 30000
```

### 模式 C：零额外显存优化版原生 MTP（`steps=3, topk=1, draft_tokens=4`，高并发编码第一，免草稿权重）

```bash
# NVFP4 + 优化版原生 MTP（B=32，0.89 下 1.86M 纯显存 KV，Coding B=32 达 3,135 tok/s）
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-NVFP4 \
  --host 0.0.0.0 --port 30000

# FP8 + 优化版原生 MTP（B=10，0.93 下 535.2K 纯显存 KV，Coding B=10 达 1,088 tok/s）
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

> **提示（FP8 极限容量开关）**：在 FP8 DMTP 模式下，设置 `SGLANG_QWEN4_SM89_CS_LM_HEAD=0` 可释放 `489 MB` 的 Target INT8 CS `lm_head` 缓存（同时保持 `256 MB` W4 Draft `lm_head` 正常运行），可额外换取约 `+55K` GPU KV（3× HiCache 下 `+220K`）。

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
