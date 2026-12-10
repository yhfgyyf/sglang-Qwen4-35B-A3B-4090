# sglang-Qwen4-35B-A3B-4090

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/yhfgyyf/sglang-Qwen4-35B-A3B-4090)](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases)
[![HuggingFace DMTP-FP8](https://img.shields.io/badge/HuggingFace-DMTP--FP8-orange.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8)
[![ModelScope DMTP-FP8](https://img.shields.io/badge/ModelScope-DMTP--FP8-indigo.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)
[![ModelScope DFlash2-FP8](https://img.shields.io/badge/ModelScope-DFlash2--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**[English](README.md)** | **中文**

基于 [**SGLang**](https://github.com/sgl-project/sglang)（Qwen4 day-0 commit `b69214f35`）深度定制的单卡 **RTX 4090 48GB (`sm_89`)** 极限推理分支，原生支持 **`Qwen4-35B-A3B-NVFP4`** 与 **`Qwen4-35B-A3B-FP8`**（纯文本 + 原生 BF16 视觉多模态，**主模型权重 100% 原生无损 & Target Greedy `lm_head` 100% Bit-Exact**）：256 专家全驻留 GPU、**19 个零寄存器溢出定制 SM89 CUDA 扩展** + **`FI-SM89-Opt`** CuTe-DSL GDN 算子，**同时支持 DMTP 与 DFlash2 两种投机解码模式（自动识别切换）**：

- **`v2.5.0` 重磅新增 — DMTP-FP8（`D-MTP` = 原生 QSA MTP + 并行 DFlash2，推荐）**：由主模型原生 MTP 精准预测首个候选 token `T1`，再交由并行 DFlash2 草稿模型续写整块，深度集成 **DMTP-1..7 SM89 极限算子优化**（Last-Token QSA MTP Graph、W4A8 IMMA + BF16 精排 Draft `lm_head`、稀疏 Target 校验、直读 `req_to_token` 的 GQA-8 Split-KV 注意力、Draft 融合 QKVG/SwiGLU）以及 **6 项 DMTP 显存架构修复**（Draft **L0–L3 SWA Ring + L4 Full KV 混合池**、消除 `2.00 GB` 空表与 `2.04 GB` MTP 瞬时权重峰值等，NVFP4 GPU KV 暴涨至 **`1.46M`**、FP8 暴涨至 **`345K` GPU / `1.38M` HiCache**）。在真实日常对话 / 代码 / 245K 超长多轮任务中，平均命中长度提升 **+0.55 ~ +0.70（+17% ~ +25%）**，端到端日常解码净提速 **+9% ~ +18%**（单条最高 **+49%**，`B=8` 并发峰值 **+13% ~ +17%**），同时高命中峰值全面超越 `v2.4.0`（NVFP4 `B=32` **`11,100 tok/s`**，FP8 `B=10` **`4,535 tok/s`**）。
- **100% 向后兼容 — DFlash2-FP8（`v2.4.0` / `v2.5.0`）**：完整保留旧版 `Qwen4-35B-A3B-Dflash2-FP8` 支持，且受益于 `v2.5.0` 底层算子升级，高命中峰值同步提升至 **`836.7 tok/s` (`B=1`) / `5,084.6 tok/s` (`B=10`) / `11,088.7 tok/s` (`B=32`)**，无需主模型 MTP 权重并享有最大纯显存 KV 容量（NVFP4 **`~2.14M`**）。

---

## 实测性能（单卡 RTX 4090 48GB，`v2.5.0`）

> 主模型权重保持 **100% 原版权重无损**，Target Greedy `lm_head`（`temperature=0`）采用 **Exact Cauchy-Schwarz INT8 粗筛 + 原生 BF16 精确 Top-K 复核**（与原生 BF16 **100.000% Bit-Exact**，非贪心 / `return_logprob` / grammar 自动回退精确 BF16）。DMTP 与 DFlash2 两种模式均 100% 通过 **多模态视觉 Vision**、**非贪婪 `logprobs`** 与 **Needle-in-a-Haystack 3/3 (`43K / 86K / 172K`)** 精度验收。

### 1. 真实日常对话与超长多轮实测（11 条生产 Prompt，短对话 → `245K` 超长上下文）

| 真实日常场景（11 条生产 Prompt，`max_tokens=256`） | **FP8 — DFlash2 (`v2.4.0`)** | **FP8 — DMTP (`v2.5.0`)** | **NVFP4 — DFlash2 (`v2.4.0`)** | **NVFP4 — DMTP (`v2.5.0`)** | DMTP 提升 |
|---|---:|---:|---:|---:|---:|
| **日常单路贪婪 (`temp=0.0`，11 条均值)** | `al=2.87` / `235.8 tok/s` | **`al=3.35`** / **`257.3 tok/s`** | `al=2.80` / `277.2 tok/s` | **`al=3.38`** / **`311.6 tok/s`** | **FP8 +9.1% / NVFP4 +12.4%**（命中 `+0.48–0.59`） |
| **日常单路采样 (`temp=1.0`，11 条均值)** | `al=2.74` / `212.3 tok/s` | **`al=3.43`**（前 8 条 `3.56`）/ **`245.0 tok/s`** | `al=2.70` / `245.2 tok/s` | **`al=3.24`** / **`288.7 tok/s`** | **FP8 +15.4% / NVFP4 +17.7%**（命中 `+0.55–0.69`） |
| **超长多轮对话 (`232K–245K`，`temp=0`)** | `~255 tok/s` | **`250.8 – 274.6 tok/s`**（240K 缓存 **`87.7 ms`**） | `310.6 – 341.4 tok/s`（`al=3.02–3.55`） | **`315.3 – 373.3 tok/s`**（`al=3.85–4.12`） | **均值 +6%（NVFP4 单条最高 +15.5%）** |
| **日常多并发混合 (`B=8`，`temp=1.0`)** | 服均 `456.7` / 峰 `645.4`（`al=2.50`） | 整批 **`549.1`** / 服均 **`561.2`** / 峰 **`752.4`**（`al=2.82`） | 整批 `701.9` / 服均 `744.1` / 峰 `948.2`（`al=2.55`） | 整批 **`785.5`** / 服均 **`906.0`** / 峰 **`1,072.5`**（`al=3.16`） | **FP8 峰值 +16.6% / NVFP4 整批 +11.9%（服均 +21.8%）** |

### 2. 全量 `v2.4.0` 同款对比矩阵：显存容量、长文 Prefill、常规与高命中 Decode

| 测试场景 | 基线 SGLang (FP8) | **FP8 — DFlash2 (`v2.4.0`)** | **FP8 — DMTP (`v2.5.0`)** | **NVFP4 — DFlash2 (`v2.5.0`)** | **NVFP4 — DMTP (`v2.5.0`)** |
|---|---:|---:|---:|---:|---:|
| **主模型 + 草稿 (+ MTP) 显存** | `37.8 GB`（换页） | `37.38 + 0.90 GB` | `37.67 + 0.54 + 0.76 GB` | `24.60 + 0.92 GB` | **`24.60 + 0.54 + 1.52 GB`** |
| **GPU 显存 KV / HiCache / 并发** | `1.05M`（换页） | `554K` GPU（`2.22M` 3×）/ `B=10` | **`345,216` GPU**（`1.38M` 3×，较修复前 **3.20×**）/ `B=10` | **`~2.14M`**（`0.91`）/ `1.60M`（`0.85`）/ **`B=32`** | **`1,464,640` GPU**（`0.89`，较修复前 **2.82×**；`3.66M` 1.5×）/ **`B=32`** |
| **冷启动长文 Prefill (`37K–117.7K`)** | `1,950 tok/s` | `25,486 – 27,319 tok/s` | **`24,766 – 25,562 tok/s`**（`B=4×6K` `23.6K`） | `25,879 – 27,701 tok/s` | **`25,467 – 26,290 tok/s`**（`B=4×6K` `24.2K`） |
| **前缀缓存 TTFT (`54.7K–68.4K`)** | `~24.8 s`（冷算） | `73.8 ms` B=1 / `159.0 ms` B=10 | **`100.4 ms`** B=1 / **`162.9 ms`** B=10 | `71.9 ms` B=1 / `145.7 ms` B=10 | **`87.8 ms`** B=1 / **`145.4 ms`** B=10 |
| **单路常规 Decode（Math / CN+Code）** | `33.5 tok/s` | `502.6` / `257.7 tok/s` | `421.3` / **`293.6 tok/s`**（CN+Code `+13.9%`） | `584–642` / `361.8 tok/s` | `475.6` / **`415.0 tok/s`**（CN+Code `+14.7%`） |
| **单路高命中 `B=1` (`al≈7.90–7.98`)** | `33.5 tok/s` | 峰值 `651.4` | 整批 `629.3` / 峰值 **`674.2`**（`+3.5%`） | 整批 `762.0` / 峰值 **`836.7`** | 整批 `731.9`（`10.86 ms/步`） |
| **10 并发独立 Coding (`B=10`)** | `~123 tok/s` | 整批 `951.3`（单路 `107.9`） | 整批 **`952.7`**（单路 **`109.4`**） | 整批 `1,389.6`（单路 `157.2`） | 整批 `1,207.4`（单路 `142.5`） |
| **10 并发高命中 `B=10` (`al≈7.97`)** | `~123 tok/s` | 峰值 `3,933.7` | 整批 **`4,050.7`** / 峰值 **`4,535.2`**（`+15.3%`） | 整批 `4,441.1` / 峰值 **`5,084.6`** | 整批 **`4,373.3`**（`18.24 ms/步`） |
| **高并发独立 Coding (`B=24 / B=32`)** | OOM / 换页 | 显存上限 `B=10` | 显存上限 `B=10` | `2,411` / `2,730` 整批 | `2,253` / `2,544` 整批 |
| **高并发高命中 `B=24 / B=32`** | OOM / 换页 | 显存上限 `B=10` | 显存上限 `B=10` | `B=32`: 整批 `9,615` / 峰值 **`11,089`** | **`B=24`: 整批 `8,555` (`22.4 ms`) / `B=32`: 整批 `9,800` / 峰值 `11,100`** |
| **多模态 Vision + Logprob + NIH** | — | 通过 | **全部通过（NIH 3/3）** | **全部通过** | **全部通过（NIH 3/3）** |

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

## 4. 启动 Server（自动识别 DMTP 与 DFlash2）

`sglang-qwen4-4090` 与 `scripts/launch_server.sh` 会自动完成两项识别：
1. **自动识别主模型精度（`NVFP4` / `FP8`）**（可通过 `--quant-mode nvfp4|fp8` 手动指定）；
2. **自动识别草稿投机模式（`DMTP` / `DFlash2`）**（可通过 `--spec-mode dmtp|dflash2` 手动指定），DMTP 模式下自动开启 DMTP-1..7 全部 SM89 极限算子、Draft 混合 SWA Ring KV、FP8 草稿 KV、`SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1` 与最优显存配比。

### 模式 A：DMTP-FP8（推荐 — 真实日常 / 代码 / 超长上下文速度最优）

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

### 模式 B：旧版 DFlash2-FP8（最大纯显存 KV 容量，无需主模型 MTP 权重）

```bash
# NVFP4 + DFlash2-FP8（B=32，0.91 下 ~2.14M 纯显存 KV）
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-NVFP4 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --host 0.0.0.0 --port 30000

# FP8 + DFlash2-FP8（B=10，0.93 下 554K GPU KV + 1.66M HiCache = 2.22M L1+L2）
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --host 0.0.0.0 --port 30000
```

### 模式 C：FP8 — Lazy-Pinned Host UVA 双层 KV（单条 `1M` / `10×105K` 互不共享并发）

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
