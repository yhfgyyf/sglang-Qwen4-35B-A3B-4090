# sglang-Qwen4-35B-A3B-4090

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/yhfgyyf/sglang-Qwen4-35B-A3B-4090)](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)
[![ModelScope DFlash2-FP8](https://img.shields.io/badge/ModelScope-DFlash2--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**[English](README.md)** | **中文**

基于 [**SGLang**](https://github.com/sgl-project/sglang)（Qwen4 day-0 commit `b69214f35`）深度定制的单卡 **RTX 4090 48GB (`sm_89`)** 极限推理分支，原生支持 **`Qwen4-35B-A3B-NVFP4`** 与 **`Qwen4-35B-A3B-FP8`**（纯文本 + 原生 BF16 视觉多模态，**主模型权重 100% 原生无损 & Target Greedy `lm_head` 100% Bit-Exact**）：256 专家全驻留 GPU、18 个零寄存器溢出定制 SM89 CUDA 扩展 + **`FI-SM89-Opt`** CuTe-DSL GDN 算子（含 **`v2.4.0` Roofline 与微架构极限优化**：**Exact Cauchy-Schwarz INT8 粗筛 + BF16 精确复核 Target `lm_head`** 与 Draft 融合 Top-16、**WG3 异步 `cp.async(Z)` 重叠 GDN Prefill 融合 Gated RMSNorm**、**常驻融合量化 NVFP4 MoE Prefill + 零溢出 Multi-Slab W2**、**双流异步 Shared-Expert 重叠 + 抗偏斜 MoE Decode**、**零同步 HyperConnection v24/v7**、**QSA Prefill `output_gate` 融合**（默认 100% Bit-Exact FP16）、**1-Barrier 4-Stage Decode TC 与零冲突 ReplaySSM v8** 及全部 `v2.3.0` 算子融合）、**DFlash2-FP8** 投机解码与原生 **NVFP4 + QSA + Mamba 统一 Radix 前缀缓存及内存 HiCache**。

---

## 实测性能（单卡 RTX 4090 48GB，`v2.4.0`）

> 主模型权重保持 **100% 原版权重无损**，Target Greedy `lm_head`（`temperature=0`）采用 **Exact Cauchy-Schwarz INT8 粗筛 + 原生 BF16 精确 Top-K 复核**（与原生 BF16 **100.000% Bit-Exact**，非贪心 / `return_logprob` / grammar 自动回退精确 BF16；与 DFlash2 Draft 融合 Top-16 共享同一份 `489 MB` Per-Channel INT8 + CS 元数据缓存，较 `v2.3.0` 零额外显存占用）。

| 测试场景 | 基线 SGLang (FP8) | **本项目 — FP8 (`v2.4.0`)** | **本项目 — NVFP4 (`v2.4.0`)** | 较基线提速 |
|---|---:|---:|---:|---:|
| **主模型 + 草稿显存** | `37.8 GB`（专家换页） | `37.38 + 0.90 GB`（全驻留 GPU，含 `0.49 GB` 共享 INT8 CS 头） | **`24.31 + 0.90 GB`**（净省 `13.07 GB`，全驻留） | **零换页** |
| **显存 KV / 最大并发** | `1.05M`（伴随换页） | `554,624` GPU（`2.22M` HiCache 3×）/ `B=10` | **`~2.14M` 纯显存**（`0.91`）/ `1.64M` GPU + `4.10M` HiCache（`0.85`）/ **`B=32`** | **最高 3.8× KV / 3.2× 并发** |
| **冷启动长文 Prefill (35K–91.1K)** | `1,950 tok/s` | **`25,486 – 27,319 tok/s`**（37K `27,226`，**54.7K `27,319`**，**91.1K `26,810`**，`B=4×8.9K` `25,486`，`B=10×9.1K` `25,794`） | **`25,879 – 27,701 tok/s`**（**37K `27,701`**，**54.7K `27,554`**，**91.1K `27,097`**，`B=4×8.9K` `25,918`，`B=10×9.1K` `26,199`） | **13.3–14.2×** |
| **前缀缓存 TTFT**（54.7K / 434K） | `~24.8 s`（48.5K 冷算） | **`73.8 ms`** B=1 / **`159.0 ms`** B=10（54.7K）；**`212.9 ms`**（434K） | **`71.9 ms`** B=1 / **`145.7 ms`** B=10（54.7K） | **较冷算提速 35–116×** |
| **单并发 Decode (`B=1`，常规任务)** | `33.5 tok/s` | Math **`502.6`**、EN **`347.2`**、CN+Code **`257.7`**（**`11.55–11.81 ms/步`**） | Math **`584.3–641.9`**、EN **`391.5`**、CN+Code **`361.8`**（**`9.67–9.78 ms/步`**） | **10.8–19.2×** |
| **单并发 Decode (`B=1`，重复文档高命中 93–96%)** | `33.5 tok/s` | 中位 **`642.2`** / 峰值 **`651.4 tok/s`**（客户端峰值 `645.3`，最小 **`11.95 ms/步`**） | 中位 **`780.9`** / 峰值 **`792.6 tok/s`**（客户端峰值 `787.7`，最小 **`10.03 ms/步`**，`7.73/8` 命中） | **19.4–23.7×** |
| **10 并发 Decode (`B=10`，独立 Coding)** | `~123 tok/s` | Coding **`951.3`** 整批（峰值 `1,092.9` / 单路 `107.9`） | Coding **`1,389.6`** 整批（峰值 **`1,563.5`** / 单路 **`157.2`**，最小 `18.79 ms/步`） | **7.7–11.3×** |
| **10 并发 Decode (`B=10`，重复文档高命中 96–97%)** | `~123 tok/s` | 纯解码 **`3,378`** / 峰值 **`3,933.7 tok/s`**（最小 **`19.73 ms/步`**，整批 **`2,985`**） | 纯解码 **`3,944`** / 峰值 **`4,751.3 tok/s`**（最小 **`16.48 ms/步`**，整批 **`3,431`**） | **最高 38.6×** |
| **高并发 Decode (`B=24 / B=32`，独立 Coding)** | OOM / 换页 | 显存上限 `B=10` | `B=24` Coding **`2,411.1`**（单路 `116.8`，峰值 **`3,229`**）；`B=32` Coding **`2,729.8`**（单路 `100.1`，峰值 **`3,234.5`**） | **最高 26.3×** |
| **高并发 Decode (`B=24 / B=32`，重复文档高命中)** | OOM / 换页 | 显存上限 `B=10` | `B=24` 峰值 **`8,001.8 tok/s`**（最小 **`22.77 ms/步`**）；`B=32` 峰值 **`9,640.3 tok/s`**（最小 **`25.82 ms/步`**，中位 `26.03 ms`） | **最高 78.4×** |

---

## 1. 解锁 RTX 4090 FP8 / Tensor Core 算力（必需）

消费级 RTX 4090 默认限制半速 Tensor Core，需先通过 [**JustAResearcher/gpu-unlock-ada**](https://github.com/JustAResearcher/gpu-unlock-ada) 解锁全速算力（实测 FP8 `654 TFLOPS` / BF16 `330 TFLOPS`）。

一键安装并写入 GRUB 引导参数（Linux，完成后必须**冷关机重启**）：

```bash
bash scripts/unlock_4090_fp8.sh
# 彻底断电关机后再开机，验证解锁状态：
sglang-qwen4-check-env
```

---

## 2. 模型与 DFlash2 权重地址（ModelScope / HuggingFace）

| 权重名称 | ModelScope | HuggingFace | 说明 |
|---|---|---|---|
| **Qwen4-35B-A3B-NVFP4**（主模型，推荐） | [RadixArk/Qwen4-35B-A3B-NVFP4](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 显存 `23.84 GB`，支持 `B=32` 与 `2.29M` 纯显存 KV，速度最快 |
| **Qwen4-35B-A3B-FP8**（主模型） | [Qwen/Qwen4-35B-A3B-FP8](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B-FP8) | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | 显存 `36.92 GB`，支持 `B=10`、`665K` GPU / `2.66M` HiCache |
| **Qwen4-35B-A3B-Dflash2-FP8**（推荐草稿模型） | [yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) | [yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) | `534 MB`，NVFP4 与 FP8 通用 |
| **Qwen4-35B-A3B-Dflash2**（原版 BF16 草稿） | [RadixArk/Qwen4-35B-A3B-Dflash2](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-Dflash2) | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | `790 MB` 原版 BF16 |

ModelScope 一键下载：

```bash
pip install -U modelscope
# 推荐下载 NVFP4 主模型（如需 FP8 改为 Qwen/Qwen4-35B-A3B-FP8）
modelscope download --model RadixArk/Qwen4-35B-A3B-NVFP4 --local_dir ./models/Qwen4-35B-A3B-NVFP4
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
#    可直接从本仓库 Release 下载，或从 PyPI 安装（pip install -U flashinfer-python==0.7.6.post1）：
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.4.0/flashinfer_python-0.7.6.post1-py3-none-any.whl

# 3. 安装 Release 推理引擎 v2.4.0 whl（Python 3.12 + CUDA 13.0，内置 18 个预编译 SM89 .so + sm89_fi_gdn，跨版本自动 JIT 编译）
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.4.0/sglang_qwen4_4090_cu130-2.4.0-cp312-cp312-linux_x86_64.whl
```

### 方式 B：从源码安装

```bash
git clone https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090.git
cd sglang-Qwen4-35B-A3B-4090
pip install -U "flashinfer-python>=0.7.4"
pip install --no-build-isolation -e .
sglang-qwen4-build-ext --into-pkg-lib
```

运行环境、算力解锁、`FI-SM89-Opt` 及全部 18 个 SM89 算子检测：

```bash
sglang-qwen4-check-env
```

---

## 4. 启动 Server

`sglang-qwen4-4090` 与 `scripts/launch_server.sh` 会自动根据 `hf_quant_config.json` 或模型路径**识别 NVFP4 / FP8**，默认开启全部 SM89 CUDA 算子与 `FI-SM89-Opt` 并匹配最优并发与显存参数（也可通过 `--quant-mode nvfp4|fp8` 手动指定）。

### 模式对比：NVFP4 纯显存高并发 vs. FP8 内存 HiCache vs. FP8 Lazy-Host UVA

| 对比维度 | **NVFP4：纯显存高并发（推荐）** | **FP8：内存 HiCache（FP8 默认）** | **FP8：Lazy-Pinned Host UVA** |
|---|---|---|---|
| **最大并发 / Mamba 槽位** | **`B=32`** / **`128`** GPU Mamba 槽位 | `B=10` / `48` GPU + `145` 内存槽位 | `B=10` / `48` GPU（关 Radix 为 `10`） |
| **纯 GPU 显存 KV 容量** | **`~2.14M` tokens**（`0.91`；或 `0.85` 下 `1.65M` GPU + `4.13M` HiCache） | `563,968` tokens（`3.02 GB` 显存；`LM_HEAD=0` 为 `644K`） | `~550K–780K` GPU 热区 + `1.05M` UVA |
| **KV / 前缀缓存总容量** | **`~2.14M` 纯显存**（加 `--hicache-ratio 1.5` 可扩至 `4.1M+`） | **`2.26M`**（`564K` GPU L1 + `1.69M` 内存 L2） | **`~1.6M–1.8M`**（支持单条 `1M` / `10×105K` 独立并发） |
| **Prefill / Decode 速度** | **`25.9–27.7K`** Prefill，**`9.67 ms`** B=1（高命中 **`793`**），**`16.5–18.8 ms`** B=10（Coding `1,390` / 高命中 **`4,751`**），B=32 **`25.82 ms`** / 高命中峰值 **`9,640 tok/s`** | **`25.5–27.3K`** Prefill，**`11.55 ms`** B=1（高命中 **`651`**），**`19.7 ms`** B=10（高命中 **`3,934`**） | GPU 热区满速，溢出冷槽经 PCIe 读取；开机 `0 B` 锁页内存 |

### 方式 1：`Qwen4-35B-A3B-NVFP4` — 纯显存高并发（`B=32`，`2.29M` 纯显存 KV）

```bash
# 一键启动（自动识别 NVFP4：B=32，128 Mamba 槽，2.29M 纯显存 KV，默认开启 SM89 算子与 FI-SM89-Opt）
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-NVFP4 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --host 0.0.0.0 --port 30000

# 或使用启动脚本
MODEL_PATH=./models/Qwen4-35B-A3B-NVFP4 \
DRAFT_MODEL_PATH=./models/Qwen4-35B-A3B-Dflash2-FP8 \
PORT=30000 bash scripts/launch_server.sh
```

### 方式 2：`Qwen4-35B-A3B-FP8` — 原生 NVFP4 前缀缓存 + 内存 HiCache（`B=10`，`2.66M` L1+L2）

```bash
# 一键启动（自动识别 FP8：B=10，48 GPU Mamba 槽，665K GPU / 2.66M HiCache，默认开启 SM89 算子与 FI-SM89-Opt）
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --host 0.0.0.0 --port 30000

# 或使用启动脚本
MODEL_PATH=./models/Qwen4-35B-A3B-FP8 \
DRAFT_MODEL_PATH=./models/Qwen4-35B-A3B-Dflash2-FP8 \
PORT=30000 bash scripts/launch_server.sh
```

### 方式 3：`Qwen4-35B-A3B-FP8` — Lazy-Pinned Host UVA 双层 KV（单条 `1M` / `10×105K` 互不共享并发）

```bash
# 保留 GPU Radix 前缀缓存（~610K GPU 热区 + 1.05M UVA = ~1.66M 活跃 KV）
SGLANG_QSA_LAZY_HOST_KV=1 sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --hicache-ratio 0 --max-mamba-cache-size 48 \
  --host 0.0.0.0 --port 30000

# 关闭前缀缓存换最大 GPU 热区（~816K GPU 热区 + 1.05M UVA = ~1.86M 活跃 KV）
SGLANG_QSA_LAZY_HOST_KV=1 sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --hicache-ratio 0 --disable-radix-cache --max-mamba-cache-size 10 \
  --host 0.0.0.0 --port 30000
```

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

Apache-2.0 协议（详见 [LICENSE](LICENSE)）。Fork 自 [sgl-project/sglang](https://github.com/sgl-project/sglang)（Apache-2.0）。
