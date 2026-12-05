# sglang-Qwen4-35B-A3B-4090

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/yhfgyyf/sglang-Qwen4-35B-A3B-4090)](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)
[![ModelScope DFlash2-FP8](https://img.shields.io/badge/ModelScope-DFlash2--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**[English](README.md)** | **中文**

基于 [**SGLang**](https://github.com/sgl-project/sglang)（Qwen4 day-0 commit `b69214f35`）深度定制的单卡 **RTX 4090 48GB (`sm_89`)** 极限推理分支，面向 **`Qwen4-35B-A3B-FP8`**（纯文本 + 原生 BF16 视觉多模态，**不对主模型本身权重做任何在线量化**）：256 专家全驻留 GPU、定制 SM89 CUDA 算子、**DFlash2-FP8** 投机解码、**ReplaySSM**（省 `2.46 GB` 显存并将 B=10 步耗时降至 `27.6 ms`）与原生 **NVFP4 + QSA + Mamba 前缀缓存及内存 HiCache（`665K` GPU / `2.66M` L1+L2 容量）**。

---

## 实测性能（单卡 RTX 4090 48GB，主模型原版权重无损加载）

| 测试场景 | 基线 SGLang | **本项目（原版权重）** | 提速 |
|---|---:|---:|---:|
| **单并发冷 Prefill**（20K–48K 长文） | `1,950 tok/s` | **`20,140 tok/s`** 均速（峰值 **`20,733 tok/s`**，**零主模型量化**） | **10.3–10.6×** |
| **前缀缓存 TTFT**（48.5K / 434K） | `~24.8 s`（48.5K 冷算） | **`47.5 ms`** L1 / **`70.1 ms`** L2 内存（48.5K）；**`212.9 ms`** L1（434K） | **较冷算提速 36–113×** |
| **单并发 Decode (B=1)** | `33.5 tok/s` | **最高 `530.4 tok/s`**（`13.4–14.0 ms/步`，常规 `203–380 tok/s`，634K 纯 HBM 达 `245.6 tok/s`） | **6.1–15.8×** |
| **10 并发 Decode (B=10)** | `~123 tok/s` | **最高 `2,462.5 tok/s`**（开启 ReplaySSM 仅 `27.6 ms/步`，全量 CUDA Graph） | **最高 20.0×** |
| **KV Cache 容量（纯 HBM / L1+L2）** | `1.05M`（伴随专家换页） | **`665,088` GPU HBM** / **`2.66M` HiCache**（或 **`~1.66M–1.86M`** Lazy-Host UVA） | **零换页** |

核心优化：消除 `paged_experts` PCIe 换页（256 专家全 GPU 常驻）、不量化主模型任何原始权重（dense/visual/HC/`lm_head` 全保持原版 BF16）、开启 **`--enable-linear-replayssm-spec`**（净省 `2.46 GB` 显存，L1 纯 HBM KV 翻倍 `329K→665K`，B=10 步耗时从 `39.2→27.6 ms`）、原生支持 **NVFP4 (`fp4_e4m3_block16` + 块缩放因子) + QSA Indexer + Mamba 统一 Radix 前缀缓存与内存 HiCache**、Decode/Verify/Draft 全链路 CUDA Graph（GPU 有效忙碌 `98.2%–99.1%`）、11 个全 0-spill 定制 SM89 算子——含解锁 4090 大 Tile `256×128` BF16 `cuBLASLt` GEMM（L2 `94%→70%`、TC `61%→91–95%`）、参考 [**QwenLM/FlashQLA**](https://github.com/QwenLM/FlashQLA) 的 SM89 融合 GDN Chunked Prefill（较 FLA Triton 提速 `2.60×`）、0-spill FP32 累加 `moe_decode_v5`（`93.9%` DRAM）、`qsa_decode_nvfp4_tc_split`、`dflash_draft_splitkv_bf16`、融合 `silu_mul_quant_fp8_g128` 及 `DFlashDraftKVRing`。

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

| 权重名称 | ModelScope | HuggingFace |
|---|---|---|
| **Qwen4-35B-A3B-FP8**（主模型） | [Qwen/Qwen4-35B-A3B-FP8](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B-FP8) | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) |
| **Qwen4-35B-A3B-Dflash2-FP8**（推荐草稿模型，534 MB） | [yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) | [yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) |
| **Qwen4-35B-A3B-Dflash2**（原版 BF16，790 MB） | [RadixArk/Qwen4-35B-A3B-Dflash2](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-Dflash2) | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) |

ModelScope 一键下载：

```bash
pip install -U modelscope
modelscope download --model Qwen/Qwen4-35B-A3B-FP8 --local_dir ./models/Qwen4-35B-A3B-FP8
modelscope download --model yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8 --local_dir ./models/Qwen4-35B-A3B-Dflash2-FP8
```

---

## 3. 环境安装

硬件与环境要求：Linux x86_64、已解锁的 **RTX 4090 48GB** (`sm_89`)、**60GB+ 主机内存**（用于 PLE N-gram 锁页表与内存 HiCache / 惰性 Host UVA）、Python 3.12、CUDA 12.8/13.0、PyTorch（含 `sglang-kernel` 与 `triton`）。

### 方式 A：直接安装 Release 预编译 `.whl`（推荐）

```bash
conda create -n qwen4 python=3.12 -y && conda activate qwen4

# 安装与本地 CUDA 匹配的 PyTorch / Triton / sglang-kernel
pip install torch triton sglang-kernel transformers

# 安装 Release whl 包（Python 3.12 + CUDA 13.0，内置预编译 SM89 .so 算子，跨版本自动 JIT 回退编译）
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v1.0.0/sglang_qwen4_4090_cu130-1.0.0-cp312-cp312-linux_x86_64.whl
```

### 方式 B：从源码安装

```bash
git clone https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090.git
cd sglang-Qwen4-35B-A3B-4090
pip install --no-build-isolation -e .
sglang-qwen4-build-ext --into-pkg-lib
```

运行环境与算力解锁检测：

```bash
sglang-qwen4-check-env
```

---

## 4. 启动 Server

默认启动参数已切换为 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` + `--mem-fraction-static 0.93` + `--enable-linear-replayssm-spec`（净省 `2.46 GB` 显存，纯 GPU HBM KV 翻倍至 `665K`，B=10 步耗时从 `39.2→27.6 ms`，且通过 10 并发突发 / 634K 长文 / 1080p 视觉 4/4 极限压测，最低显存余量 `>=647 MiB`、零 OOM）。以下两种模式均支持 `10` 并发、`bs=[1,2,4,6,8,10]` 全量 CUDA Graph 与零主模型量化：

> **提示**：`scripts/launch_server.sh` 与源码安装版 `sglang-qwen4-4090` 已内置上述默认参数；下方 CLI 命令显式带上对应参数，可直接兼容已发布的 `v1.0.0` `.whl` 包，无需重新打包或重装。

### 上下文长度与并发能力对比：内存 HiCache vs. Lazy-Host UVA

| 对比维度 | **方式 1：内存 HiCache（默认推荐）** | **方式 2：Lazy-Pinned Host UVA** |
|---|---|---|
| **单条活跃上下文上限** | 最高 **`665K`** 纯 GPU HBM（实测 `634K` 达 `245.6 tok/s`，大海捞针精确命中） | 最高 **`1M`** 单条输入（`~610K–816K` GPU 热区 + `1.05M` UVA） |
| **KV / 前缀缓存总容量** | **`2.66M`**（`665K` GPU L1 + `2.00M` 内存 L2）+ **`193`** Mamba 槽位（`48` GPU + `145` 内存） | **`~1.66M`**（`~610K` GPU + `1.05M` UVA，开 Radix）或 **`~1.86M`**（`~816K` GPU + `1.05M` UVA，关 Radix） |
| **10 并发（共享前缀）** | **最快**——10 并发复用 1 份 HBM KV（最高 **`2,462.5 tok/s`**），L1/L2 前缀命中 TTFT 仅 `47–70 ms` | 开启 Radix 时可用（仅 `48` 个 GPU Mamba 槽位，无 L2 内存前缀缓存） |
| **10 并发（互不共享独立长文）** | 单并发约 **`~66K/条`** 可同时在 GPU 运行（活跃总计 `665K`），超出后自动排队 | 最高 **`10×105K`（`1.05M` 活跃 tokens）**同时并发无需排队 |
| **Decode 速度与开机内存占用** | **始终 100% 纯 HBM 满速**；启动预分配约 `16.9 GB` 主机内存（`--hicache-ratio 3.0`） | GPU 热区满速，溢出至 UVA 的冷槽需跨 PCIe 读取；**开机 `0 B` 锁页内存** |
| **适用场景** | 多轮对话、代码 Agent、RAG / 共享系统提示词、高吞吐在线服务（活跃 `<=665K`） | 单条 `700K–1M` 超长文档、`10×100K` 完全不共享并发、低主机内存环境 |

### 方式 1：原生 NVFP4 前缀缓存 + 内存 HiCache（默认推荐）

```bash
# 一键命令启动（直接兼容 Release v1.0.0 whl 包及源码安装）
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --mem-fraction-static 0.93 --hicache-ratio 3.0 \
  --enable-linear-replayssm-spec \
  --host 0.0.0.0 --port 30000

# 或使用启动脚本（已默认内置 mem=0.93、expandable_segments、ReplaySSM 与 hicache-ratio=3.0）
MODEL_PATH=./models/Qwen4-35B-A3B-FP8 \
DRAFT_MODEL_PATH=./models/Qwen4-35B-A3B-Dflash2-FP8 \
PORT=30000 bash scripts/launch_server.sh
```

### 方式 2：Lazy-Pinned Host UVA 双层 KV（支持单条 `1M` / `10×105K` 互不共享并发）

开启 `SGLANG_QSA_LAZY_HOST_KV=1` 并关闭 HiCache（`--hicache-ratio 0`），开机 `0 B` 锁页内存，活跃 KV 超出显存热区时按需惰性映射至宿主机内存零拷贝 UVA：

```bash
# 一键命令启动（保留 GPU Radix 前缀缓存：~610K GPU 热区 + 1.05M UVA = ~1.66M 活跃 KV）
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True SGLANG_QSA_LAZY_HOST_KV=1 sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --mem-fraction-static 0.93 --hicache-ratio 0 --max-mamba-cache-size 48 \
  --enable-linear-replayssm-spec \
  --host 0.0.0.0 --port 30000

# 一键命令启动（关闭前缀缓存换最大 GPU 热区：~816K GPU 热区 + 1.05M UVA = ~1.86M 活跃 KV）
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True SGLANG_QSA_LAZY_HOST_KV=1 sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --mem-fraction-static 0.93 --hicache-ratio 0 --disable-radix-cache --max-mamba-cache-size 10 \
  --enable-linear-replayssm-spec \
  --host 0.0.0.0 --port 30000

# 或使用启动脚本（如需 ~816K+1.05M 模式，追加 DISABLE_RADIX_CACHE=1 MAX_MAMBA_CACHE_SIZE=10）
SGLANG_QSA_LAZY_HOST_KV=1 ENABLE_HICACHE=0 \
MODEL_PATH=./models/Qwen4-35B-A3B-FP8 \
DRAFT_MODEL_PATH=./models/Qwen4-35B-A3B-Dflash2-FP8 \
PORT=30000 bash scripts/launch_server.sh
```

---

## 5. 测试与压测

```bash
# SM89 自定义算子精度与 CUDA Graph 变输入回放测试
python3 tests/test_sm89_kernels.py

# 端到端 Prefill / 单并发 Decode / 10 并发 Decode / 多模态视觉测试（加 --stress-1m 可测 10×105K 1M 上下文）
python3 tests/bench_server.py --base-url http://127.0.0.1:30000
```

## 开源协议

Apache-2.0 协议（详见 [LICENSE](LICENSE)）。Fork 自 [sgl-project/sglang](https://github.com/sgl-project/sglang)（Apache-2.0）。
