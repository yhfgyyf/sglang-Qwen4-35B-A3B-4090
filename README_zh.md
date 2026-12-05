# sglang-Qwen4-35B-A3B-4090

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/yhfgyyf/sglang-Qwen4-35B-A3B-4090)](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)
[![ModelScope DFlash2-FP8](https://img.shields.io/badge/ModelScope-DFlash2--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**[English](README.md)** | **中文**

基于 [**SGLang**](https://github.com/sgl-project/sglang)（Qwen4 day-0 commit `b69214f35`）深度定制的单卡 **RTX 4090 48GB (`sm_89`)** 极限推理分支，原生支持 **`Qwen4-35B-A3B-NVFP4`** 与 **`Qwen4-35B-A3B-FP8`**（纯文本 + 原生 BF16 视觉多模态，**不对主模型本身权重做任何在线量化**）：256 专家全驻留 GPU、**12 个全 0-spill 定制 SM89 CUDA 算子**（含原生 W4A8 Wide-N NVFP4 MoE）、**`FI-SM89-Opt`** FlashInfer SM89 CuTe-DSL Qwen4 GDN 算子、**DFlash2-FP8** 投机解码、**ReplaySSM** 与原生 **NVFP4 + QSA + Mamba 前缀缓存及内存 HiCache（NVFP4 纯 GPU HBM KV 达 `2.29M`；FP8 `665K` GPU / `2.66M` L1+L2）**。

---

## 实测性能（单卡 RTX 4090 48GB，主模型原版权重无损加载）

| 测试场景 | 基线 SGLang (FP8) | **本项目 — FP8 (`v2.0.0`)** | **本项目 — NVFP4 (`v2.0.0`)** | 较基线提速 |
|---|---:|---:|---:|---:|
| **主模型 + 草稿显存** | `37.8 GB`（专家换页） | `36.92 + 0.88 GB`（全驻留 GPU） | **`23.84 + 0.88 GB`**（净省 `13.08 GB`） | **零换页** |
| **纯 HBM KV / 最大并发** | `1.05M`（伴随换页） | `665,088` GPU（`2.66M` HiCache）/ `B=10` | **`2,291,456` 纯 HBM** / **`B=32`**（`128` Mamba 槽） | **3.45× 显存 KV / 3.2× 并发** |
| **冷启动长文 Prefill (25K–61K)** | `1,950 tok/s` | **`20,784 – 20,982 tok/s`**（`B=4×6K` 达 `20,501`） | **`21,162 – 22,083 tok/s`**（`B=4×6K` 达 `21,484`） | **10.7–11.3×** |
| **前缀缓存 TTFT**（48.5K / 434K） | `~24.8 s`（48.5K 冷算） | **`47.5 ms`** L1 / **`70.1 ms`** L2；**`212.9 ms`**（434K） | **最高 `2.29M` 全量纯 HBM 命中** | **较冷算提速 36–113×** |
| **单并发 Decode (`B=1`)** | `33.5 tok/s` | 最高 **`530.4 tok/s`**（`12.5–13.3 ms/步`；Math `427.5`，EN `189–234`） | 最高 **`561.3 tok/s`**（**`11.0–11.2 ms/步`**；CN+Code `439`，EN `215–238`） | **6.4–16.8×** |
| **10 并发 Decode (`B=10`)** | `~123 tok/s` | **`26.1 ms/步`**（独立 EN/Code `903–969`；共享前缀最高 **`2,462.5`**） | **`20.3 ms/步`**（独立 EN/Code `1,114–1,256`，单步快 **`1.28×`**） | **最高 20×** |
| **高并发 Decode (`B=24 / B=32`)** | OOM / 换页 | 显存上限 `B=10` | **`1,975–2,372 tok/s`** EN / **`2,561 tok/s`** Coding（**服务端峰值 `2,995.9 tok/s`**，`30.9 ms/步`） | **最高 24.4×** |

核心优化：
- **原生 SM89 NVFP4 MoE (`sm89_qwen4_nvfp4_moe.cu`)**：零额外反量化显存（MoE 仅 `16.88 GiB`），`w4a8_8w_bn256` 宽 N 融合 Gate+Up+`SiLU*Mul` Prefill（端到端 `223.1 TFLOPS`，较 Marlin 提速 `1.88×`）、LOP3 4-nibble 解包、`st.global.cs.v4` 流式写回与 `split=4` Decode 内核。
- **`FI-SM89-Opt` FlashInfer SM89 Qwen4 GDN (`sm89_fi_gdn` + `FI_BF16_DEC`)**：内置自包含 CuTe-DSL SM89 GDN Chunked Prefill，采用 SM89 原生硬件 named barrier（`bar.arrive`/`sync`）、GQA-2 融合 `Precompute32`、自适应 `V32`/`V64` 分块、SMEM 内融合 QK L2-norm、`TVMFFI` 零开销派发与无 GPU→CPU 同步 plan 缓存；非 ReplaySSM Decode 走 FlashInfer `gdn_decode_bf16_state`，并保留 FlashQLA v3 回退。
- **Nsight 驱动的双模型共享 SM89 算子（NVFP4 & FP8 均生效，0% 主模型权重在线量化）**：`P8-BF16-LT` `256×128` cuBLASLt + `M>=256` CTA 饱和门控、`P2-QSA` `BQ=4` Multi-Q Union + 5 指令 `prmt.b32` NVFP4 反量化、`P3-HC` 零 Bank 冲突 `ldmatrix.x4` HC Mix v2、`P6-Decode` 4-stage BF16 TC + 融合 `GateUp+SiLU*Mul`、`P7-QSA` NVFP4 TC Split-KV Decode、`P6-DFlash` Split-KV BF16 + `DFlashDraftKVRing`、0-spill FP32 累加 FP8 `moe_decode_v5`（`93.9%` DRAM）、`--enable-linear-replayssm-spec`、Decode/Verify/Draft 全链路 CUDA Graph 及原生 NVFP4 + QSA + Mamba 统一 Radix 前缀缓存与 HiCache。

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
| **Qwen4-35B-A3B-NVFP4**（主模型，推荐） | [RadixArk/Qwen4-35B-A3B-NVFP4](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 显存 `23.84 GB`，支持 `B=32` 与 `2.29M` 纯 HBM KV，速度最快 |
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
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.0.0/flashinfer_python-0.7.6.post1-py3-none-any.whl

# 3. 安装 Release 推理引擎 whl（Python 3.12 + CUDA 13.0，内置 12 个预编译 SM89 .so + sm89_fi_gdn，跨版本自动 JIT 编译）
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.0.0/sglang_qwen4_4090_cu130-2.0.0-cp312-cp312-linux_x86_64.whl
```

### 方式 B：从源码安装

```bash
git clone https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090.git
cd sglang-Qwen4-35B-A3B-4090
pip install -U "flashinfer-python>=0.7.4"
pip install --no-build-isolation -e .
sglang-qwen4-build-ext --into-pkg-lib
```

运行环境、算力解锁、`FI-SM89-Opt` 及全部 12 个 SM89 算子检测：

```bash
sglang-qwen4-check-env
```

---

## 4. 启动 Server

`sglang-qwen4-4090` 与 `scripts/launch_server.sh` 会自动根据 `hf_quant_config.json` 或模型路径**识别 NVFP4 / FP8**，默认开启 `SGLANG_QWEN4_SM89_FI_GDN=1`、`ReplaySSM` 与 `expandable_segments:True` 并匹配最优并发与显存参数（也可通过 `--quant-mode nvfp4|fp8` 手动指定）。

### 模式对比：NVFP4 纯 HBM 高并发 vs. FP8 内存 HiCache vs. FP8 Lazy-Host UVA

| 对比维度 | **NVFP4：纯 HBM 高并发（推荐）** | **FP8：内存 HiCache（FP8 默认）** | **FP8：Lazy-Pinned Host UVA** |
|---|---|---|---|
| **最大并发 / Mamba 槽位** | **`B=32`** / **`128`** GPU Mamba 槽位 | `B=10` / `48` GPU + `145` 内存槽位 | `B=10` / `48` GPU（关 Radix 为 `10`） |
| **纯 GPU HBM KV 容量** | **`2,291,456` tokens**（`12.30 GB` 纯显存！） | `665,088` tokens（`3.56 GB` 显存） | `~610K–816K` GPU 热区 + `1.05M` UVA |
| **KV / 前缀缓存总容量** | **`2.29M` 纯 HBM**（加 `--hicache-ratio 2.0` 可扩至 `~6.8M`） | **`2.66M`**（`665K` GPU L1 + `2.00M` 内存 L2） | **`~1.66M–1.86M`**（支持单条 `1M` / `10×105K` 独立并发） |
| **Prefill / Decode 速度** | **`22.0K`** Prefill，**`11.0 ms`** B=1，**`20.3 ms`** B=10，B=32 峰值 **`2,996 tok/s`** | **`21.0K`** Prefill，**`13.0 ms`** B=1，**`26.1 ms`** B=10，共享前缀峰值 **`2,462 tok/s`** | GPU 热区满速，溢出冷槽经 PCIe 读取；开机 `0 B` 锁页内存 |

### 方式 1：`Qwen4-35B-A3B-NVFP4` — 纯 HBM 高并发（`B=32`，`2.29M` 纯显存 KV）

```bash
# 一键启动（自动识别 NVFP4：开启 NVFP4 MoE + FI-SM89-Opt + B=32 + 128 Mamba + 2.29M 纯 HBM KV）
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
# 一键启动（自动识别 FP8：开启 FP8 MoE v5 + FI-SM89-Opt + B=10 + ReplaySSM + mem=0.93 + HiCache 3.0）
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
