# sglang-Qwen4-35B-A3B-4090

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/yhfgyyf/sglang-Qwen4-35B-A3B-4090)](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)
[![ModelScope DFlash2-FP8](https://img.shields.io/badge/ModelScope-DFlash2--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**[English](README.md)** | **中文**

基于 [**SGLang**](https://github.com/sgl-project/sglang)（Qwen4 day-0 commit `b69214f35`）深度定制的单卡 **RTX 4090 48GB (`sm_89`)** 极限推理分支，原生支持 **`Qwen4-35B-A3B-NVFP4`** 与 **`Qwen4-35B-A3B-FP8`**（纯文本 + 原生 BF16 视觉多模态，**不对主模型本身权重做任何在线量化**）：256 专家全驻留 GPU、18 个零寄存器溢出定制 SM89 CUDA 扩展（含 L2 常驻 Slab 归约 NVFP4 MoE、Zero-SMEM-H0 ReplaySSM v8 + 惰性循环折叠、1-Pass BF16 Softcap-ArgMax/Top-K 与单栅栏 HC Mix v7）、**`FI-SM89-Opt`** FlashInfer SM89 GDN 算子、**DFlash2-FP8** 投机解码与原生 **NVFP4 + QSA + Mamba 统一 Radix 前缀缓存及内存 HiCache（NVFP4 纯 GPU 显存 GDDR6X KV 达 `2.23M`；FP8 `644K` GPU / `2.57M` L1+L2）**。

---

## 实测性能（单卡 RTX 4090 48GB，主模型原版权重无损加载）

| 测试场景 | 基线 SGLang (FP8) | **本项目 — FP8 (最新 `main`)** | **本项目 — NVFP4 (最新 `main`)** | 较基线提速 |
|---|---:|---:|---:|---:|
| **主模型 + 草稿显存** | `37.8 GB`（专家换页） | `36.92 + 0.88 GB`（全驻留 GPU） | **`23.84 + 0.88 GB`**（净省 `13.08 GB`） | **零换页** |
| **纯显存 KV / 最大并发** | `1.05M`（伴随换页） | `643,648` GPU（`2.57M` HiCache）/ `B=10` | **`2,227,072` 纯显存** / **`B=32`**（`128` Mamba，`L=32` 环） | **3.46× 显存 KV / 3.2× 并发** |
| **冷启动长文 Prefill (25K–80.1K)** | `1,950 tok/s` | **`23,646 – 25,202 tok/s`**（80.1K 达 `23,803`，37K 达 `24,355`，61.5K 达 `23,709`，`B=4×6K` 达 `22,512`） | **`23,722 – 25,332 tok/s`**（80.1K 达 `23,858`，37K 达 `23,938`，61.5K 达 `23,722`，`B=4×6K` 达 `22,643`，**`B=10×6.2K` 达 `25,332`**） | **12.2–13.0×** |
| **前缀缓存 TTFT**（37K / 48.5K / 434K） | `~24.8 s`（48.5K 冷算） | **`47.5–76.9 ms`** L1 / **`70.1 ms`** L2；**`212.9 ms`**（434K） | **`56.7 ms`** B=1 / **`135.8 ms`** B=10（37K，最高 `2.23M` 纯显存） | **较冷算提速 36–113×** |
| **单并发 Decode (`B=1`，常规任务)** | `33.5 tok/s` | Math **`489.3`**、CN+Code **`409.0`**、EN **`205.8`**（**`12.5 ms/步`**） | Math **`556–601.6`**、CN+Code **`466.6`**、EN **`249.0`**（**`10.7–11.2 ms/步`**） | **7.4–18.0×** |
| **单并发 Decode (`B=1`，重复文档高命中 96%+)** | `33.5 tok/s` | 中位 **`590.8`** / 峰值 **`601.0 tok/s`**（`12.5–13.0 ms/步`） | 中位 **`688.9`** / 峰值 **`694.6 tok/s`**（客户端峰值 `693.9`，`11.2 ms/步`） | **17.9–20.7×** |
| **10 并发 Decode (`B=10`，独立 EN/Coding)** | `~123 tok/s` | **`24.2–25.1 ms/步`**（EN **`930.2`**，Coding **`993.1`** / 峰值 **`1,145.2`**） | **`17.9–19.4 ms/步`**（EN **`1,157`**，Coding **`1,294.8`** / 峰值 **`1,366.6`**） | **8.1–11.1×** |
| **10 并发 Decode (`B=10`，重复文档高命中 96–97%)** | `~123 tok/s` | 纯解码 **`3,494`** / 峰值 **`3,747.4 tok/s`**（整批 `2,779`） | 纯解码 **`4,148`** / 峰值 **`4,315.6 tok/s`**（`17.87 ms/步`，整批 `3,068–3,387`） | **最高 35.1×** |
| **高并发 Decode (`B=24 / B=32`，独立请求)** | OOM / 换页 | 显存上限 `B=10` | `B=24` Coding **`2,338.7`**（`2,149` EN，**`24.5 ms/步`**）；`B=32` Coding **`2,732.1`**（`2,577` EN，**`27.8–28.2 ms/步`**，峰值 **`2,995.9`**） | **最高 24.4×** |
| **高并发 Decode (`B=24 / B=32`，重复文档高命中 96–98%)** | OOM / 换页 | 显存上限 `B=10` | `B=24` 纯解码 **`6,482`** / 峰值 **`7,677.8 tok/s`**（`24.1 ms/步`，整批 `6,192`）；`B=32` 纯解码 **`7,554`** / 峰值 **`9,266.9 tok/s`**（共享 `8,707` / 独立 `9,048–9,267`，**`27.0–28.3 ms/步`**，整批 `7,157`） | **最高 75.3×** |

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
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.1.0/flashinfer_python-0.7.6.post1-py3-none-any.whl

# 3. 安装 Release 推理引擎 v2.1.0 whl（Python 3.12 + CUDA 13.0，内置 17 个预编译 SM89 .so + sm89_fi_gdn，跨版本自动 JIT 编译）
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.1.0/sglang_qwen4_4090_cu130-2.1.0-cp312-cp312-linux_x86_64.whl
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
| **纯 GPU 显存 KV 容量** | **`2,227,072` tokens**（`12.0 GB` GDDR6X 显存！） | `643,648` tokens（`3.46 GB` 显存） | `~610K–816K` GPU 热区 + `1.05M` UVA |
| **KV / 前缀缓存总容量** | **`2.23M` 纯显存**（加 `--hicache-ratio 2.0` 可扩至 `~6.7M`） | **`2.57M`**（`644K` GPU L1 + `1.93M` 内存 L2） | **`~1.66M–1.86M`**（支持单条 `1M` / `10×105K` 独立并发） |
| **Prefill / Decode 速度** | **`23.7–25.3K`** Prefill，**`11.2 ms`** B=1（高命中 **`695`**），**`17.9–19.4 ms`** B=10（高命中 **`4,316`**），B=32 Coding **`2,732`** / 高命中峰值 **`9,267 tok/s`** | **`23.6–25.2K`** Prefill，**`12.5 ms`** B=1（高命中 **`601`**），**`24.2–25.1 ms`** B=10（Coding **`1,145`** / 高命中 **`3,747`**） | GPU 热区满速，溢出冷槽经 PCIe 读取；开机 `0 B` 锁页内存 |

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
