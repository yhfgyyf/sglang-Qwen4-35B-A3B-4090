# sglang-Qwen4-35B-A3B-4090

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/yhfgyyf/sglang-Qwen4-35B-A3B-4090)](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)
[![ModelScope DFlash2-FP8](https://img.shields.io/badge/ModelScope-DFlash2--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**English** | **[中文](README_zh.md)**

Extreme-performance fork of [**SGLang**](https://github.com/sgl-project/sglang) (day-0 Qwen4 commit `b69214f35`) built for serving **`Qwen4-35B-A3B-NVFP4`** and **`Qwen4-35B-A3B-FP8`** (text + native BF16 multimodal vision, **100% lossless target weights & 100% Bit-Exact greedy target `lm_head`**) on a **single RTX 4090 48GB (`sm_89`)** with full 256-expert GPU residency, 18 custom zero-spill SM89 CUDA extensions + **`FI-SM89-Opt`** CuTe-DSL GDN kernels (featuring **`v2.4.0` Roofline & Micro-architecture optimizations**: **Exact Cauchy-Schwarz INT8 Screen + BF16 Exact-Verify Target `lm_head`** with Fused Top-16 Draft, **WG3-Overlapped `cp.async(Z)` GDN Prefill Fused Gated RMSNorm**, **Persistent Fused-Quant NVFP4 MoE Prefill + Zero-Spill Multi-Slab W2**, **Dual-Stream Async Shared-Expert Overlap + Skew-Safe MoE Decode**, **Zero-Sync HyperConnection v24/v7**, **Fused QSA Prefill `output_gate`** (100% bit-exact FP16 default), **1-Barrier 4-Stage Decode TC & Zero-Conflict ReplaySSM v8**, plus all `v2.3.0` fusions), **DFlash2-FP8** speculative decoding, and native **NVFP4 + QSA + Mamba Unified Radix Prefix Cache & Memory HiCache**.

---

## Measured Performance (Single RTX 4090 48GB, `v2.4.0`)

> Target model weights stay **100% checkpoint-native** and Target greedy `lm_head` (`temperature=0`) uses **Exact Cauchy-Schwarz INT8 Screening + Exact BF16 Top-K Verification** (**100.000% Bit-Exact** with native BF16, automatic exact BF16 fallback for non-greedy / `return_logprob` / grammar; shares a single `489 MB` Per-Channel INT8 + Cauchy-Schwarz cache with DFlash2 Draft Fused Top-16, zero extra VRAM over `v2.3.0`).

| Workload | Baseline SGLang (FP8) | **This Repo — FP8 (`v2.4.0`)** | **This Repo — NVFP4 (`v2.4.0`)** | Speedup vs Baseline |
|---|---:|---:|---:|---:|
| **Target + Draft VRAM** | `37.8 GB` (paged) | `37.38 + 0.90 GB` (full GPU, incl. `0.49 GB` shared INT8 CS head) | **`24.31 + 0.90 GB`** (`-13.07 GB`, full GPU) | **Zero swap** |
| **GPU VRAM KV / Concurrency** | `1.05M` (expert swap) | `554,624` GPU (`2.22M` HiCache 3×) / `B=10` | **`~2.14M` Pure-VRAM** (`0.91`) / `1.64M` GPU + `4.10M` HiCache (`0.85`) / **`B=32`** | **Up to 3.8× KV / 3.2× conc** |
| **Cold Prefill (35K–91.1K)** | `1,950 tok/s` | **`25,486 – 27,319 tok/s`** (`27,226` @ 37K, **`27,319`** @ 54.7K, **`26,810`** @ 91.1K, `25,486` B=4×8.9K, `25,794` B=10×9.1K) | **`25,879 – 27,701 tok/s`** (**`27,701`** @ 37K, **`27,554`** @ 54.7K, **`27,097`** @ 91.1K, `25,918` B=4×8.9K, `26,199` B=10×9.1K) | **13.3–14.2×** |
| **Prefix Cache TTFT** (54.7K / 434K) | `~24.8 s` (48.5K cold) | **`73.8 ms`** B=1 / **`159.0 ms`** B=10 (54.7K); **`212.9 ms`** (434K) | **`71.9 ms`** B=1 / **`145.7 ms`** B=10 (54.7K) | **35–116× vs cold** |
| **Single-Conc Decode (`B=1`, Standard)** | `33.5 tok/s` | Math **`502.6`**, EN **`347.2`**, CN+Code **`257.7`** (**`11.55–11.81 ms/step`**) | Math **`584.3–641.9`**, EN **`391.5`**, CN+Code **`361.8`** (**`9.67–9.78 ms/step`**) | **10.8–19.2×** |
| **Single-Conc Decode (`B=1`, High-Spec 93–96%)** | `33.5 tok/s` | Med **`642.2`** / Peak **`651.4 tok/s`** (`645.3` client peak, **`11.95 ms/step`** min) | Med **`780.9`** / Peak **`792.6 tok/s`** (`787.7` client peak, **`10.03 ms/step`** min, `7.73/8` acc) | **19.4–23.7×** |
| **10-Conc Decode (`B=10`, Unshared Coding)** | `~123 tok/s` | Coding **`951.3`** wall (`1,092.9` peak / `107.9/req`) | Coding **`1,389.6`** wall (**`1,563.5`** peak / **`157.2/req`**, `18.79 ms/step` min) | **7.7–11.3×** |
| **10-Conc Decode (`B=10`, High-Spec 96–97%)** | `~123 tok/s` | Pure Dec **`3,378`** / Peak **`3,933.7 tok/s`** (**`19.73 ms/step`** min, Wall **`2,985`**) | Pure Dec **`3,944`** / Peak **`4,751.3 tok/s`** (**`16.48 ms/step`** min, Wall **`3,431`**) | **Up to 38.6×** |
| **High-Conc Decode (`B=24 / B=32`, Unshared Coding)** | OOM / swap | VRAM cap `B=10` | `B=24`: Coding **`2,411.1`** (`116.8/req`, peak **`3,229`**); `B=32`: Coding **`2,729.8`** (`100.1/req`, peak **`3,234.5`**) | **Up to 26.3×** |
| **High-Conc Decode (`B=24 / B=32`, High-Spec)** | OOM / swap | VRAM cap `B=10` | `B=24`: Peak **`8,001.8 tok/s`** (**`22.77 ms/step`** min); `B=32`: Peak **`9,640.3 tok/s`** (**`25.82 ms/step`** min, med `26.03 ms`) | **Up to 78.4×** |

---

## 1. Unlock RTX 4090 Tensor Core / FP8 Throughput (Required)

Stock consumer RTX 4090 GPUs cap Tensor Core throughput at half rate. Unlock full-rate `sm_89` compute (~`654 TFLOPS` FP8 / `330 TFLOPS` BF16) with [**JustAResearcher/gpu-unlock-ada**](https://github.com/JustAResearcher/gpu-unlock-ada).

One-click install & GRUB setup (Linux, cold reboot required afterward):

```bash
bash scripts/unlock_4090_fp8.sh
# Cold power-off and power back on, then verify:
sglang-qwen4-check-env
```

---

## 2. Weights (ModelScope & HuggingFace)

| Model | ModelScope | HuggingFace | Notes |
|---|---|---|---|
| **Qwen4-35B-A3B-NVFP4** (Target, Recommended) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | `23.84 GB` VRAM, `B=32`, `2.29M` Pure-VRAM KV, fastest |
| **Qwen4-35B-A3B-FP8** (Target) | [Qwen/Qwen4-35B-A3B-FP8](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B-FP8) | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | `36.92 GB` VRAM, `B=10`, `665K` GPU / `2.66M` HiCache |
| **Qwen4-35B-A3B-Dflash2-FP8** (Draft, Recommended) | [yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) | [yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) | `534 MB`, shared by both NVFP4 & FP8 |
| **Qwen4-35B-A3B-Dflash2** (Original BF16 Draft) | [RadixArk/Qwen4-35B-A3B-Dflash2](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-Dflash2) | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | `790 MB` BF16 draft |

Download via ModelScope:

```bash
pip install -U modelscope
# Recommended NVFP4 target (or swap with Qwen/Qwen4-35B-A3B-FP8 for FP8)
modelscope download --model RadixArk/Qwen4-35B-A3B-NVFP4 --local_dir ./models/Qwen4-35B-A3B-NVFP4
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

# 2. Install latest FlashInfer (0.7.6.post1, pulls nvidia-cutlass-dsl>=4.8.0 & apache-tvm-ffi for FI-SM89-Opt)
#    Install either from our Release mirror or directly from PyPI (`pip install -U flashinfer-python==0.7.6.post1`):
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.4.0/flashinfer_python-0.7.6.post1-py3-none-any.whl

# 3. Install prebuilt sglang-qwen4-4090 v2.4.0 wheel (Python 3.12 + CUDA 13.0; bundles all 18 SM89 .so kernels + sm89_fi_gdn + auto-JIT fallback)
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.4.0/sglang_qwen4_4090_cu130-2.4.0-cp312-cp312-linux_x86_64.whl
```

### Option B: Install from Source

```bash
git clone https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090.git
cd sglang-Qwen4-35B-A3B-4090
pip install -U "flashinfer-python>=0.7.4"
pip install --no-build-isolation -e .
sglang-qwen4-build-ext --into-pkg-lib
```

Verify GPU unlock, `FI-SM89-Opt` (CuTe-DSL + FlashInfer), and all 18 SM89 CUDA extensions:

```bash
sglang-qwen4-check-env
```

---

## 4. Launch Server

Both `sglang-qwen4-4090` and `scripts/launch_server.sh` **auto-detect NVFP4 vs FP8** from `hf_quant_config.json` / model path and automatically enable all SM89 CUDA extensions, `FI-SM89-Opt`, and optimal concurrency/VRAM settings (override anytime with `--quant-mode nvfp4|fp8`).

### Mode Comparison: NVFP4 Pure-VRAM vs. FP8 HiCache vs. FP8 Lazy-Host UVA

| Dimension | **NVFP4: Pure-VRAM High-Conc (Recommended)** | **FP8: Memory HiCache (Default for FP8)** | **FP8: Lazy-Pinned Host UVA** |
|---|---|---|---|
| **Max Concurrency / Mamba Slots** | **`B=32`** / **`128`** GPU Mamba slots | `B=10` / `48` GPU + `145` RAM Mamba slots | `B=10` / `48` GPU (or `10` w/o Radix) |
| **Pure-VRAM GPU KV Capacity** | **`~2.14M` tokens** (`0.91`, or `1.65M` GPU + `4.13M` HiCache @ `0.85`) | `563,968` tokens (`3.02 GB` VRAM; `644K` w/ `LM_HEAD=0`) | `~550K–780K` GPU hot + `1.05M` UVA |
| **Total KV / Prefix Capacity** | **`~2.14M` Pure-VRAM** (add `--hicache-ratio 1.5` for `4.1M+`) | **`2.26M`** (`564K` GPU L1 + `1.69M` RAM L2) | **`~1.6M–1.8M`** (`1M` single-req / `10×105K` unshared) |
| **Prefill / Decode Speed** | **`25.9–27.7K`** prefill, **`9.67 ms`** B=1 (**`793`** high-spec), **`16.5–18.8 ms`** B=10 (`1,390` code / **`4,751`** high-spec), B=32 **`25.82 ms`** / **`9,640`** high-spec peak | **`25.5–27.3K`** prefill, **`11.55 ms`** B=1 (**`651`** high-spec), **`19.7 ms`** B=10 (**`3,934`** high-spec) | Hot at FP8 VRAM speed, cold UVA over PCIe; `0 B` boot RAM |

### Mode 1: `Qwen4-35B-A3B-NVFP4` — Pure-VRAM High-Concurrency (`B=32`, `2.29M` GPU KV)

```bash
# CLI (auto-detects NVFP4: B=32, 128 Mamba slots, 2.29M Pure-VRAM KV, SM89 kernels + FI-SM89-Opt)
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-NVFP4 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --host 0.0.0.0 --port 30000

# Or via script
MODEL_PATH=./models/Qwen4-35B-A3B-NVFP4 \
DRAFT_MODEL_PATH=./models/Qwen4-35B-A3B-Dflash2-FP8 \
PORT=30000 bash scripts/launch_server.sh
```

### Mode 2: `Qwen4-35B-A3B-FP8` — Native NVFP4 Radix Prefix Cache + Memory HiCache (`B=10`, `2.66M` L1+L2)

```bash
# CLI (auto-detects FP8: B=10, 48 GPU Mamba slots, 665K GPU / 2.66M HiCache, SM89 kernels + FI-SM89-Opt)
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --host 0.0.0.0 --port 30000

# Or via script
MODEL_PATH=./models/Qwen4-35B-A3B-FP8 \
DRAFT_MODEL_PATH=./models/Qwen4-35B-A3B-Dflash2-FP8 \
PORT=30000 bash scripts/launch_server.sh
```

### Mode 3: `Qwen4-35B-A3B-FP8` — Lazy-Pinned Host UVA Dual-Tier KV (`1M` Single-Request / `10×105K` Unshared)

```bash
# CLI — with GPU Radix Prefix Cache (~610K GPU hot + 1.05M UVA = ~1.66M active KV)
SGLANG_QSA_LAZY_HOST_KV=1 sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --hicache-ratio 0 --max-mamba-cache-size 48 \
  --host 0.0.0.0 --port 30000

# CLI — max GPU hot KV without Radix Cache (~816K GPU hot + 1.05M UVA = ~1.86M active KV)
SGLANG_QSA_LAZY_HOST_KV=1 sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --hicache-ratio 0 --disable-radix-cache --max-mamba-cache-size 10 \
  --host 0.0.0.0 --port 30000
```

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

Apache License 2.0 (see [LICENSE](LICENSE)). Forked from [sgl-project/sglang](https://github.com/sgl-project/sglang) (Apache-2.0).
