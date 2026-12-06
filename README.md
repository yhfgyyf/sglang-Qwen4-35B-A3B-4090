# sglang-Qwen4-35B-A3B-4090

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/yhfgyyf/sglang-Qwen4-35B-A3B-4090)](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)
[![ModelScope DFlash2-FP8](https://img.shields.io/badge/ModelScope-DFlash2--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**English** | **[中文](README_zh.md)**

Extreme-performance fork of [**SGLang**](https://github.com/sgl-project/sglang) (day-0 Qwen4 commit `b69214f35`) built for serving **`Qwen4-35B-A3B-NVFP4`** and **`Qwen4-35B-A3B-FP8`** (text + native BF16 multimodal vision, **zero online target-weight quantization**) on a **single RTX 4090 48GB (`sm_89`)** with full 256-expert GPU residency, 18 custom zero-spill SM89 CUDA extensions (including L2-pinned NVFP4 MoE slab reduction, Zero-SMEM-H0 ReplaySSM v8 + lazy circular folding, 1-pass BF16 Softcap-ArgMax/Top-K, and single-barrier HC Mix v7), **`FI-SM89-Opt`** FlashInfer SM89 GDN kernels, **DFlash2-FP8** speculative decoding, and native **NVFP4 + QSA + Mamba Unified Radix Prefix Cache & Memory HiCache (`2.23M` Pure-VRAM GDDR6X KV on NVFP4 / `644K` GPU & `2.57M` L1+L2 on FP8)**.

---

## Measured Performance (Single RTX 4090 48GB, Native Checkpoint Weights)

| Workload | Baseline SGLang (FP8) | **This Repo — FP8 (Latest `main`)** | **This Repo — NVFP4 (Latest `main`)** | Speedup vs Baseline |
|---|---:|---:|---:|---:|
| **Target + Draft VRAM** | `37.8 GB` (paged) | `36.92 + 0.88 GB` (full GPU) | **`23.84 + 0.88 GB`** (`-13.08 GB`) | **Zero swap** |
| **Pure-VRAM KV / Concurrency** | `1.05M` (expert swap) | `643,648` GPU (`2.57M` HiCache) / `B=10` | **`2,227,072` Pure-VRAM** / **`B=32`** (`128` Mamba, `L=32` ring) | **3.46× GPU VRAM KV / 3.2× conc** |
| **Cold Prefill (25K–80.1K)** | `1,950 tok/s` | **`23,646 – 25,202 tok/s`** (`23,803` @ 80.1K, `24,355` @ 37K, `23,709` @ 61.5K, `22,512` B=4×6K) | **`23,722 – 25,332 tok/s`** (`23,858` @ 80.1K, `23,938` @ 37K, `23,722` @ 61.5K, `22,643` B=4×6K, **`25,332`** B=10×6.2K) | **12.2–13.0×** |
| **Prefix Cache TTFT** (37K / 48.5K / 434K) | `~24.8 s` (48.5K cold) | **`47.5–76.9 ms`** L1 / **`70.1 ms`** L2; **`212.9 ms`** (434K) | **`56.7 ms`** B=1 / **`135.8 ms`** B=10 (37K, up to `2.23M` Pure-VRAM) | **36–113× vs cold** |
| **Single-Conc Decode (`B=1`, Standard)** | `33.5 tok/s` | Math **`489.3`**, CN+Code **`409.0`**, EN **`205.8`** (**`12.5 ms/step`**) | Math **`556–601.6`**, CN+Code **`466.6`**, EN **`249.0`** (**`10.7–11.2 ms/step`**) | **7.4–18.0×** |
| **Single-Conc Decode (`B=1`, High-Spec 96%+)** | `33.5 tok/s` | Med **`590.8`** / Peak **`601.0 tok/s`** (`12.5–13.0 ms/step`) | Med **`688.9`** / Peak **`694.6 tok/s`** (`693.9` client peak, `11.2 ms/step`) | **17.9–20.7×** |
| **10-Conc Decode (`B=10`, Unshared EN/Code)** | `~123 tok/s` | **`24.2–25.1 ms/step`** (EN **`930.2`**, Coding **`993.1`** wall / **`1,145.2` peak**) | **`17.9–19.4 ms/step`** (EN **`1,157`**, Coding **`1,294.8`** wall / **`1,366.6` peak**) | **8.1–11.1×** |
| **10-Conc Decode (`B=10`, High-Spec 96–97%)** | `~123 tok/s` | Pure Dec **`3,494`** / Peak **`3,747.4 tok/s`** (Wall `2,779`) | Pure Dec **`4,148`** / Peak **`4,315.6 tok/s`** (`17.87 ms/step`, Wall `3,068–3,387`) | **Up to 35.1×** |
| **High-Conc Decode (`B=24 / B=32`, Unshared)** | OOM / swap | VRAM cap `B=10` | `B=24`: Coding **`2,338.7`** (`2,149` EN, **`24.5 ms/step`**); `B=32`: Coding **`2,732.1`** (`2,577` EN, **`27.8–28.2 ms/step`**, peak **`2,995.9`**) | **Up to 24.4×** |
| **High-Conc Decode (`B=24 / B=32`, High-Spec 96–98%)** | OOM / swap | VRAM cap `B=10` | `B=24`: Pure Dec **`6,482`** / Peak **`7,677.8 tok/s`** (`24.1 ms/step`, Wall `6,192`); `B=32`: Pure Dec **`7,554`** / Peak **`9,266.9 tok/s`** (`8,707` shared / `9,048–9,267` unique, **`27.0–28.3 ms/step`**, Wall `7,157`) | **Up to 75.3×** |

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
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.1.0/flashinfer_python-0.7.6.post1-py3-none-any.whl

# 3. Install prebuilt sglang-qwen4-4090 v2.1.0 wheel (Python 3.12 + CUDA 13.0; bundles all 17 SM89 .so kernels + sm89_fi_gdn + auto-JIT fallback)
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.1.0/sglang_qwen4_4090_cu130-2.1.0-cp312-cp312-linux_x86_64.whl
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
| **Pure-VRAM GPU KV Capacity** | **`2,227,072` tokens** (`12.0 GB` GDDR6X VRAM!) | `643,648` tokens (`3.46 GB` VRAM) | `~610K–816K` GPU hot + `1.05M` UVA |
| **Total KV / Prefix Capacity** | **`2.23M` Pure-VRAM** (add `--hicache-ratio 2.0` for `~6.7M`) | **`2.57M`** (`644K` GPU L1 + `1.93M` RAM L2) | **`~1.66M–1.86M`** (`1M` single-req / `10×105K` unshared) |
| **Prefill / Decode Speed** | **`23.7–25.3K`** prefill, **`11.2 ms`** B=1 (**`695`** high-spec), **`17.9–19.4 ms`** B=10 (**`4,316`** high-spec), B=32 **`2,732`** code / **`9,267`** high-spec peak | **`23.6–25.2K`** prefill, **`12.5 ms`** B=1 (**`601`** high-spec), **`24.2–25.1 ms`** B=10 (**`1,145`** code / **`3,747`** high-spec) | Hot at FP8 VRAM speed, cold UVA over PCIe; `0 B` boot RAM |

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
