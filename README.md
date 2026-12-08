# sglang-Qwen4-35B-A3B-4090

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/yhfgyyf/sglang-Qwen4-35B-A3B-4090)](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)
[![ModelScope DFlash2-FP8](https://img.shields.io/badge/ModelScope-DFlash2--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**English** | **[中文](README_zh.md)**

Extreme-performance fork of [**SGLang**](https://github.com/sgl-project/sglang) (day-0 Qwen4 commit `b69214f35`) built for serving **`Qwen4-35B-A3B-NVFP4`** and **`Qwen4-35B-A3B-FP8`** (text + native BF16 multimodal vision, **100% lossless target weights & native BF16 target `lm_head`**) on a **single RTX 4090 48GB (`sm_89`)** with full 256-expert GPU residency, 18 custom zero-spill SM89 CUDA extensions (including **`v2.3.0` Roofline optimizations**: single-call C++ `S=2048` L2-sliced HyperConnection fusion, zero-copy strided GDN Conv1d+QKV Split, NVFP4 & FP8 MoE Shared-Expert Gate+Epilogue fusion, Tensor-Core ReplaySSM Commit + Dual Conv Scatter, L2-pinned NVFP4 MoE slab reduction, 1-pass BF16 Softcap-ArgMax/Top-K, and **Target-lossless Draft-only FP8 `lm_head`**), **`FI-SM89-Opt`** FlashInfer SM89 GDN kernels, **DFlash2-FP8** speculative decoding, and native **NVFP4 + QSA + Mamba Unified Radix Prefix Cache & Memory HiCache**.

---

## Measured Performance (Single RTX 4090 48GB, `v2.3.0` + Draft-Only FP8 `lm_head`)

> Target model weights and target `lm_head` stay **100% native BF16 / checkpoint-native** (`SGLANG_QWEN4_FP8_LM_HEAD=draft` by default caches a `0.49 GB` Per-Channel MSE FP8 copy solely for the DFlash2 draft head, saving `0.48–0.54 ms/step` with `-0.48 pp` draft hit-rate delta across 14.1K tokens; set `SGLANG_QWEN4_FP8_LM_HEAD=0` to revert draft to BF16).

| Workload | Baseline SGLang (FP8) | **This Repo — FP8 (`v2.3.0`)** | **This Repo — NVFP4 (`v2.3.0`)** | Speedup vs Baseline |
|---|---:|---:|---:|---:|
| **Target + Draft VRAM** | `37.8 GB` (paged) | `37.38 + 0.90 GB` (full GPU, incl. `0.49 GB` draft FP8 head) | **`24.31 + 0.90 GB`** (`-13.07 GB`, full GPU) | **Zero swap** |
| **GPU VRAM KV / Concurrency** | `1.05M` (expert swap) | `563,968` GPU (`2.26M` HiCache 3×) / `B=10` *(or `644K` @ `LM_HEAD=0`)* | **`~2.14M` Pure-VRAM** (`0.91`) / `1.65M` GPU + `4.13M` HiCache (`0.85`) / **`B=32`** | **Up to 3.8× KV / 3.2× conc** |
| **Cold Prefill (25K–80.1K)** | `1,950 tok/s` | **`25,875 – 28,053 tok/s`** (`25,999` @ 80.1K, `26,620` @ 37K, `25,992` @ 61.5K, `25,875` @ 25.1K, `24,495` B=4×6K, **`28,053`** B=10×6.2K) | **`26,134 – 28,079 tok/s`** (`26,439` @ 37K, `26,398` @ 25.1K, `26,134` @ 61.5K, `24,887` B=4×6K, **`28,079`** B=10×6.2K) | **13.3–14.4×** |
| **Prefix Cache TTFT** (37K / 434K) | `~24.8 s` (48.5K cold) | **`67.8–83.0 ms`** B=1 / **`210 ms`** B=10; **`212.9 ms`** (434K) | **`61.2–71.0 ms`** B=1 / **`122.4 ms`** B=10 (37K) | **36–113× vs cold** |
| **Single-Conc Decode (`B=1`, Standard)** | `33.5 tok/s` | Math **`477.0`**, CN+Code **`402.6`**, EN **`223.0`** (**`12.5 ms/step`**) | Math **`586.6`**, CN+Code **`569.2`**, EN **`244.3`** (**`10.4–10.6 ms/step`**) | **7.3–17.5×** |
| **Single-Conc Decode (`B=1`, High-Spec 90–95%)** | `33.5 tok/s` | Med **`611.0`** / Peak **`616.4 tok/s`** (`12.5 ms/step`, `7.28/8` acc) | Med **`734.7`** / Peak **`749.9 tok/s`** (`737.1` client peak, **`10.0–10.6 ms/step`**, `7.66/8` acc) | **18.4–22.4×** |
| **10-Conc Decode (`B=10`, Unshared EN/Code)** | `~123 tok/s` | **`20.4–24.1 ms/step`** (Coding **`937.5`** wall / `110.3/req`) | **`16.3–18.8 ms/step`** (EN **`1,206`**, Coding **`1,269.8`** wall / **`145.2/req`**) | **7.6–10.3×** |
| **10-Conc Decode (`B=10`, High-Spec 96–97%)** | `~123 tok/s` | Pure Dec **`3,651`** / Peak **`3,792.4 tok/s`** (`20.4 ms/step` min, Wall **`2,879–2,978`**) | Pure Dec **`4,417`** / Peak **`4,801.9 tok/s`** (**`16.29 ms/step` min**, Wall **`3,343–3,561`**) | **Up to 39.0×** |
| **High-Conc Decode (`B=24 / B=32`, Unshared)** | OOM / swap | VRAM cap `B=10` | `B=24`: Coding **`2,347.2`** (`114.2/req`, `2,148` EN); `B=32`: Coding **`2,813.8`** (`101.0/req`, **`26.9 ms/step` min**, peak **`3,089.5`**) | **Up to 25.1×** |
| **High-Conc Decode (`B=24 / B=32`, High-Spec 96–97%)** | OOM / swap | VRAM cap `B=10` | `B=24`: Pure Dec **`6,903`** / Peak **`8,068.5 tok/s`** (**`22.9 ms/step` min**, Wall **`6,657`**); `B=32`: Pure Dec **`7,968`** / Peak **`9,435.4 tok/s`** (`9,343` shared / `9,435` unique, **`26.4 ms/step` min**, Wall **`7,637`**) | **Up to 76.7×** |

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
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.3.0/flashinfer_python-0.7.6.post1-py3-none-any.whl

# 3. Install prebuilt sglang-qwen4-4090 v2.3.0 wheel (Python 3.12 + CUDA 13.0; bundles all 18 SM89 .so kernels + sm89_fi_gdn + auto-JIT fallback)
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.3.0/sglang_qwen4_4090_cu130-2.3.0-cp312-cp312-linux_x86_64.whl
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
| **Prefill / Decode Speed** | **`26.1–28.1K`** prefill, **`10.4 ms`** B=1 (**`750`** high-spec), **`16.3–18.8 ms`** B=10 (**`4,802`** high-spec), B=32 **`2,814`** code / **`9,435`** high-spec peak | **`25.9–28.1K`** prefill, **`12.5 ms`** B=1 (**`616`** high-spec), **`20.4–24.1 ms`** B=10 (**`3,792`** high-spec) | Hot at FP8 VRAM speed, cold UVA over PCIe; `0 B` boot RAM |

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
