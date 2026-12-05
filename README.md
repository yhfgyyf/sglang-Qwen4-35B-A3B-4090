# sglang-Qwen4-35B-A3B-4090

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/yhfgyyf/sglang-Qwen4-35B-A3B-4090)](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)
[![ModelScope DFlash2-FP8](https://img.shields.io/badge/ModelScope-DFlash2--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**English** | **[中文](README_zh.md)**

Extreme-performance fork of [**SGLang**](https://github.com/sgl-project/sglang) (day-0 Qwen4 commit `b69214f35`) built for serving **`Qwen4-35B-A3B-NVFP4`** and **`Qwen4-35B-A3B-FP8`** (text + native BF16 multimodal vision, **zero online target-weight quantization**) on a **single RTX 4090 48GB (`sm_89`)** with full 256-expert GPU residency, **12 zero-spill custom SM89 CUDA extensions** (including native W4A8 Wide-N NVFP4 MoE), **`FI-SM89-Opt`** FlashInfer SM89 CuTe-DSL Qwen4 GDN kernels, **DFlash2-FP8** speculative decoding, **ReplaySSM**, and native **NVFP4 + QSA + Mamba Unified Radix Prefix Cache & Memory HiCache (`2.29M` Pure-HBM KV on NVFP4 / `665K` GPU & `2.66M` L1+L2 on FP8)**.

---

## Measured Performance (Single RTX 4090 48GB, Native Checkpoint Weights)

| Workload | Baseline SGLang (FP8) | **This Repo — FP8 (`v2.0.0`)** | **This Repo — NVFP4 (`v2.0.0`)** | Speedup vs Baseline |
|---|---:|---:|---:|---:|
| **Target + Draft VRAM** | `37.8 GB` (paged) | `36.92 + 0.88 GB` (full GPU) | **`23.84 + 0.88 GB`** (`-13.08 GB`) | **Zero swap** |
| **Pure-HBM KV / Concurrency** | `1.05M` (expert swap) | `665,088` GPU (`2.66M` HiCache) / `B=10` | **`2,291,456` Pure-HBM** / **`B=32`** (`128` Mamba) | **3.45× HBM KV / 3.2× conc** |
| **Cold Prefill (25K–61K)** | `1,950 tok/s` | **`20,784 – 20,982 tok/s`** (`20,501` B=4×6K) | **`21,162 – 22,083 tok/s`** (`21,484` B=4×6K) | **10.7–11.3×** |
| **Prefix Cache TTFT** (48.5K / 434K) | `~24.8 s` (48.5K cold) | **`47.5 ms`** L1 / **`70.1 ms`** L2; **`212.9 ms`** (434K) | **L1 Pure-HBM up to 2.29M** | **36–113× vs cold** |
| **Single-Conc Decode (`B=1`)** | `33.5 tok/s` | Up to **`530.4 tok/s`** (`12.5–13.3 ms/step`; Math `427.5`, EN `189–234`) | Up to **`561.3 tok/s`** (**`11.0–11.2 ms/step`**; CN+Code `439`, EN `215–238`) | **6.4–16.8×** |
| **10-Conc Decode (`B=10`)** | `~123 tok/s` | **`26.1 ms/step`** (`903–969` unshared EN/Code; up to **`2,462.5`** shared) | **`20.3 ms/step`** (`1,114–1,256` unshared EN/Code, **`1.28×`** faster/step) | **Up to 20×** |
| **High-Conc Decode (`B=24 / B=32`)** | OOM / swap | VRAM cap `B=10` | **`1,975–2,372 tok/s`** EN / **`2,561 tok/s`** wall (**`2,995.9 tok/s` peak**, `30.9 ms/step`) | **Up to 24.4×** |

Key optimizations:
- **Native SM89 NVFP4 MoE (`sm89_qwen4_nvfp4_moe.cu`)**: zero extra VRAM dequant (`16.88 GiB` MoE weights), `w4a8_8w_bn256` Wide-N fused Gate+Up+`SiLU*Mul` prefill (`223.1 TFLOPS` E2E, `1.88×` vs Marlin), LOP3 4-nibble unpack, streaming `st.global.cs.v4` epilogue, and split-K `split=4` decode.
- **`FI-SM89-Opt` FlashInfer SM89 Qwen4 GDN (`sm89_fi_gdn` + `FI_BF16_DEC`)**: self-contained CuTe-DSL SM89 GDN chunked prefill using hardware named barriers (`bar.arrive`/`sync`), GQA-2 fused `Precompute32`, adaptive `V32`/`V64` tiling, fused in-SMEM QK L2-norm, `TVMFFI` zero-overhead dispatch, and zero GPU→CPU sync plan cache; plus FlashInfer `gdn_decode_bf16_state` for non-ReplaySSM decode and FlashQLA v3 fallback.
- **Nsight-Guided Shared SM89 Kernels (active on BOTH NVFP4 & FP8, 0% online target-weight quantization)**: `P8-BF16-LT` `256×128` cuBLASLt with `M>=256` CTA-saturation gate, `P2-QSA` `BQ=4` Multi-Q Union + 5-op `prmt.b32` NVFP4 dequant, `P3-HC` Zero-BC `ldmatrix.x4` HC Mix v2, `P6-Decode` 4-stage BF16 TC + fused `GateUp+SiLU*Mul`, `P7-QSA` NVFP4 TC Split-KV Decode, `P6-DFlash` Split-KV BF16 + `DFlashDraftKVRing`, zero-spill FP32-accum FP8 `moe_decode_v5` (`93.9%` DRAM), `--enable-linear-replayssm-spec`, full Decode/Verify/Draft CUDA Graphs, and native NVFP4 + QSA + Mamba Unified Radix Prefix Cache & HiCache.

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
| **Qwen4-35B-A3B-NVFP4** (Target, Recommended) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | `23.84 GB` VRAM, `B=32`, `2.29M` Pure-HBM KV, fastest |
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
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.0.0/flashinfer_python-0.7.6.post1-py3-none-any.whl

# 3. Install prebuilt sglang-qwen4-4090 wheel (Python 3.12 + CUDA 13.0; bundles all 12 SM89 .so kernels + sm89_fi_gdn + auto-JIT fallback)
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.0.0/sglang_qwen4_4090_cu130-2.0.0-cp312-cp312-linux_x86_64.whl
```

### Option B: Install from Source

```bash
git clone https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090.git
cd sglang-Qwen4-35B-A3B-4090
pip install -U "flashinfer-python>=0.7.4"
pip install --no-build-isolation -e .
sglang-qwen4-build-ext --into-pkg-lib
```

Verify GPU unlock, `FI-SM89-Opt` (CuTe-DSL + FlashInfer), and all 12 SM89 CUDA extensions:

```bash
sglang-qwen4-check-env
```

---

## 4. Launch Server

Both `sglang-qwen4-4090` and `scripts/launch_server.sh` **auto-detect NVFP4 vs FP8** from `hf_quant_config.json` / model path and automatically enable `SGLANG_QWEN4_SM89_FI_GDN=1`, `ReplaySSM`, `expandable_segments:True`, and optimal concurrency/VRAM settings (override anytime with `--quant-mode nvfp4|fp8`).

### Mode Comparison: NVFP4 Pure-HBM vs. FP8 HiCache vs. FP8 Lazy-Host UVA

| Dimension | **NVFP4: Pure-HBM High-Conc (Recommended)** | **FP8: Memory HiCache (Default for FP8)** | **FP8: Lazy-Pinned Host UVA** |
|---|---|---|---|
| **Max Concurrency / Mamba Slots** | **`B=32`** / **`128`** GPU Mamba slots | `B=10` / `48` GPU + `145` RAM Mamba slots | `B=10` / `48` GPU (or `10` w/o Radix) |
| **Pure-HBM GPU KV Capacity** | **`2,291,456` tokens** (`12.30 GB` HBM!) | `665,088` tokens (`3.56 GB` HBM) | `~610K–816K` GPU hot + `1.05M` UVA |
| **Total KV / Prefix Capacity** | **`2.29M` Pure-HBM** (add `--hicache-ratio 2.0` for `~6.8M`) | **`2.66M`** (`665K` GPU L1 + `2.00M` RAM L2) | **`~1.66M–1.86M`** (`1M` single-req / `10×105K` unshared) |
| **Prefill / Decode Speed** | **`22.0K`** prefill, **`11.0 ms`** B=1, **`20.3 ms`** B=10, **`2,996 tok/s`** B=32 peak | **`21.0K`** prefill, **`13.0 ms`** B=1, **`26.1 ms`** B=10, **`2,462 tok/s`** B=10 shared | Hot at FP8 HBM speed, cold UVA over PCIe; `0 B` boot RAM |

### Mode 1: `Qwen4-35B-A3B-NVFP4` — Pure-HBM High-Concurrency (`B=32`, `2.29M` GPU KV)

```bash
# CLI (auto-detects NVFP4: sets NVFP4 MoE + FI-SM89-Opt + B=32 + 128 Mamba + 2.29M Pure-HBM KV)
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
# CLI (auto-detects FP8: sets FP8 MoE v5 + FI-SM89-Opt + B=10 + ReplaySSM + mem=0.93 + HiCache 3.0)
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
