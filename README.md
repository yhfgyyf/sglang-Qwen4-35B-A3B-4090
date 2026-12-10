# sglang-Qwen4-35B-A3B-4090

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/yhfgyyf/sglang-Qwen4-35B-A3B-4090)](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases)
[![HuggingFace DMTP-FP8](https://img.shields.io/badge/HuggingFace-DMTP--FP8-orange.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8)
[![ModelScope DMTP-FP8](https://img.shields.io/badge/ModelScope-DMTP--FP8-indigo.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)
[![ModelScope DFlash2-FP8](https://img.shields.io/badge/ModelScope-DFlash2--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**English** | **[中文](README_zh.md)**

Extreme-performance fork of [**SGLang**](https://github.com/sgl-project/sglang) (day-0 Qwen4 commit `b69214f35`) built for serving **`Qwen4-35B-A3B-NVFP4`** and **`Qwen4-35B-A3B-FP8`** (text + native BF16 multimodal vision, **100% lossless target weights & 100% Bit-Exact greedy target `lm_head`**) on a **single RTX 4090 48GB (`sm_89`)** with full 256-expert GPU residency, **19 custom zero-spill SM89 CUDA extensions** + **`FI-SM89-Opt`** CuTe-DSL GDN kernels, and **dual speculative decoding support (auto-detected)**:

- **New in `v2.5.0` — DMTP-FP8 (`D-MTP` = Native QSA MTP + Parallel DFlash2 Draft, Recommended)**: Combines Qwen4's native MTP first-token predictor with parallel DFlash2 continuation drafting, accelerated by **DMTP-1..7 SM89 extreme kernels** (Last-Token QSA MTP Graph, W4A8 IMMA + BF16 Rerank Draft `lm_head`, Sparse Target Verification, GQA-8 Split-KV Direct `req_to_token` Attention, Fused Draft QKVG/SwiGLU, and **Hybrid SWA Ring + 1-Layer Full KV** eliminating `~6 GB` of DMTP VRAM waste for **`1.46M` NVFP4 / `345K` FP8 GPU KV**). Delivers **+0.55 to +0.70 higher average acceptance length** (`+17% to +25%`) on real-world daily/coding/long-context tasks (**+9% to +18% end-to-end daily decode speedup, up to +49% on single prompts; +13% to +17% concurrent `B=8` peak**) while beating `v2.4.0` high-hit peak throughput (**`11,100 tok/s` NVFP4 `B=32`**, **`4,535 tok/s` FP8 `B=10`**).
- **Full Backward Compatibility — DFlash2-FP8 (`v2.4.0` / `v2.5.0`)**: Legacy `Qwen4-35B-A3B-Dflash2-FP8` remains 100% supported (and even faster on `v2.5.0`: up to **`836.7 tok/s` B=1**, **`5,084.6 tok/s` B=10**, **`11,088.7 tok/s` B=32** peak with **`~2.14M` Pure-VRAM KV** on NVFP4 and zero MTP weight requirement).

---

## Measured Performance (Single RTX 4090 48GB, `v2.5.0`)

> Target model weights remain **100% checkpoint-native** and Target greedy `lm_head` (`temperature=0`) uses **Exact Cauchy-Schwarz INT8 Screening + Exact BF16 Top-K Verification** (**100.000% Bit-Exact** with native BF16; automatic exact BF16 fallback for non-greedy / `return_logprob` / grammar). Both DMTP and DFlash2 modes pass **Multimodal Vision**, **Non-greedy `logprobs`**, and **3/3 Needle-in-a-Haystack (`43K / 86K / 172K`)**.

### 1. Real-World Daily Conversation & Ultra-Long Multi-Turn (11 Production Prompts, Short → `245K`)

| Workload (Real Daily Prompts, `max_tokens=256`) | **FP8 — DFlash2 (`v2.4.0`)** | **FP8 — DMTP (`v2.5.0`)** | **NVFP4 — DFlash2 (`v2.4.0`)** | **NVFP4 — DMTP (`v2.5.0`)** | DMTP Gain |
|---|---:|---:|---:|---:|---:|
| **Daily `B=1` Greedy (`temp=0.0`, 11 prompts)** | `al=2.87` / `235.8 tok/s` | **`al=3.35`** / **`257.3 tok/s`** | `al=2.80` / `277.2 tok/s` | **`al=3.38`** / **`311.6 tok/s`** | **+9.1% FP8 / +12.4% NVFP4** (`+0.48–0.59 al`) |
| **Daily `B=1` Sampling (`temp=1.0`, 11 prompts)** | `al=2.74` / `212.3 tok/s` | **`al=3.43`** (`3.56` 8-p) / **`245.0 tok/s`** | `al=2.70` / `245.2 tok/s` | **`al=3.24`** / **`288.7 tok/s`** | **+15.4% FP8 / +17.7% NVFP4** (`+0.55–0.69 al`) |
| **Ultra-Long Multi-Turn (`232K–245K`, `temp=0`)** | `~255 tok/s` | **`250.8 – 274.6 tok/s`** (`240K` hit **`87.7 ms`**) | `310.6 – 341.4 tok/s` (`al=3.02–3.55`) | **`315.3 – 373.3 tok/s`** (`al=3.85–4.12`) | **avg +6% (up to +15.5% NVFP4)** |
| **Concurrent Daily Mix (`B=8`, `temp=1.0`)** | srv avg `456.7` / pk `645.4` (`al=2.50`) | **`549.1`** wall / srv avg **`561.2`** / pk **`752.4`** (`al=2.82`) | `701.9` wall / srv avg `744.1` / pk `948.2` (`al=2.55`) | **`785.5`** wall / srv avg **`906.0`** / pk **`1,072.5`** (`al=3.16`) | **+16.6% FP8 pk / +11.9% NVFP4 wall (+21.8% srv avg)** |

### 2. Full `v2.4.0` Benchmark Matrix: Capacity, Prefill, Standard & High-Hit Decode

| Workload | Baseline SGLang (FP8) | **FP8 — DFlash2 (`v2.4.0`)** | **FP8 — DMTP (`v2.5.0`)** | **NVFP4 — DFlash2 (`v2.5.0`)** | **NVFP4 — DMTP (`v2.5.0`)** |
|---|---:|---:|---:|---:|---:|
| **Target + Draft (+ MTP) VRAM** | `37.8 GB` (swap) | `37.38 + 0.90 GB` | `37.67 + 0.54 + 0.76 GB` | `24.60 + 0.92 GB` | **`24.60 + 0.54 + 1.52 GB`** |
| **GPU VRAM KV / HiCache / Max Conc** | `1.05M` (swap) | `554K` GPU (`2.22M` 3×) / `B=10` | **`345,216` GPU** (`1.38M` 3×, `3.20×` pre-fix) / `B=10` | **`~2.14M`** (`0.91`) / `1.60M` (`0.85`) / **`B=32`** | **`1,464,640` GPU** (`0.89`, `2.82×` pre-fix; `3.66M` 1.5×) / **`B=32`** |
| **Cold Prefill (`37K–117.7K` fresh)** | `1,950 tok/s` | `25,486 – 27,319 tok/s` | **`24,766 – 25,562 tok/s`** (`23.6K` B=4×6K) | `25,879 – 27,701 tok/s` | **`25,467 – 26,290 tok/s`** (`24.2K` B=4×6K) |
| **Prefix Cache TTFT (`54.7K–68.4K`)** | `~24.8 s` (cold) | `73.8 ms` B=1 / `159.0 ms` B=10 | **`100.4 ms`** B=1 / **`162.9 ms`** B=10 | `71.9 ms` B=1 / `145.7 ms` B=10 | **`87.8 ms`** B=1 / **`145.4 ms`** B=10 |
| **Standard `B=1` (Math / CN+Code)** | `33.5 tok/s` | `502.6` / `257.7 tok/s` | `421.3` / **`293.6 tok/s`** (`+13.9%` CN+Code) | `584–642` / `361.8 tok/s` | `475.6` / **`415.0 tok/s`** (`+14.7%` CN+Code) |
| **High-Hit `B=1` (`al≈7.90–7.98`)** | `33.5 tok/s` | `651.4` peak | `629.3` wall / **`674.2` peak** (`+3.5%`) | `762.0` wall / **`836.7` peak** | `731.9` wall (`10.86 ms/step`) |
| **Unshared Coding `B=10`** | `~123 tok/s` | `951.3` wall (`107.9/req`) | **`952.7`** wall (**`109.4/req`**) | `1,389.6` wall (`157.2/req`) | `1,207.4` wall (`142.5/req`) |
| **High-Hit `B=10` (`al≈7.97–7.98`)** | `~123 tok/s` | `3,933.7` peak | **`4,050.7`** wall / **`4,535.2` peak** (`+15.3%`) | `4,441.1` wall / **`5,084.6` peak** | **`4,373.3`** wall (`18.24 ms/step`) |
| **Unshared Coding `B=24 / B=32`** | OOM / swap | VRAM cap `B=10` | VRAM cap `B=10` | `2,411` / `2,730` wall | `2,253` / `2,544` wall |
| **High-Hit `B=24 / B=32` (`al≈7.98`)** | OOM / swap | VRAM cap `B=10` | VRAM cap `B=10` | `B=32`: `9,615` wall / **`11,089` peak** | **`B=24`: `8,555` wall (`22.4 ms`) / `B=32`: `9,800` wall / `11,100` peak** |
| **Vision + Non-Greedy Logprob + NIH** | — | PASS | **PASS (NIH 3/3)** | **PASS** | **PASS (NIH 3/3)** |

---

## 1. Unlock RTX 4090 Tensor Core / FP8 Throughput (Required)

Stock consumer RTX 4090 GPUs cap Tensor Core throughput at half rate. Unlock full-rate `sm_89` compute (~`654 TFLOPS` FP8 / `330 TFLOPS` BF16) with [**JustAResearcher/gpu-unlock-ada**](https://github.com/JustAResearcher/gpu-unlock-ada).

```bash
bash scripts/unlock_4090_fp8.sh
# Cold power-off and power back on, then verify:
sglang-qwen4-check-env
```

---

## 2. Weights (ModelScope & HuggingFace)

> **Note for DMTP**: Ensure your `Qwen4-35B-A3B-NVFP4` or `Qwen4-35B-A3B-FP8` target checkpoint includes the updated native MTP weights (`mtp.*` tensors). Legacy `DFlash2-FP8` works with or without target MTP weights.

| Model | ModelScope | HuggingFace | Notes |
|---|---|---|---|
| **Qwen4-35B-A3B-NVFP4** (Target, Recommended) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://modelscope.cn/models/RadixArk/Qwen4-35B-A3B-NVFP4) | [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | `24.6 GB` VRAM, `B=32`, up to `1.46M` (DMTP) / `2.14M` (DFlash2) GPU KV |
| **Qwen4-35B-A3B-FP8** (Target) | [Qwen/Qwen4-35B-A3B-FP8](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B-FP8) | [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | `37.7 GB` VRAM, `B=10`, `345K–554K` GPU / `1.38M–2.22M` HiCache |
| **Qwen4-35B-A3B-DMTP-FP8** (Draft, **Recommended**) | [yhfgyyf/Qwen4-35B-A3B-DMTP-FP8](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8) | [yhfgyyf/Qwen4-35B-A3B-DMTP-FP8](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8) | `520 MB`, Per-Channel MSE FP8, best daily hit rate (**+9–18%** daily decode) |
| **Qwen4-35B-A3B-dmtp** (Original BF16 DMTP) | [piggyshen/Qwen4_35B_A3B_dmtp](https://modelscope.cn/models/piggyshen/Qwen4_35B_A3B_dmtp) | [Piggy12/Qwen4-35B-A3B-dmtp](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) | `685 MB` BF16 DMTP draft |
| **Qwen4-35B-A3B-Dflash2-FP8** (Legacy Draft) | [yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) | [yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8) | `534 MB`, max pure-VRAM KV (`~2.14M` NVFP4), no target MTP needed |

Download via ModelScope:

```bash
pip install -U modelscope
# Recommended NVFP4 target (or swap with Qwen/Qwen4-35B-A3B-FP8 for FP8)
modelscope download --model RadixArk/Qwen4-35B-A3B-NVFP4 --local_dir ./models/Qwen4-35B-A3B-NVFP4

# Recommended DMTP-FP8 draft (best real-world daily/coding/long-context speed)
modelscope download --model yhfgyyf/Qwen4-35B-A3B-DMTP-FP8 --local_dir ./models/Qwen4-35B-A3B-DMTP-FP8

# Optional: legacy DFlash2-FP8 draft (max pure-VRAM KV)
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

# 2. Install FlashInfer 0.7.6.post1 (pulls nvidia-cutlass-dsl>=4.8.0 & apache-tvm-ffi for FI-SM89-Opt)
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.5.0/flashinfer_python-0.7.6.post1-py3-none-any.whl

# 3. Install prebuilt sglang-qwen4-4090 v2.5.0 wheel (Python 3.12 + CUDA 13.0; bundles all 19 SM89 .so kernels + auto-JIT fallback)
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.5.0/sglang_qwen4_4090_cu130-2.5.0-cp312-cp312-linux_x86_64.whl
```

### Option B: Install from Source

```bash
git clone https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090.git
cd sglang-Qwen4-35B-A3B-4090
pip install -U "flashinfer-python>=0.7.4"
pip install --no-build-isolation -e .
sglang-qwen4-build-ext --into-pkg-lib
```

Verify GPU unlock, `FI-SM89-Opt`, and all **19 SM89 CUDA extensions**:

```bash
sglang-qwen4-check-env
```

---

## 4. Launch Server (DMTP & DFlash2 Auto-Detected)

Both `sglang-qwen4-4090` and `scripts/launch_server.sh` **automatically detect**:
1. **Target precision (`NVFP4` vs `FP8`)** from `hf_quant_config.json` / model path (`--quant-mode nvfp4|fp8`), and
2. **Speculative decoding mode (`DMTP` vs `DFlash2`)** from the draft checkpoint's `config.json` (`--spec-mode dmtp|dflash2`), automatically enabling all DMTP-1..7 SM89 kernels, Hybrid SWA Ring KV, FP8 draft KV, `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1`, and optimal VRAM budgets.

### Mode A: DMTP-FP8 (Recommended — Best Real-World Daily & Long-Context Speed)

```bash
# NVFP4 + DMTP-FP8 (B=32, 1.46M GPU KV @ 0.89; add --hicache-ratio 1.5 for 3.66M L1+L2)
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-NVFP4 \
  --draft-model-path ./models/Qwen4-35B-A3B-DMTP-FP8 \
  --host 0.0.0.0 --port 30000

# FP8 + DMTP-FP8 (B=10, 345K GPU KV + 1.04M HiCache = 1.38M L1+L2 @ 0.93)
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-DMTP-FP8 \
  --host 0.0.0.0 --port 30000

# Or via script (just swap MODEL_PATH / DRAFT_MODEL_PATH):
MODEL_PATH=./models/Qwen4-35B-A3B-NVFP4 \
DRAFT_MODEL_PATH=./models/Qwen4-35B-A3B-DMTP-FP8 \
PORT=30000 bash scripts/launch_server.sh
```

### Mode B: Legacy DFlash2-FP8 (Max Pure-VRAM KV Capacity, Zero MTP Requirement)

```bash
# NVFP4 + DFlash2-FP8 (B=32, ~2.14M Pure-VRAM KV @ 0.91)
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-NVFP4 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --host 0.0.0.0 --port 30000

# FP8 + DFlash2-FP8 (B=10, 554K GPU KV + 1.66M HiCache = 2.22M L1+L2 @ 0.93)
sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-Dflash2-FP8 \
  --host 0.0.0.0 --port 30000
```

### Mode C: FP8 Lazy-Pinned Host UVA Dual-Tier KV (`1M` Single-Request / `10×105K` Unshared)

```bash
SGLANG_QSA_LAZY_HOST_KV=1 sglang-qwen4-4090 \
  --model-path ./models/Qwen4-35B-A3B-FP8 \
  --draft-model-path ./models/Qwen4-35B-A3B-DMTP-FP8 \
  --hicache-ratio 0 --max-mamba-cache-size 48 \
  --host 0.0.0.0 --port 30000
```

> **Tip (FP8 Max-KV Mode)**: Under FP8 DMTP, setting `SGLANG_QWEN4_SM89_CS_LM_HEAD=0` frees the `489 MB` Cauchy-Schwarz INT8 Target `lm_head` cache (while keeping the `256 MB` W4 Draft `lm_head` active), adding `~+55K` extra GPU KV tokens (`+220K` with 3× HiCache).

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

Apache License 2.0 (see [LICENSE](LICENSE)). Forked from [sgl-project/sglang](https://github.com/sgl-project/sglang) (Apache-2.0). DMTP algorithm credits: [D-MTP (arXiv:2611.37561)](https://sylvan820.github.io/D-MTP/).
