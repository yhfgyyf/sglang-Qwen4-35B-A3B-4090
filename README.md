# sglang-Qwen4-35B-A3B-4090

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/yhfgyyf/sglang-Qwen4-35B-A3B-4090)](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases)
[![HuggingFace DFlash2-FP8](https://img.shields.io/badge/HuggingFace-DFlash2--FP8-yellow.svg)](https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)
[![ModelScope DFlash2-FP8](https://img.shields.io/badge/ModelScope-DFlash2--FP8-purple.svg)](https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8)

**English** | **[中文](README_zh.md)**

Extreme-performance fork of [**SGLang**](https://github.com/sgl-project/sglang) (day-0 Qwen4 commit `b69214f35`) built for serving **`Qwen4-35B-A3B-NVFP4`** and **`Qwen4-35B-A3B-FP8`** (text + native BF16 multimodal vision, **zero online target-weight quantization**) on a **single RTX 4090 48GB (`sm_89`)** with full 256-expert GPU residency, **17 zero-spill custom SM89 CUDA extensions** (native FP8 MoE Prefill/M≥80, W4A8 Wide-N NVFP4 MoE, Exhaustive Real-Data BF16 cuBLASLt v2, 5-CTA/SM All-TC ReplaySSM v6, 256-CTA Persistent HC Mix v6), **`FI-SM89-Opt`** FlashInfer SM89 CuTe-DSL Qwen4 GDN kernels, **DFlash2-FP8** speculative decoding, and native **NVFP4 + QSA + Mamba Unified Radix Prefix Cache & Memory HiCache (`2.29M` Pure-HBM KV on NVFP4 / `665K` GPU & `2.66M` L1+L2 on FP8)**.

---

## Measured Performance (Single RTX 4090 48GB, Native Checkpoint Weights)

| Workload | Baseline SGLang (FP8) | **This Repo — FP8 (`v2.1.0`)** | **This Repo — NVFP4 (`v2.1.0`)** | Speedup vs Baseline |
|---|---:|---:|---:|---:|
| **Target + Draft VRAM** | `37.8 GB` (paged) | `36.92 + 0.88 GB` (full GPU) | **`23.84 + 0.88 GB`** (`-13.08 GB`) | **Zero swap** |
| **Pure-HBM KV / Concurrency** | `1.05M` (expert swap) | `665,088` GPU (`2.66M` HiCache) / `B=10` | **`2,291,456` Pure-HBM** / **`B=32`** (`128` Mamba) | **3.45× HBM KV / 3.2× conc** |
| **Cold Prefill (25K–62K)** | `1,950 tok/s` | **`22,245 – 24,543 tok/s`** (`22,424` @ 61K, `21,860` B=4×6K) | **`21,971 – 23,854 tok/s`** (`22,089` @ 25K, `21,440` B=4×6K) | **11.3–12.6×** |
| **Prefix Cache TTFT** (37K / 48.5K / 434K) | `~24.8 s` (48.5K cold) | **`47.5–63.8 ms`** L1 / **`70.1 ms`** L2; **`212.9 ms`** (434K) | **`56.7 ms`** B=1 / **`138.5 ms`** B=10 (37K, up to `2.29M` Pure-HBM) | **36–113× vs cold** |
| **Single-Conc Decode (`B=1`, Standard)** | `33.5 tok/s` | Math **`489.3`**, CN+Code **`373.8`**, EN **`205.8`** (`~13.5 ms/step`) | Math **`509–561`**, CN+Code **`466.6`**, EN **`249.0`** (**`10.9 ms/step`**) | **7.4–16.8×** |
| **Single-Conc Decode (`B=1`, High-Spec 96%+)** | `33.5 tok/s` | Med **`585.3`** / Peak **`597.8 tok/s`** (`7.92/8` accept) | Med **`669.7`** / Peak **`686.6 tok/s`** (`7.92/8` accept) | **17.8–20.5×** |
| **10-Conc Decode (`B=10`, Unshared EN/Code)** | `~123 tok/s` | **`25.3 ms/step`** (EN **`930`**, Coding **`993.1`** wall / **`1,011.9` peak**) | **`18.3–20.2 ms/step`** (EN **`1,157`**, Coding **`1,284.5`** wall / **`1,366.6` peak**) | **8.1–11.1×** |
| **10-Conc Decode (`B=10`, High-Spec 96–97%)** | `~123 tok/s` | Pure Dec **`3,494`** / Peak **`3,630.5 tok/s`** (Wall `2,733–2,773`) | Pure Dec **`4,104`** / Peak **`4,248.7 tok/s`** (`18.33 ms/step`, Wall `3,068–3,387`) | **Up to 34.5×** |
| **High-Conc Decode (`B=24 / B=32`, Unshared)** | OOM / swap | VRAM cap `B=10` | **`2,034–2,320 tok/s`** EN / **`2,561.4 tok/s`** Coding (**`2,995.9` peak**) | **Up to 24.4×** |

Key optimizations (`v2.1.0` adds 5 new `nsys`/`ncu`-verified zero-spill CUDA extensions on top of `v2.0.0`):
- **P0 Native SM89 FP8 MoE Prefill & `M>=80` (`sm89_qwen4_fp8_moe_pf_final.cu`)**: zero-spill SM89 `mma.m16n8k32.f32.e4m3` with `BK=128` 2-stage pipeline, **in-epilogue fused `SiLU*Mul` + Per-128 FP8 quantization**, 2-CTA/SM W2 for `M>4K`, native `red.global.add.noftz.f16x2` reduction, and separate decode/prefill scratch pools for CUDA Graph safety (`1.46–1.51×` faster @ `M=8192`, L2 `95.2% -> 73.8%`, **`95.5% / 94.8%` DRAM BW** @ `M=80`, FP32-truth `cos=0.999043`).
- **Exhaustive Real-Data BF16 cuBLASLt v2 (`sm89_bf16_lt_v2.cu`, Shared NVFP4 & FP8)**: swept `370–1,362` `(algoId, tile, stages, swizzle, splitK)` configs per Qwen4 shape on real random BF16 + cold HBM across `M=8..8192`, eliminating `splitKreduce` launches on `M=16..80` (`GDN_qkvz 937 GB/s = 92.9% BW`, `O_proj 1.16×`, `ShExp_dn 1.35×`, `DF_qkv/o 1.11–1.16×`) and accelerating Prefill (`Idx_qk 1.41×`, `ShExp_dn 1.33×`, `Router 1.17×`, `HC_down 1.15–1.37×`).
- **P3 5-CTA/SM All-TC CUDA ReplaySSM v6 (`sm89_qwen4_replayssm.cu`, Shared NVFP4 & FP8)**: replaces Triton ReplaySSM (`181–208 regs`, `1,004–2,400` local spill sectors, `8.5–13.3%` Occ) with a **`0-spill`, `83–89 reg`, `19.4 KB` SMEM** 2-pass streaming `sH0` all-TC kernel (`5 CTAs/SM` = single wave for all 640 CTAs @ `B=10`, `35.1%` Occ = `2.64×`, `2.01×` DRAM, `cos=1.000000`): **`2.55×` @ `B=1`**, **`1.25–1.46×` @ `B=10`**, auto-gated `MAX_B=16`.
- **P2/P3 Low-Latency Decode & HC Mix (`sm89_qwen4_p2_final.cu`, `sm89_qwen4_fp8_p2_tc.cu`, `HC_MIN_M=17`)**: `hc_mix_tc_v6` 256-CTA single-launch persistent Swap-AB TC (`1.09–3.08×` @ `M<=16`), `HC_MIN_M=17` routing `M=17..127` to `sm89_hc_mix` (`1.61×` @ `M=80`), `moe_decode_v5_8tok` single-pass W1 + parallel warp-scan bucketing (`1.04–1.25×` on skewed `M=8`, `917 GB/s` uniform), and `gate_up_silu_64cta`.
- **Native SM89 NVFP4 MoE (`sm89_qwen4_nvfp4_moe.cu`) & `FI-SM89-Opt` FlashInfer SM89 GDN (`sm89_fi_gdn`)**: zero extra VRAM dequant (`16.88 GiB` MoE weights), `w4a8_8w_bn256` Wide-N fused Gate+Up+`SiLU*Mul` (`223.1 TFLOPS`, `1.88×` vs Marlin), `split=4` decode; CuTe-DSL SM89 GDN with named barriers, GQA-2 `Precompute32`, adaptive `V32/V64`, fused SMEM QK L2-norm, and `TVMFFI` dispatch; plus `P2-QSA` `BQ=4`, `P3-HC` Zero-BC v2, `P6-Decode`, `P7-QSA`, `P6-DFlash`, and unified NVFP4 Radix Prefix Cache & HiCache.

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

Verify GPU unlock, `FI-SM89-Opt` (CuTe-DSL + FlashInfer), and all 17 SM89 CUDA extensions:

```bash
sglang-qwen4-check-env
```

---

## 4. Launch Server

Both `sglang-qwen4-4090` and `scripts/launch_server.sh` **auto-detect NVFP4 vs FP8** from `hf_quant_config.json` / model path and automatically enable all `v2.1.0` SM89 kernels (`BF16-LT-v2`, `HC-v6/M>=17`, `ReplaySSM v6`, `FP8 MoE Prefill/8tok`, `NVFP4 MoE`, `FI-SM89-Opt`) and optimal concurrency/VRAM settings (override anytime with `--quant-mode nvfp4|fp8`).

### Mode Comparison: NVFP4 Pure-HBM vs. FP8 HiCache vs. FP8 Lazy-Host UVA

| Dimension | **NVFP4: Pure-HBM High-Conc (Recommended)** | **FP8: Memory HiCache (Default for FP8)** | **FP8: Lazy-Pinned Host UVA** |
|---|---|---|---|
| **Max Concurrency / Mamba Slots** | **`B=32`** / **`128`** GPU Mamba slots | `B=10` / `48` GPU + `145` RAM Mamba slots | `B=10` / `48` GPU (or `10` w/o Radix) |
| **Pure-HBM GPU KV Capacity** | **`2,291,456` tokens** (`12.30 GB` HBM!) | `665,088` tokens (`3.56 GB` HBM) | `~610K–816K` GPU hot + `1.05M` UVA |
| **Total KV / Prefix Capacity** | **`2.29M` Pure-HBM** (add `--hicache-ratio 2.0` for `~6.8M`) | **`2.66M`** (`665K` GPU L1 + `2.00M` RAM L2) | **`~1.66M–1.86M`** (`1M` single-req / `10×105K` unshared) |
| **Prefill / Decode Speed** | **`22.0–23.9K`** prefill, **`10.9 ms`** B=1 (**`687`** high-spec), **`18.3–20.2 ms`** B=10 (**`4,249`** high-spec), **`2,996`** B=32 peak | **`22.2–24.5K`** prefill, **`13.5 ms`** B=1 (**`598`** high-spec), **`25.3 ms`** B=10 (**`1,012`** code / **`3,631`** high-spec) | Hot at FP8 HBM speed, cold UVA over PCIe; `0 B` boot RAM |

### Mode 1: `Qwen4-35B-A3B-NVFP4` — Pure-HBM High-Concurrency (`B=32`, `2.29M` GPU KV)

```bash
# CLI (auto-detects NVFP4: sets NVFP4 MoE + FI-SM89-Opt + BF16-LT-v2 + HC-v6/M17 + ReplaySSM-v6 + B=32 + 2.29M Pure-HBM KV)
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
# CLI (auto-detects FP8: sets P0-P3 FP8 MoE + FI-SM89-Opt + BF16-LT-v2 + HC-v6/M17 + ReplaySSM-v6 + B=10 + HiCache 3.0)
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
