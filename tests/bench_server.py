#!/usr/bin/env python3
"""End-to-end benchmark & acceptance suite for Qwen4-35B-A3B-FP8 server:
  - Single-concurrency long-prompt Prefill & Decode (B=1)
  - 10-concurrency pure Decode throughput (B=10)
  - Multimodal FP8 vision test (/v1/chat/completions)
  - Optional 10-concurrency 1M-context Lazy-Host UVA stress test (--stress-1m)
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import struct
import time
import urllib.request
import zlib


def _make_prompt(target_tokens: int, seed: int = 0) -> str:
    block = (
        f"[Doc {seed}] Modern GPU inference systems balance Tensor Core throughput, "
        "HBM bandwidth, L2 cache locality, sparse NVFP4 KV paging, and speculative "
        "verification width to maximize tokens per second under strict VRAM budgets. "
    )
    # ~32 tokens per block
    reps = max(1, target_tokens // 32)
    return (
        "".join(f"[{seed}:{i}] {block}\n" for i in range(reps))
        + "\nSummarize the five core bottlenecks mentioned above in bullet points:\n"
    )


def _call_comp(base_url: str, model: str, prompt: str, max_tokens: int, timeout: int = 600):
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    chunk_times = []
    usage = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            s = raw.decode().strip()
            if not s.startswith("data: "):
                continue
            s = s[6:]
            if s == "[DONE]":
                break
            obj = json.loads(s)
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if ch and ch[0].get("text"):
                now = time.perf_counter()
                if t_first is None:
                    t_first = now
                chunk_times.append(now)
    t_end = time.perf_counter()
    ptok = usage["prompt_tokens"] if usage else 0
    ctok = usage["completion_tokens"] if usage else len(chunk_times)
    ttft = (t_first - t0) if t_first else (t_end - t0)
    gen_t = max((t_end - t_first) if t_first else 1e-6, 1e-6)
    return {
        "ptok": ptok,
        "ctok": ctok,
        "t_first": t_first or t_end,
        "t_end": t_end,
        "ttft": ttft,
        "prefill_tps": ptok / ttft,
        "decode_tps": max(ctok - 1, 1) / gen_t,
        "chunk_times": chunk_times,
    }


def _make_red_blue_png_b64() -> str:
    w, h = 256, 256
    rows = [bytes([0] + [255, 0, 0] * (w // 2) + [0, 0, 255] * (w // 2)) for _ in range(h)]
    raw = b"".join(rows)

    def chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark Qwen4-35B-A3B-FP8 SGLang server")
    ap.add_argument("--base-url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default="Qwen4-35B-A3B-FP8")
    ap.add_argument("--prompt-tokens", type=int, default=24000)
    ap.add_argument("--output-tokens", type=int, default=512)
    ap.add_argument("--stress-1m", action="store_true", help="Also run 10-conc x ~105K (>1M total) UVA stress test")
    args = ap.parse_args()

    print("=== Warmup ===")
    _call_comp(args.base_url, args.model, "Explain quicksort briefly.", 32)

    print(f"\n=== 1. Single-Concurrency B=1 (~{args.prompt_tokens} in, {args.output_tokens} out) ===")
    r1 = _call_comp(args.base_url, args.model, _make_prompt(args.prompt_tokens, 0), args.output_tokens)
    print(
        f"  B=1: ptok={r1['ptok']} ctok={r1['ctok']} ttft={r1['ttft']:.3f}s "
        f"Prefill={r1['prefill_tps']:.1f} tok/s  Decode={r1['decode_tps']:.1f} tok/s"
    )

    print("\n=== 2. 10-Concurrency Pure Decode (10 x ~12K in, 512 out) ===")
    b10_prompts = [_make_prompt(12000, i) for i in range(10)]
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        res10 = list(ex.map(lambda p: _call_comp(args.base_url, args.model, p, args.output_tokens), b10_prompts))
    t_win0 = max(r["t_first"] for r in res10)
    t_win1 = min(r["t_end"] for r in res10)
    win = max(t_win1 - t_win0, 1e-6)
    pure_toks = sum(
        (r["ctok"] / max(len(r["chunk_times"]), 1)) * sum(1 for ts in r["chunk_times"] if t_win0 <= ts <= t_win1)
        for r in res10
    )
    print(
        f"  B=10: tot_ptok={sum(r['ptok'] for r in res10)} tot_ctok={sum(r['ctok'] for r in res10)} "
        f"wall={time.perf_counter() - t0:.2f}s  Pure_B10_Decode={pure_toks / win:.1f} tok/s"
    )

    print("\n=== 3. Multimodal Vision FP8 Check ===")
    img_b64 = _make_red_blue_png_b64()
    mm_payload = {
        "model": args.model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                    {"type": "text", "text": "What two colors are on the left and right halves? Reply briefly."},
                ],
            }
        ],
        "max_tokens": 128,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        f"{args.base_url}/v1/chat/completions",
        data=json.dumps(mm_payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        mm_obj = json.loads(resp.read().decode())
    msg = mm_obj["choices"][0]["message"]
    reply = (msg.get("content") or "") + " " + (msg.get("reasoning_content") or "")
    ok_mm = ("red" in reply.lower() or "红" in reply) and ("blue" in reply.lower() or "蓝" in reply)
    print(f"  Vision FP8 PASS={ok_mm} | reply={(msg.get('content') or reply)[:120]!r}")

    if args.stress_1m:
        print("\n=== 4. 10-Concurrency 1M+ Context Lazy-Host UVA Stress Test ===")
        m1_prompts = [_make_prompt(105000, 100 + i) for i in range(10)]
        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            res_1m = list(ex.map(lambda p: _call_comp(args.base_url, args.model, p, 128, timeout=900), m1_prompts))
        print(
            f"  10-conc 1M PASS: tot_ptok={sum(r['ptok'] for r in res_1m):,} "
            f"tot_ctok={sum(r['ctok'] for r in res_1m)} wall={time.perf_counter() - t0:.1f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
