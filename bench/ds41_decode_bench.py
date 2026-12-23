#!/usr/bin/env python3
"""Decode throughput benchmark for DeepSeek-V4.1-Flash (greedy, top_p=1, thinking off, 32-token warmup,
256 completion tokens per stream, streamed).

Multi-prompt `prose` methodology (2026-12-22):
  - Single-prompt `prose` is sensitive to 1-token tie-breaks at speculative draft boundaries (~±3–5%).
  - By default (`--prose-prompts 5`), `prose c1` averages across 5 diverse English prose prompts
    (Transformer self-attention, hash maps, CPU branch prediction, suspension bridges, TCP congestion
    control), and `prose c>1` assigns each concurrent stream a distinct real prompt (no artificial
    cross-stream n-gram sharing). Pass `--prose-prompts 1` for legacy single-prompt classic single-prompt compat.
  - Also reports engine `ms/rd` and `acc/rd` from `glm53_timing` alongside client `tok/s` so pure
    hardware step latency is always visible independently of draft acceptance.

usage: decode_bench.py [--url http://127.0.0.1:8888] [--types prose,structured,code] [--conc 1,2,4]
                       [--max-tokens 256] [--prose-prompts 5] [--temperature 0] [--effort none]
                       [--telemetry] [--dump FILE]

Dual-reporting note (AGENTS.md): this script measures **E2E HTTP service** decode throughput (distinct from
bare-engine `ds41-bench` decode). Pair with `sparkdash_prefill.py` + 3-node telemetry (`bench/ds41/dual_bench.sh`).
"""
import argparse
import json
import subprocess
import threading
import time
import urllib.request

PROSE_PROMPTS = [
    "Write a detailed step-by-step explanation of how self-attention works in a Transformer architecture, including queries, keys, values, scaling, and complexity. Be thorough.",
    "Write a detailed step-by-step explanation of how a hash map works, including hash functions, collision handling, dynamic resizing, and time complexity. Be thorough.",
    "Explain how modern out-of-order CPUs perform branch prediction, speculative execution, register renaming, and instruction retirement, including pipeline hazards and recovery.",
    "Write a thorough technical overview of the engineering principles behind long-span suspension bridges, covering cables, towers, anchorages, aerodynamic flutter, and deck stiffening.",
    "Explain how TCP congestion control works over high bandwidth-delay product networks, comparing slow start, AIMD, CUBIC, and BBR, including queueing delay and packet loss behavior.",
]

PROMPTS = {
    "prose": PROSE_PROMPTS[0],
    "structured": "Count from 1 to 200. Output only the numbers, separated by spaces. No other text.",
    # open-ended texts (sampled decoding is less predictable there; --temperature 1 checks speculative sampling)
    "zh_prose": "写一篇八百字左右的散文，主题是秋天傍晚的城市，要有具体的场景、人物和细节。",
    "story": "Write an original short story about a lighthouse keeper who finds a mysterious letter washed ashore. Use vivid detail and dialogue.",
    "qa": "What were the main causes of the fall of the Western Roman Empire? Discuss the economic, military and political factors and how historians weigh them.",
    "code": "lru_cache\nImplement an LRU cache class in Python with get, put, delete and resize.\nOutput only Python source. No comments, no docstrings, no markdown fences. Then add tests and the helpers this needs. Keep writing code.",
}

TEMP = 0.0
EFFORT = "none"
DUMP = None   # --dump FILE: append every completion's text (one JSON line per request), to compare arms


def stream(url, prompt, n, seed=None):
    body = {
        "model": "x",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": n,
        "temperature": TEMP,
        "top_p": 1,
        "reasoning_effort": EFFORT,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if seed is not None:
        body["seed"] = seed
    t0 = time.time()
    first = last = None
    toks = 0
    timing = None
    text = []
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            if not raw.startswith(b"data:") or b"[DONE]" in raw:
                continue
            d = json.loads(raw[5:])
            ch = d.get("choices") or []
            dl = (ch[0].get("delta") or {}) if ch else {}
            if dl.get("content") or dl.get("reasoning_content"):
                text.append((dl.get("reasoning_content") or "") + (dl.get("content") or ""))
                now = time.time()
                first = first or now
                last = now
            if d.get("usage"):
                toks = d["usage"].get("completion_tokens", toks)
            if d.get("glm53_timing"):
                timing = d["glm53_timing"]
    if DUMP:
        with open(DUMP, "a") as f:
            f.write(json.dumps({"prompt": prompt, "seed": seed, "text": "".join(text)}, ensure_ascii=False) + "\n")
    rds = (timing or {}).get("rounds")
    dms = (timing or {}).get("decode_ms")
    return {
        "ttft_ms": (first - t0) * 1e3,
        "first": first,
        "last": last,
        "tokens": toks or n,
        "rounds": rds,
        "decode_ms": dms,
    }


def _fmt_rd_stats(outs):
    valid = [o for o in outs if o.get("rounds") and o.get("decode_ms")]
    if not valid:
        return ""
    tot_rds = sum(o["rounds"] for o in valid)
    tot_ms = sum(o["decode_ms"] for o in valid)
    tot_tok = sum(o["tokens"] for o in valid)
    return f", {tot_ms / tot_rds:.2f} ms/rd, {tot_tok / tot_rds:.2f} tok/rd"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--types", default="prose,structured,code")
    ap.add_argument("--conc", default="1,2,4")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument(
        "--prose-prompts",
        type=int,
        default=5,
        help="number of diverse English prose prompts to average for prose c1 (1..5; 1 = legacy single prompt)",
    )
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--effort", default="none", help="reasoning_effort (none: thinking off)")
    ap.add_argument("--seed", type=int, default=None, help="request i of a run gets seed + i")
    ap.add_argument("--telemetry", action="store_true", help="print pre/post local GPU clock/temp/power & check stray profilers")
    ap.add_argument("--dump", default=None)
    a = ap.parse_args()
    global TEMP, EFFORT, DUMP
    TEMP, EFFORT, DUMP = a.temperature, a.effort, a.dump
    prose_n = max(1, min(a.prose_prompts, len(PROSE_PROMPTS)))

    def _tel(tag):
        if not a.telemetry:
            return
        try:
            g = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=clocks.sm,temperature.gpu,power.draw", "--format=csv,noheader"],
                text=True,
                timeout=5,
            ).strip()
            print(f"[telemetry {tag}] local GPU: {g}", flush=True)
            ps = subprocess.run(["pgrep", "-xa", "nsys|ncu"], capture_output=True, text=True, timeout=5).stdout.strip()
            if ps:
                print(f"[WARNING {tag}] stray profiler process detected:\n{ps}", flush=True)
        except Exception:
            pass

    _tel("pre-decode")
    stream(a.url, "Warmup: list five prime numbers and explain briefly why they are prime.", 32)
    for kind in a.types.split(","):
        for c in [int(x) for x in a.conc.split(",")]:
            if kind == "prose" and c == 1 and prose_n > 1:
                outs = [
                    stream(a.url, PROSE_PROMPTS[i], a.max_tokens, None if a.seed is None else a.seed + i)
                    for i in range(prose_n)
                ]
                per = [(o["tokens"] - 1) / (o["last"] - o["first"]) for o in outs]
                avg = sum(per) / len(per)
                avg_ttft = round(sum(o["ttft_ms"] for o in outs) / len(outs))
                print(
                    f"prose      c1: avg {avg:6.1f} tok/s ({prose_n} prompts), per prompt {[round(p, 1) for p in per]}, "
                    f"TTFT avg {avg_ttft} ms{_fmt_rd_stats(outs)}",
                    flush=True,
                )
                continue

            out = [None] * c
            def _prompt_for(i):
                if kind == "prose" and prose_n > 1:
                    base = PROSE_PROMPTS[i % prose_n]
                    return base if i < prose_n else f"{i}\n{base}"
                return f"{i}\n{PROMPTS[kind]}"

            th = [
                threading.Thread(
                    target=lambda i=i: out.__setitem__(
                        i, stream(a.url, _prompt_for(i), a.max_tokens, None if a.seed is None else a.seed + i)
                    )
                )
                for i in range(c)
            ]
            [t.start() for t in th]
            [t.join() for t in th]
            per = [(o["tokens"] - 1) / (o["last"] - o["first"]) for o in out]
            win = max(o["last"] for o in out) - min(o["first"] for o in out)
            agg = sum(o["tokens"] - 1 for o in out) / win
            rd_s = _fmt_rd_stats(out) if c == 1 else ""
            print(
                f"{kind:10s} c{c}: aggregate {agg:6.1f} tok/s, per stream {[round(p, 1) for p in per]}, "
                f"TTFT {[round(o['ttft_ms']) for o in out]} ms{rd_s}",
                flush=True,
            )
    _tel("post-decode")


if __name__ == "__main__":
    main()
