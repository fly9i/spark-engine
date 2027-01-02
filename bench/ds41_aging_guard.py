#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
"""Stateful / aging decode regression guard for spark-engine (DS41 TP3 / TP2).

Catches performance regressions that fresh-restart benchmarks miss:
  1. Baseline decode check (prose, structured, code) recording ms/rd, tok/s, and
     engine-reported `spark_decode_plan_host_*` / `spark_engram_dist_*` metrics.
  2. Aging phase: concurrent generation + long-context (default 48K) multi-turn
     continue & fork to exercise stores, KV pool, pcache restore, HistoryIndex
     retain_prefix, GlobalLookupRing, and distributed Engram cache.
  3. Post-aging decode re-check with hard pass/fail gates:
       - ms/rd and ms/token drift <= max_drift_pct (default 6%)
       - absolute round ceilings, or fixed-work decode and delivery limits
         for wide structured generation (use --strict-rounds for legacy limits)
       - plan_verify_trees mean and EWMA host CPU <= max_plan_ms (default 1.0 ms/rd)
       - optional `perf` main-thread gate: plan_verify_trees CPU share <= 2.0%

Usage:
  python3 bench/ds41_aging_guard.py [--url http://127.0.0.1:8888] [--perf-check]
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import math
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
import re
import statistics
import subprocess
import sys
import time
import urllib.request

PROMPTS = {
    "prose": "Write a detailed step-by-step explanation of how self-attention works in a Transformer architecture, including queries, keys, values, scaling, and complexity. Be thorough.",
    "structured": "Count from 1 to 200. Output only the numbers, separated by spaces. No other text.",
    "code": "lru_cache\nImplement an LRU cache class in Python with get, put, delete and resize.\nOutput only Python source. No comments, no docstrings, no markdown fences. Then add tests and the helpers this needs. Keep writing code.",
}

AGING_PROMPTS = [
    "Explain the internals of Linux io_uring submission and completion queues, registered buffers, and SQPOLL in full detail.",
    "Describe RDMA RoCEv2 packet framing, PFC, ECN/DCQCN congestion control, and memory registration in detail.",
    "Explain how LSM-tree storage engines handle memtables, WAL recovery, SSTable compaction, and bloom filters.",
    "Write a thorough technical overview of NVMe namespaces, submission queues, doorbells, and FTL wear leveling.",
]


def fetch_metrics(base_url: str) -> dict:
    txt = urllib.request.urlopen(f"{base_url}/metrics", timeout=10).read().decode("utf-8", "ignore")
    out = {}
    for line in txt.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) != 2:
            continue
        key = parts[0].split("{", 1)[0]
        try:
            out[key] = float(parts[1])
        except ValueError:
            pass
    return out


def completion_request(base_url, prompt, max_tokens, effort, stream):
    payload = {
        "model": "DeepSeek-V4.1-Flash-1214",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "reasoning_effort": effort,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    return urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )


def run_completion(base_url: str, prompt: str, max_tokens: int = 256, effort: str = "none") -> dict:
    req = completion_request(base_url, prompt, max_tokens, effort, False)
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode())
    wall_s = time.perf_counter() - t0
    timing = data.get("glm53_timing") or {}
    usage = data.get("usage") or {}
    tok = int(usage.get("completion_tokens") or 0)
    dec_ms = float(timing.get("decode_ms") or 0.0)
    rounds = int(timing.get("rounds") or 0)
    if tok <= 0 or not math.isfinite(dec_ms) or dec_ms <= 0 or rounds <= 0:
        raise ValueError("missing or invalid decode sample")
    result = {
        "tok": tok,
        "prompt_tok": int(usage.get("prompt_tokens") or 0),
        "cached_tok": int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0),
        "prefill_ms": float(timing.get("prefill_ms") or 0.0),
        "decode_ms": dec_ms,
        "rounds": rounds,
        "ms_per_rd": dec_ms / rounds if dec_ms > 0 else 0.0,
        "tok_per_rd": tok / rounds if rounds > 0 else 0.0,
        "tps": tok / (dec_ms / 1000.0) if dec_ms > 0 else 0.0,
        "wall_s": wall_s,
    }
    if prompt == PROMPTS["structured"]:
        choice = data["choices"][0]
        text = choice["message"]["content"]
        if not text or choice["finish_reason"] != "length" or tok != max_tokens:
            raise ValueError("incomplete structured workload")
        result["answer"] = hashlib.sha256(text.encode()).hexdigest()
    return result


# Frozen 1214 TP3 reference (R4, two independent starts, 7 streams each).
# 256 tokens took 573–599 ms warm, the longest content gap was 127.35 ms.
# Apply the full-work budget even when a faster implementation also passes
# the legacy round limit. A high tokens/s number alone cannot qualify.
WIDE_MS = 600.0
GAP_MS = 130.0


def wide_sample(sample):
    return (sample.get("tok") == 256 and 0 < sample.get("rounds", 0) <= 256 // 32
            and bool(sample.get("answer")))


def stream_sample(base_url, answer):
    req = completion_request(base_url, PROMPTS["structured"], 256, "none", True)
    start = time.perf_counter()
    chunks, times = [], []
    done, reason, tokens, timing = False, None, None, {}
    with urllib.request.urlopen(req, timeout=60) as resp:
        if resp.status != 200 or "text/event-stream" not in resp.headers.get("Content-Type", ""):
            raise ValueError("missing SSE response")
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            now = (time.perf_counter() - start) * 1000
            raw = line[5:].strip()
            if raw == b"[DONE]":
                done = True
                break
            event = json.loads(raw)
            for choice in event.get("choices", []):
                text = (choice.get("delta") or {}).get("content")
                if text:
                    chunks.append(text)
                    times.append(now)
                reason = choice.get("finish_reason") or reason
            if event.get("usage"):
                tokens = event["usage"].get("completion_tokens")
            timing = event.get("glm53_timing") or timing
    elapsed = (time.perf_counter() - start) * 1000
    rounds = timing.get("rounds", 0)
    if (not done or tokens != 256 or reason != "length" or not 0 < rounds <= 8
            or len(times) < max(2, rounds) or not 0 < timing.get("decode_ms", 0) < math.inf
            or hashlib.sha256("".join(chunks).encode()).hexdigest() != answer):
        raise ValueError("incomplete, coalesced or mismatched structured stream")
    return elapsed, max(b - a for a, b in zip(times, times[1:]))


def check_wide(url, before, after):
    if before["answer"] != after["answer"]:
        raise ValueError("structured output changed under pressure")
    # The first stream can miss the prompt cache after the other workloads.
    # Count its stalls in full, use the median of three calls for wall time.
    samples = [stream_sample(url, after["answer"]) for _ in range(3)]
    wall = statistics.median(x[0] for x in samples)
    gap = max(x[1] for x in samples)
    failures = []
    for metric, value, ceiling in [
        ("baseline decode", before["decode_ms"], WIDE_MS),
        ("post-aging decode", after["decode_ms"], WIDE_MS),
        ("median SSE wall", wall, WIDE_MS),
        ("worst SSE gap", gap, GAP_MS),
    ]:
        ok = 0 < value <= ceiling
        print(f"  structured {metric}={value:.3f} ms (limit {ceiling:g}) -> {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"structured {metric} {value:.3f} ms outside limit {ceiling:g} ms")
    return failures


def plan_counters(before, after):
    rounds = after["spark_decode_rounds_total"] - before["spark_decode_rounds_total"]
    seconds = after["spark_decode_plan_host_seconds_total"] - before["spark_decode_plan_host_seconds_total"]
    if not (0 < rounds < math.inf and 0 <= seconds < math.inf):
        raise ValueError("missing, reset or stalled decode counters")
    return rounds, seconds


def measure_suite(base_url: str, label: str) -> tuple[dict, dict]:
    m0 = fetch_metrics(base_url)
    res = {}
    print(f"\n=== [{label}] Decode Benchmark (c1, T=0, effort=none, 256 tok) ===")
    for name in ("prose", "structured", "code"):
        r = run_completion(base_url, PROMPTS[name], max_tokens=256)
        res[name] = r
        print(
            f"  {name:10s}: {r['tps']:6.1f} tok/s | {r['ms_per_rd']:5.2f} ms/rd | "
            f"{r['tok_per_rd']:4.2f} tok/rd | pf={r['prefill_ms']:5.1f} ms"
        )
    m1 = fetch_metrics(base_url)
    d_rounds, d_plan_s = plan_counters(m0, m1)
    d_zero = m1.get("spark_engram_dist_zero_rpc_calls_total", 0.0) - m0.get("spark_engram_dist_zero_rpc_calls_total", 0.0)
    d_rem = m1.get("spark_engram_dist_remote_rows_total", 0.0) - m0.get("spark_engram_dist_remote_rows_total", 0.0)
    stats = {
        "plan_host_ms_per_rd": (d_plan_s * 1000.0) / d_rounds,
        "plan_host_ewma_ms": m1["spark_decode_plan_host_ewma_ms"],
        "plan_host_max_ms": m1.get("spark_decode_plan_host_max_ms", 0.0),
        "round_ewma_ms": m1.get("spark_decode_round_ewma_ms", 0.0),
        "engram_zero_rpc_calls": d_zero,
        "engram_remote_rows": d_rem,
    }
    print(
        f"  [metrics] plan_host={stats['plan_host_ms_per_rd']:.3f} ms/rd "
        f"(ewma={stats['plan_host_ewma_ms']:.3f} ms, max={stats['plan_host_max_ms']:.3f} ms) | "
        f"engram zero_rpc={int(d_zero)}, remote_rows={int(d_rem)}"
    )
    return res, stats


def build_long_context(target_chars: int = 160_000) -> str:
    # Deterministic varied pseudo-code + prose corpus (~40K-50K tokens)
    blocks = []
    i = 0
    total = 0
    while total < target_chars:
        blk = (
            f"// Section {i:04d}: module_{i % 97} handler_{i * 13 % 251}\n"
            f"fn process_segment_{i}(ctx: &mut Context, epoch: u64, slot: usize) -> Result<usize, Error> {{\n"
            f"    let key = (epoch.wrapping_mul({2654435761 + i}) ^ (slot as u64)).rotate_left({(i % 29) + 1});\n"
            f"    ctx.record_metric(\"seg_{i % 41}\", key, {i * 7 % 997});\n"
            f"    Ok((key & 0xFFFF) as usize)\n"
            f"}}\n"
        )
        blocks.append(blk)
        total += len(blk)
        i += 1
    return "".join(blocks)


def run_aging_phase(base_url: str, long_chars: int, conc_rounds: int) -> dict:
    print(f"\n=== [AGING] Exercising concurrent stores, long context ({long_chars // 1000}K chars) & pcache restore/fork ===")
    # 1. Concurrent generation burst across distinct prompts to populate stores & GlobalLookupRing
    for r in range(conc_rounds):
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [
                ex.submit(run_completion, base_url, f"{p}\nVariant #{r}-{idx}.", 192)
                for idx, p in enumerate(AGING_PROMPTS)
            ]
            outs = [f.result() for f in futs]
        tot_tok = sum(o["tok"] for o in outs)
        print(f"  [aging c4 batch {r+1}/{conc_rounds}] generated {tot_tok} tokens across 4 concurrent streams")

    # 2. Long-context session: cold prefill -> turn 2 continuation -> turn 3 fork (exercises pcache + HistoryIndex::retain_prefix)
    corpus = build_long_context(long_chars)
    p1 = corpus + "\nQuestion: Summarize the naming pattern of the functions above in 3 sentences."
    r1 = run_completion(base_url, p1, max_tokens=64)
    print(f"  [long turn 1 cold] prompt={r1['prompt_tok']} tok, pf={r1['prefill_ms']:.0f} ms, dec={r1['ms_per_rd']:.2f} ms/rd")

    # Evict/churn stores with another short batch so turn 2 restores from pcache disk or keeps prefix
    _ = run_completion(base_url, "List 10 prime numbers.", max_tokens=32)

    m_before_restore = fetch_metrics(base_url)
    p2 = p1 + "\nFollow-up: Which module index appears in Section 0010? Answer briefly."
    r2 = run_completion(base_url, p2, max_tokens=64)
    m_after_restore = fetch_metrics(base_url)
    d_r, seconds = plan_counters(m_before_restore, m_after_restore)
    d_p = seconds * 1000
    print(
        f"  [long turn 2 cont] prompt={r2['prompt_tok']} tok (cached={r2['cached_tok']}), "
        f"pf={r2['prefill_ms']:.0f} ms, dec={r2['ms_per_rd']:.2f} ms/rd, plan_host={d_p/d_r:.3f} ms/rd"
    )

    # Turn 3: fork slightly earlier in corpus
    p3 = corpus[:-2000] + "\nFork question: What return type do the process_segment functions use?"
    r3 = run_completion(base_url, p3, max_tokens=64)
    print(
        f"  [long turn 3 fork] prompt={r3['prompt_tok']} tok (cached={r3['cached_tok']}), "
        f"pf={r3['prefill_ms']:.0f} ms, dec={r3['ms_per_rd']:.2f} ms/rd"
    )
    return {"long_cont_plan_ms_per_rd": d_p / d_r, "long_prompt_tok": r1["prompt_tok"]}


def rank_zero(base_url, proc=Path("/proc")):
    # Match the local HTTP port to the actual Unix socket and its leader.
    url = urlsplit(base_url)
    if url.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("perf requires a local server URL")
    endpoints, workers = [], []
    for entry in proc.glob("[0-9]*/cmdline"):
        try:
            argv = os.fsdecode(entry.read_bytes()).split("\0")
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if len(argv) < 5:
            continue
        if argv[1:3] == ["ds41-http", "--socket"] and "--port" in argv:
            if argv[argv.index("--port")+1:][:1] == [str(url.port or 80)]:
                endpoints.append(argv[3])
        elif argv[1] == "ds41-serve" and Path(argv[2]).name == "rank0":
            workers.append((argv[3], entry.parent.name))
    pids = [pid for socket, pid in workers if socket in endpoints]
    if len(endpoints) != 1 or len(pids) != 1:
        raise ValueError("cannot identify exactly one local ds41 leader for perf")
    return pids[0]


def plan_share(report):
    # Self overhead is additive across distinct instantiated symbols.
    # An empty or unresolved perf report is not evidence for a zero share.
    samples = [(float(m[1]), m[2]) for line in report.splitlines()
               if (m := re.match(r"^\s*([0-9.]+)%\s+(.+)", line))]
    if not any("spark_engine" in symbol for _, symbol in samples):
        raise ValueError("no resolved engine samples in perf report")
    return sum(pct for pct, symbol in samples if "plan_verify_trees" in symbol)


def run_perf_gate(base_url: str, max_plan_pct: float) -> tuple[bool, float]:
    pid = rank_zero(base_url)
    print(f"\n=== [PERF GATE] Sampling main thread pid={pid} during prose decode ===")
    env = dict(os.environ, LC_ALL="C", DEBUGINFOD_URLS="")
    with tempfile.TemporaryDirectory(prefix="aging-guard-") as tmp:
        record = str(Path(tmp) / "perf.data")
        workload = ("import runpy,sys; g=runpy.run_path(sys.argv[1]); "
                    "g['run_completion'](sys.argv[2],g['PROMPTS']['prose'])")
        subprocess.run(["perf", "record", "-e", "cpu-clock", "-F", "999", "-g", "-t", pid,
                        "-o", record, "--", sys.executable, "-c", workload, __file__, base_url],
                       check=True, env=env, timeout=150)
        if pid != rank_zero(base_url):
            raise ValueError("leader changed while sampling")
        report = subprocess.check_output(
            ["perf", "report", "-i", record, "--stdio", "--no-call-graph",
             "--no-children", "--sort=symbol", "--percent-limit", "0"],
            text=True, env=env, timeout=60)
    plan_pct = plan_share(report)
    ok = plan_pct <= max_plan_pct
    print(f"  plan_verify_trees main-thread CPU share = {plan_pct:.2f}% (limit <= {max_plan_pct:.2f}%) -> {'PASS' if ok else 'FAIL'}")
    return ok, plan_pct


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--long-chars", type=int, default=160_000, help="Long-context aging prompt size in chars (~40K-50K tok)")
    ap.add_argument("--conc-rounds", type=int, default=2, help="Number of concurrent c4 aging batches")
    ap.add_argument("--max-drift-pct", type=float, default=6.0, help="Max allowed post-aging ms/rd increase (%%)")
    ap.add_argument("--max-plan-ms", type=float, default=1.0, help="Max allowed mean plan_verify_trees host ms/rd")
    ap.add_argument("--max-prose-ms", type=float, default=45.0, help="Hard TP3 ceiling for prose c1 ms/rd")
    ap.add_argument("--max-code-ms", type=float, help="Explicit hard code/structured ceiling in ms/rd, including wide drafts (default 58 for code and narrow drafts)")
    ap.add_argument("--strict-rounds", action="store_true", help="Enforce the original 58 ms/rd ceiling on wide drafts too")
    ap.add_argument("--perf-check", action="store_true", default=True)
    ap.add_argument("--no-perf-check", dest="perf_check", action="store_false")
    ap.add_argument("--max-plan-perf-pct", type=float, default=2.0)
    args = ap.parse_args()
    strict = args.strict_rounds or args.max_code_ms is not None
    if args.max_code_ms is None:
        args.max_code_ms = 58.0

    # Warm one short request so cold JIT/cache effects don't skew baseline
    _ = run_completion(args.url, "Say OK.", max_tokens=16)

    base_res, base_stats = measure_suite(args.url, "BASELINE")
    aging_info = run_aging_phase(args.url, args.long_chars, args.conc_rounds)
    post_res, post_stats = measure_suite(args.url, "POST-AGING")

    failures = []
    print("\n=== [GATE SUMMARY] ===")
    for name in ("prose", "structured", "code"):
        b = base_res[name]["ms_per_rd"]
        p = post_res[name]["ms_per_rd"]
        drift = ((p - b) / b * 100.0) if b > 0 else 0.0
        ceil = args.max_prose_ms if name == "prose" else args.max_code_ms
        token_drift = 100 * (base_res[name]["tps"] / post_res[name]["tps"] - 1)
        print(f"  {name} ms/token drift={token_drift:+.2f}%")
        if token_drift > args.max_drift_pct:
            failures.append(f"{name} ms/token drifted {token_drift:+.2f}%")
        ok_drift = max(drift, token_drift) <= args.max_drift_pct
        wide = name == "structured" and wide_sample(base_res[name]) and wide_sample(post_res[name])
        limit = f"ceil <= {ceil:.1f} ms/rd"
        if wide:
            print(f"  structured legacy {p:.3f} ms/rd vs {ceil:g} -> {'PASS' if p <= ceil else 'FAIL'} (enforced={strict})")
            try:
                delivery = check_wide(args.url, base_res[name], post_res[name])
            except (ValueError, KeyError, TypeError, OSError) as exc:
                print(f"DELIVERY GATE INCOMPLETE: {exc}", file=sys.stderr)
                return 2
            failures.extend(delivery)
            limit = (limit + " and " if strict else "") + "256-token delivery"
            ok_drift = ok_drift and not delivery
        ok_ceil = (wide and not strict) or p <= ceil
        status = "PASS" if (ok_drift and ok_ceil) else "FAIL"
        print(
            f"  {name:10s}: base={b:5.2f} ms/rd -> post={p:5.2f} ms/rd "
            f"(drift={drift:+5.2f}%, limit <= +{args.max_drift_pct:.1f}%, {limit}) -> {status}"
        )
        if drift > args.max_drift_pct:
            failures.append(f"{name} ms/rd drifted {drift:+.2f}% (> +{args.max_drift_pct:.1f}%)")
        if not ok_ceil:
            failures.append(f"{name} post-aging {p:.2f} ms/rd exceeded ceiling {ceil:.1f} ms/rd")

    for tag, val in [
        ("baseline plan_host_ms/rd", base_stats["plan_host_ms_per_rd"]),
        ("post-aging plan_host_ms/rd", post_stats["plan_host_ms_per_rd"]),
        ("baseline plan_host_ewma_ms", base_stats["plan_host_ewma_ms"]),
        ("post-aging plan_host_ewma_ms", post_stats["plan_host_ewma_ms"]),
    ]:
        ok = 0 <= val <= args.max_plan_ms
        print(f"  {tag:28s}: {val:.3f} ms/rd (limit <= {args.max_plan_ms:.2f}) -> {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"{tag} {val:.3f} ms/rd > {args.max_plan_ms:.2f}")

    if args.perf_check:
        try:
            ok_perf, pct = run_perf_gate(args.url, args.max_plan_perf_pct)
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            print(f"PERF GATE INCOMPLETE: {exc}", file=sys.stderr)
            for failure in failures:
                print(f"  - {failure}", file=sys.stderr)
            return 2
        if not ok_perf:
            failures.append(f"perf plan_verify_trees CPU share {pct:.2f}% > {args.max_plan_perf_pct:.2f}%")

    if failures:
        print("\nAGING GUARD FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print(f"\nAGING GUARD PASSED (long_prompt={aging_info['long_prompt_tok']} tok, all gates green)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
