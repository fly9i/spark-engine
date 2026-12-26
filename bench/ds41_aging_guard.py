#!/usr/bin/env python3
"""Stateful / aging decode regression guard for spark-engine (DS41 TP3 / TP2).

Catches performance regressions that fresh-restart benchmarks miss:
  1. Baseline decode check (prose, structured, code) recording ms/rd, tok/s, and
     engine-reported `spark_decode_plan_host_*` / `spark_engram_dist_*` metrics.
  2. Aging phase: concurrent generation + long-context (default 48K) multi-turn
     continue & fork to exercise stores, KV pool, pcache restore, HistoryIndex
     retain_prefix, GlobalLookupRing, and distributed Engram cache.
  3. Post-aging decode re-check with hard pass/fail gates:
       - ms/rd drift <= max_drift_pct (default 6%) and within absolute ceilings
       - plan_verify_trees mean host CPU < max_plan_ms (default 1.0 ms/rd)
       - optional `perf` main-thread gate: plan_verify_trees CPU share < 2.0%

Usage:
  python3 bench/ds41/aging_guard.py [--url http://127.0.0.1:8888] [--perf-check]
"""
import argparse
import concurrent.futures
import json
import os
import re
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


def run_completion(base_url: str, prompt: str, max_tokens: int = 256, effort: str = "none") -> dict:
    body = json.dumps({
        "model": "DeepSeek-V4.1-Flash-1214",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "reasoning_effort": effort,
        "stream": False,
    }).encode()
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode())
    wall_s = time.perf_counter() - t0
    timing = data.get("glm53_timing") or {}
    usage = data.get("usage") or {}
    tok = int(usage.get("completion_tokens") or 0)
    dec_ms = float(timing.get("decode_ms") or 0.0)
    rounds = max(1, int(timing.get("rounds") or 1))
    return {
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
    d_rounds = max(1.0, m1.get("spark_decode_rounds_total", 0.0) - m0.get("spark_decode_rounds_total", 0.0))
    d_plan_s = m1.get("spark_decode_plan_host_seconds_total", 0.0) - m0.get("spark_decode_plan_host_seconds_total", 0.0)
    d_zero = m1.get("spark_engram_dist_zero_rpc_calls_total", 0.0) - m0.get("spark_engram_dist_zero_rpc_calls_total", 0.0)
    d_rem = m1.get("spark_engram_dist_remote_rows_total", 0.0) - m0.get("spark_engram_dist_remote_rows_total", 0.0)
    stats = {
        "plan_host_ms_per_rd": (d_plan_s * 1000.0) / d_rounds,
        "plan_host_ewma_ms": m1.get("spark_decode_plan_host_ewma_ms", 0.0),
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
    d_r = max(1.0, m_after_restore.get("spark_decode_rounds_total", 0.0) - m_before_restore.get("spark_decode_rounds_total", 0.0))
    d_p = (m_after_restore.get("spark_decode_plan_host_seconds_total", 0.0) - m_before_restore.get("spark_decode_plan_host_seconds_total", 0.0)) * 1000.0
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


def run_perf_gate(base_url: str, max_plan_pct: float) -> tuple[bool, float]:
    try:
        pid = subprocess.check_output("pgrep -f 'ds41-serve ' | head -n1", shell=True, text=True).strip()
    except subprocess.CalledProcessError:
        pid = ""
    if not pid:
        print("\n=== [PERF GATE] Skipped (local ds41-serve PID not found) ===")
        return True, 0.0

    perf_file = "/tmp/aging_guard_perf.data"
    print(f"\n=== [PERF GATE] Sampling main thread pid={pid} during prose decode ===")
    cmd = [
        "perf", "record", "-e", "cpu-clock", "-F", "999", "-g", "-t", pid, "-o", perf_file, "--",
        sys.executable, "-c",
        (
            "import json, urllib.request; "
            f"body = json.dumps({{'model':'DeepSeek-V4.1-Flash-1214','messages':[{{'role':'user','content':{PROMPTS['prose']!r}}}],"
            "'max_tokens':256,'temperature':0.0,'top_p':1.0,'reasoning_effort':'none','stream':False}).encode(); "
            f"req = urllib.request.Request('{base_url}/v1/chat/completions', data=body, headers={{'Content-Type':'application/json'}}); "
            "urllib.request.urlopen(req, timeout=120).read()"
        ),
    ]
    subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rep = subprocess.check_output(
        ["perf", "report", "-i", perf_file, "--stdio", "--no-call-graph", "--sort=symbol"],
        text=True,
        stderr=subprocess.DEVNULL,
    )
    try:
        os.remove(perf_file)
    except OSError:
        pass

    plan_pct = 0.0
    for line in rep.splitlines():
        if "plan_verify_trees" in line:
            m = re.match(r"\s*([0-9.]+)%", line)
            if m:
                plan_pct = max(plan_pct, float(m.group(1)))
    ok = plan_pct <= max_plan_pct
    print(f"  plan_verify_trees main-thread CPU share = {plan_pct:.2f}% (limit <= {max_plan_pct:.2f}%) -> {'PASS' if ok else 'FAIL'}")
    return ok, plan_pct


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--long-chars", type=int, default=160_000, help="Long-context aging prompt size in chars (~40K-50K tok)")
    ap.add_argument("--conc-rounds", type=int, default=2, help="Number of concurrent c4 aging batches")
    ap.add_argument("--max-drift-pct", type=float, default=6.0, help="Max allowed post-aging ms/rd increase (%)")
    ap.add_argument("--max-plan-ms", type=float, default=1.0, help="Max allowed mean plan_verify_trees host ms/rd")
    ap.add_argument("--max-prose-ms", type=float, default=45.0, help="Hard TP3 ceiling for prose c1 ms/rd")
    ap.add_argument("--max-code-ms", type=float, default=58.0, help="Hard TP3 ceiling for code/structured c1 ms/rd")
    ap.add_argument("--perf-check", action="store_true", default=True)
    ap.add_argument("--no-perf-check", dest="perf_check", action="store_false")
    ap.add_argument("--max-plan-perf-pct", type=float, default=2.0)
    args = ap.parse_args()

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
        ok_drift = drift <= args.max_drift_pct
        ok_ceil = p <= ceil
        status = "PASS" if (ok_drift and ok_ceil) else "FAIL"
        print(
            f"  {name:10s}: base={b:5.2f} ms/rd -> post={p:5.2f} ms/rd "
            f"(drift={drift:+5.2f}%, limit <= +{args.max_drift_pct:.1f}%, ceil <= {ceil:.1f}) -> {status}"
        )
        if not ok_drift:
            failures.append(f"{name} ms/rd drifted {drift:+.2f}% (> +{args.max_drift_pct:.1f}%)")
        if not ok_ceil:
            failures.append(f"{name} post-aging {p:.2f} ms/rd exceeded ceiling {ceil:.1f} ms/rd")

    for tag, val in [
        ("baseline plan_host_ms/rd", base_stats["plan_host_ms_per_rd"]),
        ("post-aging plan_host_ms/rd", post_stats["plan_host_ms_per_rd"]),
    ]:
        ok = val <= args.max_plan_ms
        print(f"  {tag:28s}: {val:.3f} ms/rd (limit <= {args.max_plan_ms:.2f}) -> {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"{tag} {val:.3f} ms/rd > {args.max_plan_ms:.2f}")

    if args.perf_check:
        ok_perf, pct = run_perf_gate(args.url, args.max_plan_perf_pct)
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
