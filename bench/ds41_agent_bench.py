#!/usr/bin/env python3
"""Realistic long-context Agent benchmark for DS41 (T=1.0 / T=0, >16K history lookup, pcache fork TTFT).

Verifies deterministic exact output hashes (even at T=1.0 with fixed seed via Gumbel-max sampling)
alongside tok/s, ms/rd, tok/rd, and pcache fork restore TTFT.
"""
import argparse, hashlib, json, os, sys, time, urllib.request

def post_chat(url, messages, max_tokens=256, temperature=1.0, seed=42, reasoning_effort="none", stream=True):
    body = {
        "model": "DeepSeek-V4.1-Flash-1214",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": stream,
        "stream_options": {"include_usage": True},
    }
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    text_parts = []
    reason_parts = []
    usage = None
    timing = None
    with urllib.request.urlopen(req, timeout=300) as r:
        if not stream:
            data = json.loads(r.read().decode())
            t1 = time.perf_counter()
            msg = data["choices"][0]["message"]
            txt = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
            usage = data.get("usage")
            timing = data.get("glm53_timing")
            return {
                "text": txt,
                "sha256": hashlib.sha256(txt.encode()).hexdigest()[:16],
                "ttft_ms": (timing or {}).get("prefill_ms", (t1 - t0) * 1000.0),
                "total_ms": (t1 - t0) * 1000.0,
                "usage": usage,
                "timing": timing,
            }
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                break
            obj = json.loads(payload)
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("glm53_timing"):
                timing = obj["glm53_timing"]
            choices = obj.get("choices") or []
            if choices:
                d = choices[0].get("delta") or {}
                rc = d.get("reasoning_content")
                cc = d.get("content")
                if (rc or cc) and ttft is None:
                    ttft = (time.perf_counter() - t0) * 1000.0
                if rc:
                    reason_parts.append(rc)
                if cc:
                    text_parts.append(cc)
    t1 = time.perf_counter()
    full_txt = "".join(reason_parts) + "|||" + "".join(text_parts)
    ctok = (usage or {}).get("completion_tokens", 0)
    ptok = (usage or {}).get("prompt_tokens", 0)
    dec_ms = (timing or {}).get("decode_ms") or max(1.0, (t1 - t0) * 1000.0 - (ttft or 0.0))
    rounds = (timing or {}).get("rounds", 0)
    tps = (ctok / (dec_ms / 1000.0)) if ctok > 0 and dec_ms > 0 else 0.0
    ms_rd = (dec_ms / rounds) if rounds > 0 else 0.0
    tok_rd = (ctok / rounds) if rounds > 0 else 0.0
    return {
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "ttft_ms": round(ttft or 0.0, 1),
        "prefill_ms": round((timing or {}).get("prefill_ms", 0.0), 1),
        "decode_ms": round(dec_ms, 1),
        "rounds": rounds,
        "tps": round(tps, 1),
        "ms_rd": round(ms_rd, 2),
        "tok_rd": round(tok_rd, 2),
        "prefix_hit": (timing or {}).get("prefix_hit_tokens", 0),
        "sha256": hashlib.sha256(full_txt.encode()).hexdigest()[:16],
    }

def load_source_chunks(root):
    # Read real Rust source files so tokenization and repetition match real coding agent sessions.
    files = [
        "engine-rs/src/ds41/lookup.rs",
        "engine-rs/src/ds41/tree.rs",
        "engine-rs/src/ds41/vision.rs",
        "engine-rs/src/ds41/pcache.rs",
        "engine-rs/src/ds41/mem.rs",
        "engine-rs/src/ds41/profile.rs",
        "engine-rs/src/ds41/engram.rs",
        "engine-rs/src/ds41/serve.rs",
    ]
    parts = []
    for rel in files:
        p = os.path.join(root, rel)
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8", errors="replace") as f:
                parts.append(f"=== FILE: {rel} ===\n{f.read()}\n")
    return parts

def build_context_with_early_target(parts, filler_chars=80000):
    # Place lookup.rs + tree.rs FIRST (at offset ~0), then >80K chars (~25K+ tokens) of other source files
    # so the target code is well outside the legacy 16,384-token lookup window!
    early = parts[0] + "\n" + parts[1]
    filler = "\n".join(parts[2:])
    while len(filler) < filler_chars:
        filler += "\n// --- additional module context ---\n" + parts[-1]
    return early + "\n" + filler[:filler_chars]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--root", default=".")
    ap.add_argument("--save", default="")
    ap.add_argument("--compare", default="")
    args = ap.parse_args()

    parts = load_source_chunks(args.root)
    ctx_30k = build_context_with_early_target(parts, filler_chars=96000)

    # Warm-up 1 short call
    post_chat(args.url, [{"role": "user", "content": "Say ok."}], max_tokens=8, temperature=0.0, seed=1)

    results = {}

    # 1. T=0 long-history (>25K back) code reproduction & edit
    q_copy = (
        ctx_30k
        + "\n\nTask: From the FIRST file (`engine-rs/src/ds41/lookup.rs`) at the very beginning of the context above, "
          "reproduce the complete `find_ngram_continuation` and `apply_lookup_capped` functions verbatim, "
          "except change the default `override_p` comment to mention 'dynamic threshold'. Output only the Rust code."
    )
    r1 = post_chat(args.url, [{"role": "user", "content": q_copy}], max_tokens=512, temperature=0.0, seed=42, reasoning_effort="none")
    results["t0_long_copy"] = r1
    print(f"[t0_long_copy  ] ptok={r1['prompt_tokens']:6d} out={r1['completion_tokens']:3d} "
          f"tps={r1['tps']:6.1f} ms/rd={r1['ms_rd']:5.2f} tok/rd={r1['tok_rd']:5.2f} ttft={r1['ttft_ms']:6.1f}ms sha={r1['sha256']}")

    # 2. T=1.0 (agent sampling!) long-history (>25K back) code edit
    q_t1_edit = (
        ctx_30k
        + "\n\nTask: From the FIRST file (`engine-rs/src/ds41/lookup.rs`) at the very beginning of the context above, "
          "output the verbatim code of `fastpath_draft` and `find_lookup_branch` with a brief doc comment above each."
    )
    r2 = post_chat(args.url, [{"role": "user", "content": q_t1_edit}], max_tokens=512, temperature=1.0, seed=42, reasoning_effort="none")
    results["t1_code_edit"] = r2
    print(f"[t1_code_edit  ] ptok={r2['prompt_tokens']:6d} out={r2['completion_tokens']:3d} "
          f"tps={r2['tps']:6.1f} ms/rd={r2['ms_rd']:5.2f} tok/rd={r2['tok_rd']:5.2f} ttft={r2['ttft_ms']:6.1f}ms sha={r2['sha256']}")

    # 3. T=1.0 thinking mode (real agent traffic: reasoning + quoting code/file paths)
    q_think = (
        ctx_30k
        + "\n\nTask: Analyze `find_ngram_continuation` in `engine-rs/src/ds41/lookup.rs`, explain its time complexity, "
          "and then reproduce the exact loop body (`for end in (lo..hlen).rev() ...`) verbatim in a Rust block."
    )
    r3 = post_chat(args.url, [{"role": "user", "content": q_think}], max_tokens=512, temperature=1.0, seed=123, reasoning_effort="medium")
    results["t1_thinking"] = r3
    print(f"[t1_thinking   ] ptok={r3['prompt_tokens']:6d} out={r3['completion_tokens']:3d} "
          f"tps={r3['tps']:6.1f} ms/rd={r3['ms_rd']:5.2f} tok/rd={r3['tok_rd']:5.2f} ttft={r3['ttft_ms']:6.1f}ms sha={r3['sha256']}")

    # 4. Pcache fork TTFT test (shared ~32K prefix + branch A -> branch B -> branch C)
    # Branch A establishes store KV + NVMe pcache segments; Branch B forks right after shared prefix!
    shared_prefix = build_context_with_early_target(parts, filler_chars=120000)
    r4a = post_chat(args.url, [{"role": "user", "content": shared_prefix + "\n\nQuestion A: Reply with only the word ALPHA."}],
                    max_tokens=16, temperature=0.0, seed=7, reasoning_effort="none")
    time.sleep(0.5)
    r4b = post_chat(args.url, [{"role": "user", "content": shared_prefix + "\n\nQuestion B: Reply with only the word BETA."}],
                    max_tokens=16, temperature=0.0, seed=7, reasoning_effort="none")
    time.sleep(0.5)
    r4c = post_chat(args.url, [{"role": "user", "content": shared_prefix + "\n\nQuestion C: Reply with only the word GAMMA."}],
                    max_tokens=16, temperature=0.0, seed=7, reasoning_effort="none")
    results["pcache_fork_a"] = r4a
    results["pcache_fork_b"] = r4b
    results["pcache_fork_c"] = r4c
    print(f"[pcache_fork_a ] ptok={r4a['prompt_tokens']:6d} hit={r4a['prefix_hit']:6d} ttft={r4a['ttft_ms']:6.1f}ms prefill={r4a['prefill_ms']:6.1f}ms sha={r4a['sha256']}")
    print(f"[pcache_fork_b ] ptok={r4b['prompt_tokens']:6d} hit={r4b['prefix_hit']:6d} ttft={r4b['ttft_ms']:6.1f}ms prefill={r4b['prefill_ms']:6.1f}ms sha={r4b['sha256']}")
    print(f"[pcache_fork_c ] ptok={r4c['prompt_tokens']:6d} hit={r4c['prefix_hit']:6d} ttft={r4c['ttft_ms']:6.1f}ms prefill={r4c['prefill_ms']:6.1f}ms sha={r4c['sha256']}")

    if args.save:
        with open(args.save, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved baseline to {args.save}")

    if args.compare:
        with open(args.compare) as f:
            base = json.load(f)
        print("\n=== COMPARISON vs BASELINE ===")
        all_sha_ok = True
        for k, cur in results.items():
            b = base.get(k)
            if not b:
                continue
            sha_ok = (cur["sha256"] == b["sha256"])
            all_sha_ok &= sha_ok
            if k.startswith("pcache_fork"):
                print(f"  {k:15s}: TTFT {b['ttft_ms']:6.1f} -> {cur['ttft_ms']:6.1f} ms ({cur['ttft_ms']-b['ttft_ms']:+6.1f} ms), sha_exact={sha_ok}")
            else:
                pct = (cur["tps"] / b["tps"] - 1.0) * 100.0 if b["tps"] > 0 else 0.0
                print(f"  {k:15s}: {b['tps']:6.1f} -> {cur['tps']:6.1f} tok/s ({pct:+5.1f}%), "
                      f"tok/rd {b['tok_rd']:4.2f}->{cur['tok_rd']:4.2f}, ms/rd {b['ms_rd']:5.2f}->{cur['ms_rd']:5.2f}, sha_exact={sha_ok}")
        if not all_sha_ok:
            print("ERROR: SHA MISMATCH DETECTED!")
            sys.exit(1)

if __name__ == "__main__":
    main()
