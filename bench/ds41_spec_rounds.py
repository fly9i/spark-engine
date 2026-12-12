#!/usr/bin/env python3
"""Summarize DS41_SPEC_LOG, counting the shared wall clock once per speculative round.

Use finalized logs. The token rate here excludes prefill, request scheduling,
streaming and gaps between rounds. Use decode_bench.py for end-to-end comparisons.
"""
import argparse
from collections import defaultdict
import itertools
import json
import statistics


def rounds(lines):
    records = map(json.loads, lines)
    for first in records:
        b = first["b"]
        if not isinstance(b, int) or b < 1:
            raise ValueError("invalid batch size")
        group = [first, *itertools.islice(records, b - 1)]
        if len(group) != b or any(
            (r["b"], r["rows"], r["ms"]) != (b, first["rows"], first["ms"])
            for r in group
        ):
            raise ValueError(f"partial or inconsistent round near {first.get('ts')}")
        yield b, first["rows"], first["ms"], sum(1 + r["k"] for r in group)


def report(path):
    buckets = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for b, n, ms, emitted in rounds(f):
            buckets[b, n].append((ms, emitted))
            buckets[b, 0].append((ms, emitted))
    for (b, n), rows in sorted(buckets.items()):
        times, counts = zip(*rows)
        yield {
            "log": path, "batch": b, "rows": n or "all", "rounds": len(rows),
            "median_ms": round(statistics.median(times), 3),
            "tokens_per_round": round(statistics.mean(counts), 3),
            "tokens_per_compute_s": round(1000 * sum(counts) / sum(times), 2) if sum(times) else None,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+")
    for filename in parser.parse_args().logs:
        for result in report(filename):
            print(json.dumps(result))
