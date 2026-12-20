#!/usr/bin/env python3
"""Resume resultados JSONL do benchmark local de roteamento."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def percentile(values, p):
    return sorted(values)[max(0, math.ceil(len(values) * p) - 1)] if values else None


def summarize(rows):
    valid = [r for r in rows if r["decision"] is not None]
    out = {"cases": len(rows), "valid": len(valid), "invalid": len(rows) - len(valid)}
    out["tier_accuracy"] = round(sum(r["decision"]["tier"] == r["expected"]["tier"] for r in rows if r["decision"]) / len(rows), 3) if rows else None
    for field in ("skills", "tool_groups"):
        tp = fp = fn = exact = 0
        for r in rows:
            expected = set(r["expected"][field])
            actual = set(r["decision"][field]) if r["decision"] else set()
            tp += len(expected & actual)
            fp += len(actual - expected)
            fn += len(expected - actual)
            exact += actual == expected and r["decision"] is not None
        out[field] = {"precision": round(tp / (tp + fp), 3) if tp + fp else None,
                      "recall": round(tp / (tp + fn), 3) if tp + fn else None,
                      "exact": exact, "false_positive": fp, "false_negative": fn}
    latency = [r["latency_ms"] for r in rows]
    cached = [r["cache_ms"] for r in rows if r["cache_hit"] and r["cache_ms"] is not None]
    out["latency_ms"] = {"p50": median(latency) if latency else None, "p95": percentile(latency, .95)}
    out["cache_ms"] = {"hits": len(cached), "p50": median(cached) if cached else None, "p95": percentile(cached, .95)}
    out["mismatches"] = [{"id": r["id"], "expected": r["expected"], "decision": r["decision"]}
                         for r in rows if r["decision"] is None or
                         r["decision"]["tier"] != r["expected"]["tier"] or
                         any(set(r["decision"][f]) != set(r["expected"][f]) for f in ("skills", "tool_groups"))]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.report.read_text().splitlines() if line.strip()]
    print(json.dumps(summarize(rows), ensure_ascii=False, indent=2))
