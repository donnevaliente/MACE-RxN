#!/usr/bin/env python3
"""summarize_eval.py - compact view of eval_results.json for the manuscript: every numeric leaf down to depth 3 per
model and set, skipping the per-config_type and per-reaction breakdowns (those are listed by name only).
Usage: python summarize_eval.py [eval_results.json] [model ...]"""
import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "eval_results.json"
R = json.load(open(path))
models = sys.argv[2:] or list(R)
SKIP = {"by_config_type", "path", "elements"}


def walk(d, pre, depth, out):
    for k, v in d.items():
        if k in SKIP:
            continue
        p = f"{pre}.{k}" if pre else k
        if isinstance(v, dict):
            if depth < 3 and len(v) < 40:
                walk(v, p, depth + 1, out)
            else:
                out.append(f"{p}: <{len(v)} keys: {', '.join(list(v)[:12])}{' ...' if len(v) > 12 else ''}>")
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append(f"{p}={v}")
        elif isinstance(v, str) and depth == 0:
            out.append(f"{p}={v}")


for m in models:
    if m not in R:
        print(f"## {m}: missing"); continue
    out = []
    walk(R[m], "", 0, out)
    print(f"## {m}")
    print("  " + " | ".join(out))
