#!/usr/bin/env python3
import json, re, sys
from collections import Counter
from datetime import datetime


def pct(sorted_vals, p):
    if not sorted_vals:
        return float("nan")
    i = min(int(len(sorted_vals) * p / 100), len(sorted_vals) - 1)
    return sorted_vals[i]


for path in sys.argv[1:]:
    html = open(path).read()
    m = re.search(r"const rawData = (\[.*?\]);", html, re.S)
    if not m:
        print(f"{path}: no rawData")
        continue
    data = json.loads(m.group(1))
    lats = sorted(x["latency"] / 1e6 for x in data)
    errs = [x for x in data if x["status"] != "OK"]
    d0 = datetime.fromisoformat(min(x["timestamp"] for x in data))
    d1 = datetime.fromisoformat(max(x["timestamp"] for x in data))
    dur = (d1 - d0).total_seconds() or 1e-9
    print(f"== {path}")
    print(f"   n={len(data)} dur={dur:.1f}s rps={len(data)/dur:.1f} err={len(errs)} ({100*len(errs)/len(data):.2f}%)")
    print(f"   p50={pct(lats,50):.1f} p90={pct(lats,90):.1f} p95={pct(lats,95):.1f} p99={pct(lats,99):.1f} max={lats[-1]:.1f} ms")
    if errs:
        print(f"   errors: {Counter(e['status'] for e in errs).most_common(3)}")
