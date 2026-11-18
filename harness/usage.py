#!/usr/bin/env python3
"""Summarise a pilot log and extrapolate to the full experiment.
  python harness/usage.py results/logs/treatment2-trial1.jsonl
"""
import json, sys

recs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
n = len(recs)
secs = sum(r.get("seconds") or 0 for r in recs)
cost = sum(r.get("cost_usd_est") or 0 for r in recs)
ok = sum(bool(r.get("demo_ok")) for r in recs)
per_step_s, per_step_c = secs / n, cost / n
print(f"steps logged      : {n}  (demo ok: {ok}/{n})")
print(f"per step          : {per_step_s/60:.1f} min, ~${per_step_c:.2f} API-price estimate")
for label, steps in [("one trial (30 steps)", 30), ("one treatment (10 trials)", 300), ("your share (2 treatments)", 600)]:
    print(f"{label:26s}: {steps*per_step_s/3600:5.1f} h, ~${steps*per_step_c:6.0f} API-price estimate")
print("On a Claude plan you are not billed this; it shows how fast you will burn your usage limit.")
