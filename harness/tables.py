#!/usr/bin/env python3
"""Excel-friendly tables from the csv that measure.py writes (i.e. from git tags).

Writes, next to the input csv (results/table_<stem>_*.csv with the "loc-" dropped):
  new_loc  - mean new lines per step (30 rows) x treatment, plus N
  pct      - mean % of the trial's new code per step (blank for T7 until it finishes all 30 steps)
  totals   - per domain and overall: mean / min / max over trials that finished that scope

Usage:
  python harness/measure.py --fetch --prefix codex-low
  python harness/tables.py results/loc-codex-low.csv
"""
import argparse, csv
from collections import defaultdict
from pathlib import Path

T = range(1, 8)
DOMAINS = [(1, "marketing"), (2, "telco"), (3, "nasa93")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    a = ap.parse_args()
    src = Path(a.csv)
    rows = list(csv.DictReader(src.open()))
    steps_per_domain = max(int(r["skill_idx"]) for r in rows)
    n_steps = steps_per_domain * len(DOMAINS)

    loc, pct, trials, names = defaultdict(list), defaultdict(list), defaultdict(set), {}
    per_trial = defaultdict(lambda: defaultdict(int))
    steps_done = defaultdict(lambda: defaultdict(int))
    for r in rows:
        t, tr, d = int(r["treatment"]), r["trial"], int(r["domain"])
        st = (d - 1) * steps_per_domain + int(r["skill_idx"])
        names[st] = (r["domain_key"], r["skill"])
        loc[(t, st)].append(int(r["new_loc"]))
        trials[t].add(tr)
        for key in (d, "all"):
            per_trial[(t, key)][tr] += int(r["new_loc"])
            steps_done[(t, key)][tr] += 1
    # % of trial only for trials that finished all steps
    for r in rows:
        t, tr = int(r["treatment"]), r["trial"]
        if steps_done[(t, "all")][tr] == n_steps:
            st = (int(r["domain"]) - 1) * steps_per_domain + int(r["skill_idx"])
            pct[(t, st)].append(float(r["pct_of_trial"]))

    avg = lambda v: sum(v) / len(v)
    cell = lambda v, nd: round(avg(v), nd) if v else ""
    stem = src.stem.removeprefix("loc-") if hasattr(str, "removeprefix") else src.stem[4:]
    out = lambda kind: src.parent / f"table_{stem}_{kind}.csv"
    hdr = ["step", "domain", "skill"] + [f"T{t}" for t in T]

    with out("new_loc").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        for st in range(1, n_steps + 1):
            w.writerow([st, *names.get(st, ("", ""))] + [cell(loc[(t, st)], 1) for t in T])
        w.writerow(["", "", "N (trials)"] + [len(trials[t]) or "" for t in T])

    with out("pct").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(hdr)
        for st in range(1, n_steps + 1):
            w.writerow([st, *names.get(st, ("", ""))] + [cell(pct[(t, st)], 2) for t in T])
        w.writerow(["", "", "N (finished trials)"] +
                   [sum(1 for tr in trials[t] if steps_done[(t, "all")][tr] == n_steps) or "" for t in T])

    with out("totals").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scope"] + [f"T{t} {s}" for t in T for s in ("mean", "min", "max")])
        for key, label, need in [(d, k, steps_per_domain) for d, k in DOMAINS] + [("all", "total", n_steps)]:
            cells = []
            for t in T:
                v = [x for tr, x in per_trial[(t, key)].items() if steps_done[(t, key)][tr] == need]
                cells += [round(avg(v), 1), min(v), max(v)] if v else ["", "", ""]
            w.writerow([label] + cells)
        w.writerow(["N (trials)"] + [x for t in T for x in (len(trials[t]) or "", "", "")])

    for kind in ("new_loc", "pct", "totals"):
        print(f"Wrote {out(kind)}")


if __name__ == "__main__":
    main()
