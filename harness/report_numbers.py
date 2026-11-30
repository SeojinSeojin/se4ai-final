#!/usr/bin/env python3
"""Every number and `same` verdict in the report, from the csv that measure.py writes (i.e. from git tags).

Prints the report's comparisons and writes:
  results/same_tables/<prefix>_*.csv   totals, early-vs-late halves, reuse, library, transfer
  figures/t<T>.dat                      step curves read by figures/new-lines-by-step.tex (T1-T6)

Usage:
  python harness/measure.py --prefix codex-low
  python harness/report_numbers.py results/loc-codex-low.csv
"""
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT
from stats import same

D = (1, 2, 3)
NAMES = {1: "marketing", 2: "telco", 3: "nasa93"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    a = ap.parse_args()
    src = Path(a.csv)
    stem = src.stem[4:] if src.stem.startswith("loc-") else src.stem
    rows = list(csv.DictReader(src.open()))

    L = defaultdict(dict)  # (t, trial) -> {(d, s): new_loc}
    for r in rows:
        L[(int(r["treatment"]), int(r["trial"]))][(int(r["domain"]), int(r["skill_idx"]))] = int(r["new_loc"])
    T = sorted({t for t, _ in L})

    def trials(t, need):
        return [r for (tt, r), v in L.items() if tt == t and all(k in v for k in need)]

    def dom(d):
        return [(d, s) for s in range(1, 11)]

    def tot(t, d=None, steps=range(1, 11)):
        need = dom(d) if d else [k for dd in D for k in dom(dd)]
        return [sum(L[(t, r)][(dd, s)] for dd in ([d] if d else D) for s in steps) for r in trials(t, need)]

    def verdict(x, y):
        if same(x, y):
            return "same"
        return "up" if median(y) > median(x) else "down"

    out = ROOT / "results" / "same_tables"
    out.mkdir(parents=True, exist_ok=True)

    def write(name, hdr, body):
        with (out / f"{stem}_{name}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(hdr)
            w.writerows(body)
        print(f"\n== {name}")
        for b in [hdr] + body:
            print("  " + "  ".join(str(x) for x in b))

    # totals (Table: new lines per domain, median over trials)
    body = []
    for t in T:
        cells = [median(tot(t, d)) if tot(t, d) else "" for d in D]
        body.append([f"T{t}", len(trials(t, [])), *cells, median(tot(t)) if tot(t) else ""])
    write("totals", ["T", "N", *[NAMES[d] for d in D], "all30"], body)

    # early (steps 1-5) vs late (6-10) within a domain; one-trial treatments compare step values
    body = []
    for t in T:
        for d in D:
            tr = trials(t, dom(d))
            if not tr:
                continue
            if len(tr) == 1:
                x = [L[(t, tr[0])][(d, s)] for s in range(1, 6)]
                y = [L[(t, tr[0])][(d, s)] for s in range(6, 11)]
                body.append([f"T{t}", NAMES[d], 1, sum(x), sum(y), "n/a (one trial)"])
                continue
            x, y = tot(t, d, range(1, 6)), tot(t, d, range(6, 11))
            body.append([f"T{t}", NAMES[d], len(tr), median(x), median(y), verdict(x, y)])
    write("early_vs_late", ["T", "domain", "N", "median 1-5", "median 6-10", "same"], body)

    # reuse vs no reuse, per library
    body = []
    for a_, b_ in ((1, 2), (3, 4), (5, 6)):
        if a_ not in T or b_ not in T:
            continue
        for d in (*D, None):
            x, y = tot(a_, d), tot(b_, d)
            body.append([f"T{a_} vs T{b_}", NAMES.get(d, "all30"), median(x), median(y),
                         f"{100 * (1 - median(y) / median(x)):.1f}", same(x, y)])
        s1 = lambda t: mean(L[(t, r)][(1, 1)] for r in trials(t, [(1, 1)]))
        body.append([f"T{a_} vs T{b_}", "step 1 (mean ratio)", "", "", f"{s1(b_) / s1(a_):.2f}", ""])
    write("reuse", ["pair", "scope", "median no-reuse", "median reuse", "% less", "same"], body)

    # library, all 30 steps
    body = [[f"T{x} vs T{y}", median(tot(x)), median(tot(y)), same(tot(x), tot(y))]
            for x, y in ((1, 3), (1, 5), (3, 5), (2, 4), (2, 6), (4, 6)) if x in T and y in T]
    write("library", ["pair", "median a", "median b", "same"], body)

    # transfer: domain 2/3 totals vs domain 1
    body = []
    for t in T:
        for d in (2, 3):
            x, y = tot(t, 1), tot(t, d)
            if not x or not y:
                continue
            if len(trials(t, dom(1))) == 1:
                x = [L[(t, trials(t, dom(1))[0])][(1, s)] for s in range(1, 11)]
                y = [L[(t, trials(t, dom(d))[0])][(d, s)] for s in range(1, 11)]
                body.append([f"T{t}", f"{NAMES[d]} vs marketing", sum(x), sum(y), f"{sum(y) / sum(x):.2f}",
                             f"{same(x, y)} (step values, one trial)"])
                continue
            body.append([f"T{t}", f"{NAMES[d]} vs marketing", median(x), median(y),
                         f"{median(y) / median(x):.2f}", same(x, y)])
    write("transfer", ["T", "scope", "median d1", "median d", "ratio", "same"], body)

    # trial-to-trial spread: whole-trial totals and single steps
    body = []
    for t in T:
        v = tot(t)
        if len(v) < 2:
            continue
        m, sd = mean(v), stdev(v)
        steps = [[L[(t, r)][(d, s)] for r in trials(t, [])] for d in D for s in range(1, 11)]
        cvs = [100 * stdev(x) / mean(x) for x in steps if len(x) > 1 and mean(x)]
        body.append([f"T{t}", len(v), round(m), round(sd), f"{100 * sd / m:.1f}", min(v), max(v),
                     f"{median(cvs):.0f}", f"{min(cvs):.0f}-{max(cvs):.0f}"])
    write("spread", ["T", "N", "mean total", "sd", "cv%", "min", "max", "median step cv%", "step cv% range"], body)

    # run quality and cost, from the run logs
    print("\n== runs (from results/logs)")
    ok, viol, use = defaultdict(lambda: [0, 0]), defaultdict(list), defaultdict(lambda: [0, 0, 0])
    for r in rows:
        t = int(r["treatment"])
        if r["demo_ok"] != "":
            ok[t][1] += 1
            ok[t][0] += r["demo_ok"] == "True"
        if r["import_violations"]:
            viol[t].append(f"trial{r['trial']}-d{r['domain']}-s{r['skill_idx']}:{r['import_violations']}")
    for f in (ROOT / "results" / "logs" / stem).glob("*.jsonl"):
        for line in f.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                u = rec.get("usage") or {}
                c = u.get("cached_input_tokens", 0)
                use[rec["treatment"]][0] += u.get("input_tokens", 0) - c
                use[rec["treatment"]][1] += c
                use[rec["treatment"]][2] += u.get("output_tokens", 0)
    for t in T:
        un, ca, o = use.get(t, (0, 0, 0))
        cost = (2 * un + 0.1 * ca + 10 * o) / 1e6
        nocache = (2 * (un + ca) + 10 * o) / 1e6
        hit = f"{100 * ca / (un + ca):.1f}%" if un + ca else "-"
        print(f"  T{t}: demos ok {ok[t][0]}/{ok[t][1]}  violations {len(viol[t])} {viol[t]}"
              f"  cost ${cost:.2f} (no cache ${nocache:.2f}, cache hits {hit})")

    # step curves for the figure (T1-T6)
    trial_tot = {k: sum(v.values()) for k, v in L.items()}
    for t in [t for t in T if t <= 6]:
        with (ROOT / "figures" / f"t{t}.dat").open("w") as f:
            f.write("step pctMean pctMin pctMax locMean locMin locMax\n")
            for d in D:
                for s in range(1, 11):
                    loc = [L[(t, r)][(d, s)] for r in trials(t, [])]
                    pct = [100 * L[(t, r)][(d, s)] / trial_tot[(t, r)] for r in trials(t, [])]
                    f.write(f"{(d - 1) * 10 + s} {mean(pct):.3f} {min(pct):.3f} {max(pct):.3f} "
                            f"{mean(loc):.3f} {min(loc):.3f} {max(loc):.3f}\n")
    print(f"\nWrote results/same_tables/{stem}_*.csv and figures/t1-t6.dat")


if __name__ == "__main__":
    main()
