#!/usr/bin/env python3
"""Transfer across domains, from git tags only: how much old machinery did each new domain reuse?

For every step of domains 2 and 3, parse the imports of the *.py files that step added or changed,
and count those that name a file written in an EARLIER domain of the same trial (the library that
ships with the base branch, e.g. ezr.py, does not count).

Writes results/transfer-<prefix>.csv (one row per step) and prints, per treatment and domain:
  steps%   median over trials of the % of the domain's 10 steps that import earlier-domain code
  modules  median over trials of the number of distinct earlier-domain files the domain imports

Usage: python harness/transfer.py --prefix codex-low
"""
import argparse, ast, csv, statistics, sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, tag_re, pfx, load_config, git
from measure import base_ref


def py_files(ref):
    return {f for f in git("ls-tree", "-r", "--name-only", ref).splitlines() if f.endswith(".py")}


def imports(ref, path):
    try:
        tree = ast.parse(git("show", f"{ref}:{path}"))
    except (SyntaxError, RuntimeError):
        return set()
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            out.add(n.module.split(".")[0])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="")
    a = ap.parse_args()
    cfg, rx = load_config(), tag_re(a.prefix)
    runs = defaultdict(dict)
    for tag in git("tag", "--list", f"{pfx(a.prefix)}treatment*").split():
        m = rx.match(tag)
        if m:
            t, r, d, s = map(int, m.groups())
            runs[(t, r)][(d, s)] = tag
    rows = []
    for (t, r), tags in sorted(runs.items()):
        first = tags.get((1, 1))
        if not first:
            continue
        base = git("merge-base", base_ref(cfg["treatments"][str(t)]["base"]), first)
        lib = {Path(f).stem for f in py_files(base)}
        for d in (2, 3):
            if (d - 1, 10) not in tags or not all((d, s) in tags for s in range(1, 11)):
                continue
            old = {Path(f).stem for f in py_files(tags[(d - 1, 10)])} - lib
            prev = tags[(d - 1, 10)]
            for s in range(1, 11):
                tag = tags[(d, s)]
                touched = git("diff", "--name-only", "--diff-filter=AM", prev, tag, "--", "*.py").split()
                used = set().union(*(imports(tag, f) for f in touched)) & old if touched else set()
                rows.append({"treatment": t, "trial": r, "domain": d, "skill_idx": s, "tag": tag,
                             "files_touched": len(touched), "old_modules": ";".join(sorted(used))})
                prev = tag
    if not rows:
        sys.exit("No complete domains found.")
    out = ROOT / "results" / (f"transfer-{a.prefix.strip('/')}.csv" if a.prefix else "transfer.csv")
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    per = defaultdict(lambda: defaultdict(list))
    for x in rows:
        per[(x["treatment"], x["domain"])][x["trial"]].append(x["old_modules"])
    print(f"{'T':>2} {'domain':>6} {'N':>3} {'steps%':>7} {'modules':>8}")
    for (t, d), trials in sorted(per.items()):
        pct = [100 * sum(bool(m) for m in v) / len(v) for v in trials.values()]
        mods = [len({x for m in v for x in m.split(";") if x}) for v in trials.values()]
        print(f"{t:>2} {d:>6} {len(trials):>3} {statistics.median(pct):>7.0f} {statistics.median(mods):>8.1f}")
    print(f"Wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
