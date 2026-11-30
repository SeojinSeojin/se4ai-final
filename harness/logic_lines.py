#!/usr/bin/env python3
"""New "logic" lines per step: new lines minus output text. From git tags only.

A line added between a tag and the tag before it counts as logic unless it is blank, a comment,
contains print(, or holds only a string literal or a closing bracket (string-only lookup tables).
Prints, per treatment and domain, the least-squares slope of mean logic lines over the ten steps.

Usage: python harness/logic_lines.py results/loc-codex-low.csv [--treatments 5 6]
"""
import argparse, csv, re, statistics, subprocess
from collections import defaultdict

STRING_ONLY = re.compile(r"""^\s*(f?["'].*["'],?|[\]\)\}],?|["']{3}.*)\s*$""")


def git(*a):
    return subprocess.run(["git", *a], capture_output=True, text=True).stdout


def logic_added(prev, tag):
    n = 0
    for line in git("diff", "-U0", prev, tag, "--", "*.py").splitlines():
        if not line.startswith("+") or line.startswith("+++"):
            continue
        code = line[1:].strip()
        if not code or code.startswith("#") or "print(" in code or STRING_ONLY.match(line[1:]):
            continue
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--treatments", nargs="*", default=["5", "6"])
    a = ap.parse_args()
    tags = defaultdict(dict)
    for r in csv.DictReader(open(a.csv)):
        if r["treatment"] in a.treatments:
            tags[(r["treatment"], r["trial"])][(int(r["domain"]), int(r["skill_idx"]))] = r["tag"]
    logic = defaultdict(lambda: defaultdict(list))
    for (t, _), tg in tags.items():
        for (d, s), tag in tg.items():
            prev = tg.get((d, s - 1)) or tg.get((d - 1, 10)) or f"{tag}~1"
            logic[(t, d)][s].append(logic_added(prev, tag))
    for (t, d), v in sorted(logic.items()):
        xs = sorted(v)
        ys = [statistics.mean(v[s]) for s in xs]
        mx, my = statistics.mean(xs), statistics.mean(ys)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
        print(f"T{t} domain {d}: {slope:+.2f} logic lines per step")


if __name__ == "__main__":
    main()
