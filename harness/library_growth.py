#!/usr/bin/env python3
"""Did the reuse treatments grow a shared library? From git tags only.

For each reuse treatment (T2, T4, T6, T7) and domain, splits the lines added during the domain into
  helper  lines added to *.py files that are not demo_*.py (e.g. T7's lib.py)
  demos   lines added to demo_*.py files
and prints, per trial, each later domain's total new lines as a ratio of domain 1's.

Usage: python harness/library_growth.py
"""
import re, statistics as st, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import git, load_config
from measure import base_ref

REUSE = (2, 4, 6, 7)
RX = re.compile(r"codex-low/treatment(\d)-trial(\d+)-domain(\d)-skill(\d+)$")


def main():
    cfg = load_config()
    runs = {}
    for tag in git("tag", "--list", "codex-low/treatment*").split():
        m = RX.match(tag)
        if m and int(m[1]) in REUSE:
            runs.setdefault((int(m[1]), int(m[2])), {})[(int(m[3]), int(m[4]))] = tag
    split, ratio = {}, {}
    for (t, r), tags in sorted(runs.items()):
        if len(tags) < 30:
            continue
        base = git("merge-base", base_ref(cfg["treatments"][str(t)]["base"]), tags[(1, 1)]).strip()
        tot = {}
        for d in (1, 2, 3):
            start = base if d == 1 else tags[(d - 1, 10)]
            helper = demos = 0
            for line in git("diff", "--numstat", start, tags[(d, 10)], "--", "*.py").splitlines():
                added, _, f = line.split("\t")
                if Path(f).name.startswith("demo_"):
                    demos += int(added)
                else:
                    helper += int(added)
            split.setdefault((t, d), []).append((helper, demos))
            tot[d] = helper + demos
        ratio.setdefault(t, []).append((tot[2] / tot[1], tot[3] / tot[1]))

    print(f"{'T':>2} {'domain':>6} {'N':>3} {'helper':>7} {'demos':>7}  trials with a helper file")
    for (t, d), v in sorted(split.items()):
        h = [x for x, _ in v]
        print(f"{t:>2} {d:>6} {len(v):>3} {st.median(h):>7} {st.median([y for _, y in v]):>7}  {sum(x > 0 for x in h)}")
    print("\nlater domain / domain 1, range over trials")
    for t, v in sorted(ratio.items()):
        print(f"  T{t} (N={len(v)}): domain 2 {min(a for a, _ in v):.2f}-{max(a for a, _ in v):.2f}, "
              f"domain 3 {min(b for _, b in v):.2f}-{max(b for _, b in v):.2f}")


if __name__ == "__main__":
    main()
