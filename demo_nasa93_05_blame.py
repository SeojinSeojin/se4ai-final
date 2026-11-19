"""Profile unexpectedly costly projects and projects with high defect density."""

from itertools import chain
from statistics import median, quantiles

import ezr
from demo_marketing_02_guess import NEIGHBORS, estimate
from demo_nasa93_01_remember import DATA, DRIVERS, RATINGS


DRIVER_LABELS = {
    **DRIVERS,
    "prec": "similar past project experience",
    "flex": "development flexibility",
    "resl": "architecture and risk resolution",
    "team": "team cohesion",
    "pmat": "process maturity",
    "ruse": "required reusability",
    "docu": "documentation",
    "time": "runtime constraint",
    "stor": "memory constraint",
    "pvol": "platform volatility",
    "acap": "analyst capability",
    "pcap": "programmer capability",
    "pcon": "personnel continuity",
    "apex": "application experience",
    "plex": "platform experience",
    "ltex": "language and tool experience",
    "tool": "software tool support",
    "site": "multisite development support",
    "sced": "development schedule",
}


def rates(table, outcome):
    size, value = map(table.names.index, ("Kloc+", outcome))
    return [(row, row[size], row[value] / row[size]) for row in table.rows
            if "?" not in (row[size], row[value]) and row[size] > 0]


def effort_ratios(table):
    projects = rates(table, "Effort-")
    history = [(size, rate) for _, size, rate in projects]
    ratios = []
    for i, (row, size, rate) in enumerate(projects):
        peers = chain(history[:i], history[i + 1:])
        (expected,), _ = estimate(("Kloc", "Rate-"), peers, (size, "?"),
                                  ("Kloc",), ("Rate-",))
        if expected > 0:
            ratios.append((row, rate / expected))
    return ratios


def profile(table, high, reference):
    contrasts = []
    for col in table.x:
        left, right = (ezr.adds((row[col.at] for row, _ in group), ezr.Sym())
                       for group in (high, reference))
        if not left.n or not right.n:
            continue
        for rating, count in left.has.items():
            a, b = count / left.n, right.has.get(rating, 0) / right.n
            if count >= 5 and a > b:
                label = DRIVER_LABELS[col.txt]
                contrasts.append((a - b, label, RATINGS.get(rating, rating), count, left.n,
                                  right.has.get(rating, 0), right.n))
    print("  Ratings with the largest gaps, each found on at least five projects in the first group.")
    for _, label, rating, a, n, b, m in sorted(contrasts, reverse=True)[:5]:
        print(f"    {rating.capitalize()} {label} appeared on {a}/{n} ({a/n:.0%}) "
              f"vs. {b}/{m} ({b/m:.0%}).")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    effort = effort_ratios(table)
    cutoff = quantiles([ratio for _, ratio in effort], method="inclusive")[2]
    overruns = [(row, ratio) for row, ratio in effort if ratio >= cutoff and ratio > 1]
    within = [(row, ratio) for row, ratio in effort if ratio <= 1]

    print("What do the biggest effort overruns have in common?")
    print("  The file has actual effort but no approved budgets. For each project,")
    print(f"  the benchmark is its code size times the average staff-months per 1,000 lines")
    print(f"  among the {NEIGHBORS} other projects closest in code size.")
    print(f"  Of {len(effort)} projects, {len(overruns)} were in the top quarter for actual")
    print(f"  effort relative to benchmark and exceeded it. Their median effort was")
    print(f"  {median(ratio for _, ratio in overruns):.2f} times benchmark. "
          f"{len(within)} projects came in at or below benchmark.")
    profile(table, overruns, within)

    print("\nWhy do some projects have many more bugs per 1,000 lines?")
    densities = [(row, rate) for row, _, rate in rates(table, "Defects-")]
    low_cut, _, high_cut = quantiles([rate for _, rate in densities], method="inclusive")
    high = [(row, rate) for row, rate in densities if rate >= high_cut]
    low = [(row, rate) for row, rate in densities if rate <= low_cut]
    print(f"  The highest-density quarter ({len(high)} projects) had a median of "
          f"{median(rate for _, rate in high):.1f} recorded defects")
    print(f"  per 1,000 lines versus {median(rate for _, rate in low):.1f} "
          f"in the lowest quarter ({len(low)} projects).")
    profile(table, high, low)
    print("  The file gives defect counts without saying which bugs were found after")
    print("  release. The ratings can overlap, and these comparisons cannot tell us")
    print("  which factors caused the differences in effort or defects.")


if __name__ == "__main__":
    main()
