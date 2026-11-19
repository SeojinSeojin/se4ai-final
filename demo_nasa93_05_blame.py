"""Profile projects with high effort overruns and high defect density."""

from collections import Counter
from math import log
from pathlib import Path
from statistics import median

import ezr
from demo_nasa93_01_remember import DRIVERS, RATINGS


LABELS = {
    **DRIVERS,
    "prec": "Familiarity with similar projects", "flex": "Development flexibility",
    "resl": "Architecture and risk resolution", "team": "Team cohesion",
    "pmat": "Process maturity", "ruse": "Required reusability",
    "docu": "Documentation requirements", "time": "Runtime constraint",
    "stor": "Memory constraint", "pvol": "Platform volatility",
    "acap": "Analyst capability", "pcap": "Programmer capability",
    "pcon": "Personnel continuity", "plex": "Platform experience",
    "ltex": "Language and tool experience", "tool": "Use of software tools",
    "site": "Multisite development support", "sced": "Schedule rating",
}
PEERS = 15


def describe(drivers, high, reference):
    """Report the largest positive differences in rating prevalence."""
    if not high or not reference:
        print("Too few projects to compare these groups.")
        return
    contrasts = []
    for col in drivers:
        first, second = (Counter(row[col.at] for row in group if row[col.at] != "?")
                         for group in (high, reference))
        n, m = sum(first.values()), sum(second.values())
        if not n or not m:
            continue
        ratings = [(hits / n - second[rating] / m, rating)
                   for rating, hits in first.items() if hits >= 5]
        if ratings:
            gap, rating = max(ratings)
            if gap > 0:
                contrasts.append((gap, col.txt, rating, first[rating], n, second[rating], m))

    print("Ratings most overrepresented in the first group (first group vs comparison):")
    for _, field, rating, a, n, b, m in sorted(contrasts, reverse=True)[:4]:
        print(f"  {LABELS[field]}, {RATINGS.get(rating, rating)} — "
              f"{a}/{n} ({a/n:.0%}) vs {b}/{m} ({b/m:.0%}).")
    if not contrasts:
        print("  No rating was more frequent with at least five first-group projects.")


def main():
    path = Path(__file__).with_name("data") / "nasa93dem.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    size, effort, defects = (table.names.index(name)
                             for name in ("Kloc+", "Effort-", "Defects-"))
    sized = [row for row in table.rows if row[size] != "?" and row[size] > 0]
    with_effort = [row for row in sized if row[effort] != "?"]

    overruns = []
    for row in with_effort:
        peers = sorted((other for other in with_effort if other is not row),
                       key=lambda other: abs(log(other[size] / row[size])))[:PEERS]
        if peers:
            budget = median(other[effort] for other in peers)
            if budget > 0:
                overruns.append((row[effort] / budget - 1, row))

    print("What do projects furthest over budget have in common?")
    print("The file has no approved budgets. As a stand-in, each project's budget is the "
          f"median staff-months of the {PEERS} other projects closest in delivered code size "
          "by ratio.")
    if overruns:
        ranked = sorted(value for value, _ in overruns)
        cutoff = ranked[3 * len(ranked) // 4]
        high = [row for value, row in overruns if value > 0 and value >= cutoff]
        within = [row for value, row in overruns if value <= 0]
        if high:
            print(f"The worst group has {len(high)} projects, each at least {cutoff:.0%} "
                  f"above its benchmark. The comparison has {len(within)} projects "
                  "at or below their benchmarks.")
        describe(table.x, high, within)
    else:
        print("Too few projects to establish an effort benchmark.")

    print("\nWhy do some projects have far more bugs per 1,000 lines?")
    rates = [(row[defects] / row[size], row) for row in sized if row[defects] != "?"]
    if len(rates) >= 4:
        ranked = sorted(value for value, _ in rates)
        lower, upper = ranked[len(ranked) // 4 - 1], ranked[3 * len(ranked) // 4]
        if lower < upper:
            high = [row for value, row in rates if value >= upper]
            low = [row for value, row in rates if value <= lower]
            print(f"The highest quarter has {len(high)} projects with at least {upper:.1f} "
                  f"recorded defects per 1,000 lines. The lowest quarter has {len(low)} "
                  f"with at most {lower:.1f}. Both groups include ties.")
            describe(table.x, high, low)
        else:
            print("The middle cutoffs coincide, so the rates cannot separate the groups.")
    else:
        print("Too few projects have complete defect and code-size records.")

    print("\nThese comparisons screen project ratings one at a time. Ratings can move "
          "together, so the differences suggest where to investigate. The records do "
          "not establish causes or say which defects reached users.")


if __name__ == "__main__":
    main()
