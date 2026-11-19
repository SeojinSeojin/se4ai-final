"""Compare observed shopping habits and campaign response by customer segment."""

from math import ceil, hypot, sqrt
from pathlib import Path
from statistics import NormalDist

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SHOPPING = (
    ("MNTTOTAL", "Total recorded spending"),
    ("MNTWINES", "Wine spending"),
    ("NUMSTOREPURCHASES+", "In-store purchases"),
    ("NUMWEBPURCHASES+", "Online purchases"),
    ("NUMCATALOGPURCHASES+", "Catalog purchases"),
    ("NUMDEALSPURCHASES+", "Purchases made with a deal"),
)


def compare(label, first, second, critical, *, rate=False):
    """Print group averages and an approximate interval for their difference."""
    a, b = ezr.adds(first), ezr.adds(second)
    if min(a.n, b.n) < 2:
        print(f"  {label}: too few recorded values to compare.")
        return 0

    difference = a.mu - b.mu
    margin = critical * hypot(ezr.div(a) / sqrt(a.n), ezr.div(b) / sqrt(b.n))
    low, high = difference - margin, difference + margin
    if rate:
        averages = f"{a.mu:.1%} vs {b.mu:.1%}"
        gap = f"{difference * 100:+.1f} percentage points"
        interval = f"{low * 100:+.1f} to {high * 100:+.1f}"
    else:
        averages = f"{a.mu:,.2f} vs {b.mu:,.2f}"
        gap = f"{difference:+,.2f}"
        interval = f"{low:+,.2f} to {high:+,.2f}"
    print(f"  {label}: {averages} (gap {gap}, interval {interval})")
    return 1 if low > 0 else -1 if high < 0 else 0


def split(rows, column, belongs):
    first, second = [], []
    for row in rows:
        value = row[column]
        if value != "?":
            (first if belongs(value) else second).append(row)
    return first, second


def values(rows, column):
    return [row[column] for row in rows if row[column] != "?"]


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    rows = [dict(zip(header, row)) for row in source]
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * (len(SHOPPING) + 2)))

    teen, no_teen = split(rows, "TEENHOME", lambda count: count > 0)
    print("Do households with teenagers shop differently?")
    print(f"  Comparing {len(teen):,} households with teens to "
          f"{len(no_teen):,} without. Averages per customer, with teens first.")
    lower, higher = [], []
    for column, label in SHOPPING:
        direction = compare(label, values(teen, column), values(no_teen, column), critical)
        if direction < 0:
            lower.append(label.lower())
        elif direction > 0:
            higher.append(label.lower())
    if lower or higher:
        print("  Yes. Households with teens showed differences in the following measures.")
        if lower:
            print(f"  Lower: {', '.join(lower)}.")
        if higher:
            print(f"  Higher: {', '.join(higher)}.")
    else:
        print("  The data do not show a clear difference on these measures.")

    wine = sorted(values(rows, "MNTWINES"), reverse=True)
    cutoff = wine[ceil(len(wine) / 4) - 1]
    big, rest = split(rows, "MNTWINES", lambda spend: spend >= cutoff)
    print("\nDo big wine buyers respond more often to campaigns?")
    print(f"  Big wine buyers are approximately the top quarter by recorded wine "
          f"spending ({cutoff:,} or more, including ties).")
    print(f"  Comparing {len(big):,} big wine buyers to {len(rest):,} other buyers, "
          "with big wine buyers first.")
    latest = compare("Responded to the latest campaign",
                     values(big, "RESPONSE+"), values(rest, "RESPONSE+"), critical,
                     rate=True)
    earlier = compare("Accepted at least one of the five earlier campaigns",
                      [int(value > 0) for value in values(big, "ACCEPTEDCMPOVERALL")],
                      [int(value > 0) for value in values(rest, "ACCEPTEDCMPOVERALL")],
                      critical, rate=True)
    if latest > 0 and earlier > 0:
        print("  Yes. Big wine buyers responded more often to the latest campaign "
              "and were more likely to have accepted an earlier offer.")
    else:
        for label, direction in (("Latest campaign", latest), ("Earlier campaigns", earlier)):
            result = {1: "higher for big wine buyers", -1: "lower for big wine buyers",
                      0: "no clear difference"}[direction]
            print(f"  {label}: {result}.")

    print("\nIntervals show the plausible range of each gap, using approximate 95% "
          "confidence across all eight comparisons. Missing values are omitted "
          "from the comparison that uses them.")
    print("These are historical comparisons. They do not measure how many extra "
          "sales a mailer or phone call would generate, or whether customers would stay longer.")


if __name__ == "__main__":
    main()
