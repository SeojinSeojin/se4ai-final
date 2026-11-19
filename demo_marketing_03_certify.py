"""Compare customer groups using observed purchases and campaign responses."""

from pathlib import Path
from random import Random
from statistics import quantiles

import ezr


SHOPPING = (
    ("MNTTOTAL", "Recorded product spend", 2),
    ("NUMSTOREPURCHASES+", "In-store purchases", 1),
    ("NUMWEBPURCHASES+", "Online purchases", 1),
    ("NUMCATALOGPURCHASES+", "Catalog purchases", 1),
    ("NUMDEALSPURCHASES+", "Purchases made with a deal", 1),
)


def split(rows, column, qualifies):
    """Build two disjoint groups, skipping unknown group membership."""
    yes, no = [], []
    for row in rows:
        value = row[column]
        if value != "?":
            (yes if qualifies(value) else no).append(row)
    return yes, no


def observed(rows, column):
    return [row[column] for row in rows if row[column] != "?"]


def comparison(first, second, rng, confidence):
    """Estimate the mean gap and a percentile bootstrap interval."""
    first_mean, second_mean = ezr.mid(ezr.adds(first)), ezr.mid(ezr.adds(second))
    n, m = len(first), len(second)
    gaps = sorted(
        sum(rng.choices(first, k=n)) / n - sum(rng.choices(second, k=m)) / m
        for _ in range(5000)
    )
    tail = (1 - confidence) / 2
    return first_mean, second_mean, gaps[int(tail * len(gaps))], gaps[int((1 - tail) * len(gaps))]


def main():
    source = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    records = ezr.csv(str(source))
    columns = {name: index for index, name in enumerate(next(records))}
    rows = list(records)
    rng = Random(2026)

    teens, no_teens = split(rows, columns["TEENHOME"], lambda value: value > 0)
    print("Do families with teenagers shop differently?")
    print(f"Customers with teens ({len(teens):,}) compared with all customers without teens "
          f"({len(no_teens):,}).")
    higher, lower = [], []
    confidence = 1 - 0.05 / len(SHOPPING)
    for name, label, decimals in SHOPPING:
        first = observed(teens, columns[name])
        second = observed(no_teens, columns[name])
        a, b, low, high = comparison(first, second, rng, confidence)
        print(f"  {label}: {a:.{decimals}f} vs {b:.{decimals}f} per customer "
              f"(gap {a-b:+.{decimals}f}, interval {low:+.{decimals}f} to {high:+.{decimals}f}).")
        if low > 0:
            higher.append(label)
        elif high < 0:
            lower.append(label)
    if higher or lower:
        findings = []
        if higher:
            findings.append("higher " + ", ".join(label.lower() for label in higher))
        if lower:
            findings.append("lower " + ", ".join(label.lower() for label in lower))
        print("Yes. Customers with teens averaged " + " and ".join(findings) + ".")
    else:
        print("The data do not show a clear difference on these shopping measures.")
    print("The shopping intervals account for checking five measures at once.")

    wine_column = columns["MNTWINES"]
    cutoff = quantiles(observed(rows, wine_column), n=4, method="inclusive")[2]
    big, rest = split(rows, wine_column, lambda value: value >= cutoff)
    print("\nDo big wine buyers respond to campaigns more than everyone else?")
    print(f"Big wine buyers are customers at or above the 75th percentile of recorded wine "
          f"spend ({cutoff:,.2f}, including ties).")
    periods = (("RESPONSE+", "Most recent campaign"),
               ("ACCEPTEDCMPOVERALL", "At least one of five earlier campaigns"))
    positive = []
    for name, label in periods:
        first = [int(value > 0) for value in observed(big, columns[name])]
        second = [int(value > 0) for value in observed(rest, columns[name])]
        a, b, low, high = comparison(first, second, rng, 0.975)
        print(f"  {label}: {sum(first):,} of {len(first):,} ({a:.1%}) big wine buyers "
              f"accepted, compared with {sum(second):,} of {len(second):,} ({b:.1%}) others.")
        print(f"  Difference: {100 * (a-b):+.1f} percentage points "
              f"(interval {100 * low:+.1f} to {100 * high:+.1f}).")
        if low > 0:
            positive.append(label.lower())
    if len(positive) == len(periods):
        print("Yes. Big wine buyers accepted more often in the most recent campaign "
              "and were more likely to have accepted an earlier campaign.")
    elif positive:
        print(f"Higher acceptance was clear for {positive[0]}.")
    else:
        print("The data do not establish higher acceptance among big wine buyers.")
    print("The campaign intervals account for checking two response measures.")
    print("Use these historical rates to shortlist customers for a mail or phone test that "
          "measures how many extra purchases the outreach generates.")


if __name__ == "__main__":
    main()
