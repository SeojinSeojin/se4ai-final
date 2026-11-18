"""Compare observed shopping and campaign response across customer groups."""

from math import sqrt
from statistics import NormalDist, mean, variance

from demo_marketing_01_remember import CHANNELS, RESPONSE, read_customers
from demo_marketing_02_guess import PAST_CAMPAIGNS


def compare(rows, group, measures):
    # Bonferroni intervals cover the comparisons within each question together.
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * len(measures)))
    directions = []
    for label, outcome, scale in measures:
        selected, others = [], []
        for row in rows:
            member, value = group(row), outcome(row)
            if member is not None and value is not None:
                (selected if member else others).append(scale * value)
        if min(len(selected), len(others)) < 2:
            print(f"  {label} has too few known observations to compare.")
            continue
        left, right = mean(selected), mean(others)
        gap = left - right
        margin = critical * sqrt(
            variance(selected) / len(selected) + variance(others) / len(others)
        )
        directions.append(1 if gap > margin else -1 if gap < -margin else 0)
        unit = "%" if scale == 100 else ""
        gap_unit = " percentage points" if scale == 100 else ""
        print(f"  {label} averaged {left:,.1f}{unit} ({len(selected):,} customers)"
              f" versus {right:,.1f}{unit} ({len(others):,} customers).")
        print(f"    Difference {gap:+,.1f}{gap_unit}"
              f" (range {gap - margin:+,.1f} to {gap + margin:+,.1f}{gap_unit}).")

    return directions


def earlier_response(row):
    values = [row[name] for name in PAST_CAMPAIGNS]
    if 1 in values:
        return 1
    if all(value == 0 for value in values):
        return 0
    return None


def main():
    rows = [row for _, row in read_customers()]
    print("Ranges show approximate 95% confidence across the comparisons")
    print("within each question. A range spanning zero leaves the direction uncertain.")
    print("\n1. Do households with teenagers shop differently?")
    print("Comparing customers with at least one teen at home to those with no teens.")
    shopping = compare(rows, lambda row: None if row["TEENHOME"] is None else row["TEENHOME"] > 0, [
        ("Total spending in the data's units", lambda row: row["MNTTOTAL"], 1),
        ("Deal purchases", lambda row: row["NUMDEALSPURCHASES+"], 1),
        *[(label, lambda row, name=name: row[name], 1)
          for label, name in zip(("Web purchases", "Catalog purchases", "Store purchases"), CHANNELS)],
    ])

    if any(shopping):
        print("  Yes, the groups differ in several shopping measures." if sum(map(abs, shopping)) > 1
              else "  Yes, the groups differ on one shopping measure.")
    else:
        print("  The available data leave the shopping differences uncertain.")

    print("\n2. Do big wine buyers respond more often?")
    wines = sorted(row["MNTWINES"] for row in rows if row["MNTWINES"] is not None)
    if not wines:
        print("Wine spending is unavailable.")
        return
    cutoff = wines[len(wines) * 3 // 4]
    print(f"Comparing roughly the top quarter by wine spending ({cutoff:,.0f} or more"
          " in the data's units) to other customers with known wine spending.")
    response = compare(rows, lambda row: None if row["MNTWINES"] is None else row["MNTWINES"] >= cutoff, [
        ("Latest offer acceptance", lambda row: row[RESPONSE], 100),
        ("Acceptance of at least one of five earlier offers", earlier_response, 100),
    ])
    if response == [1, 1]:
        print("  Yes, big wine buyers responded more often on both measures.")
    print("These are historical associations. The effect of targeting either group"
          " with new outreach is unknown.")


if __name__ == "__main__":
    main()
