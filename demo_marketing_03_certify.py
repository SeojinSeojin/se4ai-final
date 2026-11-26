"""Compare shopping and campaign response in the retailer's customer data."""

import csv
from math import ceil, sqrt
from pathlib import Path
from statistics import NormalDist, mean, variance


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SHOPPING = {
    "MNTTOTAL": "Total product spend",
    "NUMSTOREPURCHASES+": "In-store purchases",
    "NUMWEBPURCHASES+": "Online purchases",
    "NUMCATALOGPURCHASES+": "Catalog purchases",
    "NUMDEALSPURCHASES+": "Purchases using a deal",
}
PRIOR_CAMPAIGNS = tuple(f"ACCEPTEDCMP{i}" for i in range(1, 6))


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        return [
            {
                name: None if value == "?" else float(value)
                if name[0].isupper() else value
                for name, value in row.items()
                if not name.endswith("X")
            }
            for row in csv.DictReader(source)
        ]


def compare(first, second, measure, comparisons):
    """Return group means and an approximate Bonferroni-adjusted interval."""
    a = [value for row in first if (value := measure(row)) is not None]
    b = [value for row in second if (value := measure(row)) is not None]
    avg_a, avg_b = mean(a), mean(b)
    gap = avg_a - avg_b
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * comparisons))
    margin = critical * sqrt(variance(a) / len(a) + variance(b) / len(b))
    return avg_a, avg_b, gap, gap - margin, gap + margin, len(a), len(b)


def prior_response(row):
    answers = [row[name] for name in PRIOR_CAMPAIGNS]
    if 1 in answers:
        return 1
    return None if None in answers else 0


def main():
    customers = read_customers()
    teens = [row for row in customers
             if row["TEENHOME"] is not None and row["TEENHOME"] > 0]
    no_teens = [row for row in customers if row["TEENHOME"] == 0]
    print(f"Do families with teenagers shop differently? ({len(teens):,} with teens,"
          f" {len(no_teens):,} without)")
    lower, higher = [], []
    for field, label in SHOPPING.items():
        a, b, gap, low, high, n_a, n_b = compare(
            teens, no_teens, lambda row: row[field], len(SHOPPING)
        )
        if high < 0:
            lower.append(label.lower())
        elif low > 0:
            higher.append(label.lower())
        print(f"  {label}: {a:.2f} vs {b:.2f} per customer"
              f" (gap {gap:+.2f}, range {low:+.2f} to {high:+.2f},"
              f" {n_a:,} vs {n_b:,} customers)")

    if lower or higher:
        print("  Yes. Compared with customers without teens:")
        if lower:
            print(f"    Lower averages for {' and '.join(lower)}.")
        if higher:
            print(f"    Higher averages for {' and '.join(higher)}.")
        if len(lower) + len(higher) < len(SHOPPING):
            print("    The remaining measures showed no clear difference.")
    else:
        print("  The data show no clear shopping differences on these measures.")
    print("  The gap ranges account for checking five shopping measures at once"
          " (approximate 95% confidence).")

    wine = sorted(row["MNTWINES"] for row in customers if row["MNTWINES"] is not None)
    cutoff = wine[ceil(0.75 * len(wine)) - 1]
    big_buyers = [row for row in customers
                  if row["MNTWINES"] is not None and row["MNTWINES"] >= cutoff]
    others = [row for row in customers
              if row["MNTWINES"] is not None and row["MNTWINES"] < cutoff]

    print("\nDo big wine buyers respond to campaigns more often?")
    print(f"  Big wine buyers are roughly the top quarter by wine spend"
          f" ({cutoff:,.0f} or more, including ties).")
    for label, measure in (
        ("Most recent campaign", lambda row: row["RESPONSE+"]),
        ("At least one of the five earlier campaigns", prior_response),
    ):
        a, b, gap, low, high, n_a, n_b = compare(big_buyers, others, measure, 2)
        verdict = ("Yes" if low > 0 else "They responded less often" if high < 0
                   else "No clear difference")
        print(f"  {label}: {verdict}. {a:.1%} of {n_a:,} big wine buyers"
              f" vs {b:.1%} of {n_b:,} other customers.")
        print(f"    Gap: {gap * 100:+.1f} percentage points"
              f" (range {low * 100:+.1f} to {high * 100:+.1f}).")
    print("  The gap ranges account for checking both campaign measures"
          " (approximate 95% confidence).")
    print("  These are historical comparisons. To measure extra sales from mail"
          " or phone, compare contacted customers with a randomly chosen"
          " group who receive no contact.")


if __name__ == "__main__":
    main()
