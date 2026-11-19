"""Compare shopping and campaign response across customer groups."""

import csv
import math
from pathlib import Path
from statistics import NormalDist, mean, variance


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SHOPPING_MEASURES = (
    ("Total spend per customer", "MNTTOTAL"),
    ("In-store purchases per customer", "NUMSTOREPURCHASES+"),
    ("Online purchases per customer", "NUMWEBPURCHASES+"),
    ("Catalog purchases per customer", "NUMCATALOGPURCHASES+"),
    ("Purchases with a deal per customer", "NUMDEALSPURCHASES+"),
)


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        return [
            {
                name: None if value.strip() == "?" else (
                    float(value) if name[0].isupper() else value.strip()
                )
                for name, value in row.items()
                if not name.endswith("X")
            }
            for row in reader
        ]


def compare(groups, field, critical_value, scale=1):
    """Return group means and a large-sample interval for their difference."""
    samples = [
        [customer[field] for customer in group if customer[field] is not None]
        for group in groups
    ]
    first, second = (mean(sample) * scale for sample in samples)
    margin = critical_value * scale * math.sqrt(
        sum(variance(sample) / len(sample) for sample in samples)
    )
    return first, second, first - second - margin, first - second + margin


def main():
    customers = load_customers()

    with_teens = [
        row for row in customers if row["TEENHOME"] is not None and row["TEENHOME"] > 0
    ]
    without_teens = [row for row in customers if row["TEENHOME"] == 0]
    # Bonferroni correction gives 95% simultaneous coverage across measures.
    shopping_critical = NormalDist().inv_cdf(1 - 0.05 / (2 * len(SHOPPING_MEASURES)))
    shopping = [
        (label, *compare((with_teens, without_teens), field, shopping_critical))
        for label, field in SHOPPING_MEASURES
    ]
    differences = [
        f"{label.lower()} ran {'higher' if low > 0 else 'lower'}"
        for label, _, _, low, high in shopping
        if low > 0 or high < 0
    ]
    print("Do households with teenagers shop differently?")
    if differences:
        print("Yes. Compared with customers without teenagers at home:")
        for difference in differences:
            print(f"  - {difference.capitalize()}.")
    else:
        print("The data did not show a clear difference on the measures below.")
    print(f"Compared {len(with_teens):,} customers with teenagers at home "
          f"with {len(without_teens):,} without.")
    for label, first, second, low, high in shopping:
        print(f"  {label}: {first:,.2f} vs {second:,.2f} "
              f"(difference {first - second:+,.2f}, interval {low:+,.2f} to {high:+,.2f})")
    print("The intervals give about 95% confidence across all five shopping comparisons.")

    known_wine = [row for row in customers if row["MNTWINES"] is not None]
    wine_spend = sorted(row["MNTWINES"] for row in known_wine)
    cutoff = wine_spend[math.ceil(0.75 * len(wine_spend)) - 1]
    big_buyers = [row for row in known_wine if row["MNTWINES"] >= cutoff]
    others = [row for row in known_wine if row["MNTWINES"] < cutoff]
    first, second, low, high = compare(
        (big_buyers, others), "RESPONSE+", NormalDist().inv_cdf(0.975), scale=100
    )
    big_count, other_count = (
        sum(row["RESPONSE+"] is not None for row in group)
        for group in (big_buyers, others)
    )
    print("\nDo big wine buyers respond to campaigns more often?")
    if low > 0:
        print("Yes. Big wine buyers were more likely to respond to the recorded campaign.")
    elif high < 0:
        print("Big wine buyers were less likely to respond to the recorded campaign.")
    else:
        print("The data did not show a clear difference in campaign response.")
    print(f"Big wine buyers spent at least {cutoff:,.0f} on wine "
          "(the 75th-percentile cutoff, including ties).")
    print(f"  Response rate: {first:.1f}% of {big_count:,} big wine buyers vs "
          f"{second:.1f}% of {other_count:,} other customers with known responses.")
    print(f"  Difference: {first - second:+.1f} percentage points "
          f"(95% interval {low:+.1f} to {high:+.1f}).")
    print("These comparisons describe past customer behavior. A randomized outreach test "
          "would measure how many extra responses mail or calls generate.")


if __name__ == "__main__":
    main()
