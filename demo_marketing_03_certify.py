"""Compare shopping habits and campaign response in the marketing CSV."""

import csv
from math import ceil, sqrt
from pathlib import Path
from statistics import NormalDist, mean, variance


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
SHOPPING = (
    ("MNTTOTAL", "Total recorded spend"),
    ("NUMDEALSPURCHASES+", "Purchases made with a deal"),
    ("NUMWEBPURCHASES+", "Online purchases"),
    ("NUMCATALOGPURCHASES+", "Catalog purchases"),
    ("NUMSTOREPURCHASES+", "In-store purchases"),
)
CAMPAIGNS = (
    ("RESPONSE+", "Responded to the latest campaign"),
    ("ACCEPTEDCMPOVERALL", "Accepted at least one of five earlier campaigns"),
)
# Bonferroni adjustment covers all comparisons printed in the report.
CRITICAL = NormalDist().inv_cdf(1 - 0.05 / (2 * (len(SHOPPING) + len(CAMPAIGNS))))


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        return [
            {
                name: None if value == "?" else float(value) if name[0].isupper() else value
                for name, value in row.items()
                if not name.endswith("X")
            }
            for row in csv.DictReader(source)
        ]


def split(customers, field, cutoff):
    known = [row for row in customers if row[field] is not None]
    return (
        [row for row in known if row[field] >= cutoff],
        [row for row in known if row[field] < cutoff],
    )


def compare(group_a, group_b, field, label, rate=False):
    samples = [
        [row[field] for row in group if row[field] is not None]
        for group in (group_a, group_b)
    ]
    if rate:
        samples = [[100 * (value > 0) for value in sample] for sample in samples]
    a, b = samples
    if min(len(a), len(b)) < 2:
        print(f"  {label}: too few recorded values to compare.")
        return None

    avg_a, avg_b = mean(a), mean(b)
    gap = avg_a - avg_b
    margin = CRITICAL * sqrt(variance(a) / len(a) + variance(b) / len(b))
    low, high = gap - margin, gap + margin
    suffix = "%" if rate else ""
    unit = " percentage points" if rate else ""
    print(
        f"  {label}: {avg_a:,.1f}{suffix} vs {avg_b:,.1f}{suffix} "
        f"(gap {gap:+,.1f}{unit}, interval {low:+,.1f} to {high:+,.1f}, "
        f"{len(a):,} vs {len(b):,} customers)."
    )
    return 1 if low > 0 else -1 if high < 0 else 0


def main():
    customers = read_customers()
    print(f"Marketing customer analysis | {len(customers):,} records")
    print("Gaps compare the first group with the second. The uncertainty intervals")
    print("use an approximate 95% confidence level across all seven comparisons.")
    print("Each comparison uses customers with both relevant values recorded.")

    with_teens, without_teens = split(customers, "TEENHOME", 1)
    print("\n1. Do families with teenagers shop differently?")
    print(f"With teenagers ({len(with_teens):,}) vs without ({len(without_teens):,}).")
    shopping_results = [
        compare(with_teens, without_teens, field, label)
        for field, label in SHOPPING
    ]
    higher = [label.lower() for (_, label), result in zip(SHOPPING, shopping_results) if result == 1]
    lower = [label.lower() for (_, label), result in zip(SHOPPING, shopping_results) if result == -1]
    if higher or lower:
        print("  Yes. Customers with teenagers showed clear differences in shopping habits.")
        if higher:
            print(f"  Higher on average: {', '.join(higher)}.")
        if lower:
            print(f"  Lower on average: {', '.join(lower)}.")
    else:
        print("  The measured shopping habits showed no clear differences.")

    wine_spend = sorted(row["MNTWINES"] for row in customers if row["MNTWINES"] is not None)
    print("\n2. Do big wine buyers respond to campaigns more often?")
    if not wine_spend:
        print("  There are no recorded wine spending amounts.")
        return

    # Use the 75th percentile and keep customers tied at the cutoff together.
    cutoff = wine_spend[ceil(0.75 * len(wine_spend)) - 1]
    big_buyers, others = split(customers, "MNTWINES", cutoff)
    print(
        f"Top quarter of recorded wine spend, including ties ({cutoff:,.0f} or more): "
        f"{len(big_buyers):,} buyers vs {len(others):,} other buyers."
    )
    latest, earlier = [
        compare(big_buyers, others, field, label, rate=True)
        for field, label in CAMPAIGNS
    ]
    if latest == 1 and earlier == 1:
        print("  Yes. Big wine buyers responded more often to the latest campaign")
        print("  and were more likely to accept at least one earlier campaign.")
    else:
        for label, result in (("Latest campaign", latest), ("Earlier campaigns", earlier)):
            conclusion = {
                1: "big wine buyers were more likely to respond.",
                -1: "big wine buyers were less likely to respond.",
                0: "there was no clear difference in response.",
                None: "the comparison had too few records.",
            }
            print(f"  {label}: {conclusion[result]}.")

    print("\nThese are historical comparisons. They do not estimate how many extra")
    print("purchases or renewals a mailing or phone call would generate.")


if __name__ == "__main__":
    main()
