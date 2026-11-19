"""Compare observed shopping and campaign outcomes in the marketing CSV."""

import csv
from math import ceil, hypot, sqrt
from pathlib import Path
from statistics import NormalDist, mean, variance


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
SHOPPING = (
    ("Total recorded spending", ("MNTTOTAL",)),
    ("Wine spending", ("MNTWINES",)),
    ("Purchases using a deal", ("NUMDEALSPURCHASES+",)),
    ("Store purchases", ("NUMSTOREPURCHASES+",)),
    ("Web purchases", ("NUMWEBPURCHASES+",)),
    ("Catalog purchases", ("NUMCATALOGPURCHASES+",)),
)
EARLIER_CAMPAIGNS = tuple(f"ACCEPTEDCMP{i}" for i in range(1, 6))


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        return [
            {
                name: None if value.strip() == "?" else
                float(value) if name[0].isupper() else value.strip()
                for name, value in row.items()
                if not name.endswith("X")
            }
            for row in csv.DictReader(source)
        ]


def compare(customers, group_column, is_in_group, outcomes, rate=False):
    # Bonferroni intervals account for checking multiple outcomes per question.
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * len(outcomes)))
    directions = []
    for label, columns in outcomes:
        inside, outside = [], []
        for customer in customers:
            group_value = customer[group_column]
            values = [customer[column] for column in columns]
            if group_value is None or None in values:
                continue
            group = inside if is_in_group(group_value) else outside
            group.append(int(any(values)) if rate else values[0])

        if min(len(inside), len(outside)) < 2:
            print(f"  {label}: too few recorded values to compare.")
            directions.append("unclear")
            continue

        first, second = mean(inside), mean(outside)
        difference = first - second
        margin = critical * hypot(
            sqrt(variance(inside) / len(inside)),
            sqrt(variance(outside) / len(outside)),
        )
        low, high = difference - margin, difference + margin
        direction = (
            "higher" if low > 0 else "lower" if high < 0 else "unclear"
        )
        directions.append(direction)
        if rate:
            values_text = f"{first:.1%} vs {second:.1%}"
            interval_text = f"{low * 100:+.1f} to {high * 100:+.1f} points"
        else:
            values_text = f"{first:,.1f} vs {second:,.1f}"
            interval_text = f"{low:+,.1f} to {high:+,.1f}"
        print(
            f"  {label}: {values_text} (n={len(inside):,} vs {len(outside):,}). "
            f"Estimated gap range: {interval_text} ({direction})."
        )
    return directions


def main():
    customers = read_customers()
    print("Do households with teenagers shop differently?")
    print("Average per customer, households with teens first and all others second.")
    shopping = compare(customers, "TEENHOME", lambda count: count > 0, SHOPPING)
    if shopping == ["lower", "unclear", "higher", "unclear", "higher", "lower"]:
        print("Yes. Households with teens spent less overall, used deals more")
        print("often, and made more web purchases and fewer catalog purchases.")
    elif any(direction != "unclear" for direction in shopping):
        print("Yes. The groups differed on the measures marked higher or lower.")
    else:
        print("The data show no clear difference on these measures.")

    print("\nDo big wine buyers respond more often?")
    spending = sorted(
        customer["MNTWINES"] for customer in customers
        if customer["MNTWINES"] is not None
    )
    if not spending:
        print("  No recorded wine spending to define the groups.")
        return
    cutoff = spending[ceil(0.75 * len(spending)) - 1]
    print(f"Top quarter by recorded wine spending ({cutoff:,.0f} or more,")
    print("including ties) first, all other buyers with recorded spending second.")
    latest, earlier = compare(
        customers, "MNTWINES", lambda amount: amount >= cutoff,
        (
            ("Responded to the latest campaign", ("RESPONSE+",)),
            ("Accepted at least one of five earlier campaigns", EARLIER_CAMPAIGNS),
        ),
        rate=True,
    )
    if latest == earlier == "higher":
        print("Yes. Big wine buyers responded more often to the latest campaign")
        print("and were more likely to have accepted an earlier campaign.")
    else:
        print("The campaign results above show where response rates clearly differ.")

    print("\nGap ranges are approximate 95% confidence intervals adjusted for")
    print("the number of comparisons in each question. Rows with missing values")
    print("are skipped for the affected comparison. These are observed associations.")


if __name__ == "__main__":
    main()
