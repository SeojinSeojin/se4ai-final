"""Compare shopping and campaign outcomes in the retailer's customer data."""

import csv
import math
from pathlib import Path
from statistics import NormalDist, mean, variance


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SHOPPING = {
    "MNTTOTAL": "Total spending recorded in the data",
    "NUMDEALSPURCHASES+": "Purchases using a deal",
    "NUMWEBPURCHASES+": "Online purchases",
    "NUMCATALOGPURCHASES+": "Catalog purchases",
    "NUMSTOREPURCHASES+": "In-store purchases",
}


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


def split_customers(customers, column, cutoff):
    """Put customers with known values into groups at or below/above a threshold."""
    above, below = [], []
    for customer in customers:
        value = customer[column]
        if value is not None:
            (above if value > cutoff else below).append(customer)
    return above, below


def compare(groups, column, label, comparisons, *, rate=False, any_acceptance=False):
    samples = [
        [customer[column] for customer in group if customer[column] is not None]
        for group in groups
    ]
    if any_acceptance:
        samples = [[int(value > 0) for value in sample] for sample in samples]
    first, second = samples
    if min(len(first), len(second)) < 2:
        print(f"  {label}: too few known values to compare.")
        return None

    scale = 100 if rate else 1
    first_mean, second_mean = mean(first) * scale, mean(second) * scale
    difference = first_mean - second_mean
    # Large-sample interval with separate group variances and a Bonferroni adjustment.
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * comparisons))
    margin = critical * scale * math.sqrt(
        variance(first) / len(first) + variance(second) / len(second)
    )
    low, high = difference - margin, difference + margin
    suffix = "%" if rate else ""
    unit = " percentage points" if rate else ""
    print(
        f"  {label}: {first_mean:.1f}{suffix} vs. {second_mean:.1f}{suffix} "
        f"(difference {difference:+.1f}{unit}, range {low:+.1f} to {high:+.1f}; "
        f"{len(first):,} vs. {len(second):,} customers)."
    )
    return 1 if low > 0 else -1 if high < 0 else 0


def main():
    customers = read_customers()
    print("1. Do households with teenagers shop differently?")
    teen_groups = split_customers(customers, "TEENHOME", 0)
    print("   Households with at least one teenager vs. all households without teenagers.")
    shopping = [
        compare(teen_groups, column, label, len(SHOPPING))
        for column, label in SHOPPING.items()
    ]
    clear = sum(result in (-1, 1) for result in shopping)
    if clear:
        print(f"   Yes. The data show a clear difference on {clear} of {len(SHOPPING)} shopping measures.")
    else:
        print("   The data show no clear difference on the shopping measures compared.")

    print()
    print("2. Do big wine buyers respond to campaigns more often?")
    wine_spending = sorted(
        customer["MNTWINES"] for customer in customers if customer["MNTWINES"] is not None
    )
    # Include all ties at the lower edge of the top quarter.
    cutoff = wine_spending[len(wine_spending) - math.ceil(len(wine_spending) / 4)]
    big_buyers = [
        customer for customer in customers
        if customer["MNTWINES"] is not None and customer["MNTWINES"] >= cutoff
    ]
    other_buyers = [
        customer for customer in customers
        if customer["MNTWINES"] is not None and customer["MNTWINES"] < cutoff
    ]
    print(f"   Biggest wine buyers (roughly the top quarter, spending {cutoff:g} or more) "
          "vs. all other customers with known wine spending.")
    groups = big_buyers, other_buyers
    latest = compare(groups, "RESPONSE+", "Accepted the latest campaign", 2, rate=True)
    earlier = compare(
        groups, "ACCEPTEDCMPOVERALL", "Accepted at least one of five earlier campaigns",
        2, rate=True, any_acceptance=True,
    )
    if latest == earlier == 1:
        print("   Yes. Big wine buyers accepted offers more often in both comparisons.")
    elif 1 in (latest, earlier):
        period = "the latest campaign" if latest == 1 else "the earlier campaigns"
        print(f"   Big wine buyers had a clearly higher response rate for {period}.")
    else:
        print("   The data show no clear evidence of a higher response rate for big wine buyers.")

    print()
    print("The ranges give approximate 95% confidence across the comparisons within each question.")
    print("These are historical comparisons. They estimate neither the extra sales from mailing or "
          "calling nor whether customers will stay.")


if __name__ == "__main__":
    main()
