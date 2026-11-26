"""Compare observed shopping and campaign behavior in the MOOT CSV."""

import csv
from math import ceil, sqrt
from pathlib import Path
from statistics import NormalDist, mean, variance


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"

SHOPPING = (
    ("MNTTOTAL", "Recorded total spending"),
    ("NUMSTOREPURCHASES+", "In-store purchases"),
    ("NUMWEBPURCHASES+", "Online purchases"),
    ("NUMCATALOGPURCHASES+", "Catalog purchases"),
    ("NUMDEALSPURCHASES+", "Purchases made with a deal"),
)


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        return [
            {
                name: None if value == "?" else float(value) if name[0].isupper() else value
                for name, value in row.items()
                if not name.endswith("X")
            }
            for row in csv.DictReader(source)
        ]


def observed(customers, column):
    return [customer[column] for customer in customers if customer[column] is not None]


def compare(first, second, column, comparisons=1):
    a, b = observed(first, column), observed(second, column)
    if min(len(a), len(b)) < 2:
        return None
    a_mean, b_mean = mean(a), mean(b)
    gap = a_mean - b_mean
    standard_error = sqrt(variance(a) / len(a) + variance(b) / len(b))
    margin = NormalDist().inv_cdf(1 - 0.05 / (2 * comparisons)) * standard_error
    return a_mean, b_mean, len(a), len(b), gap - margin, gap + margin


def shopping_answer(customers):
    teens = [c for c in customers if c["TEENHOME"] is not None and c["TEENHOME"] > 0]
    no_teens = [c for c in customers if c["TEENHOME"] == 0]
    print("Do households with teenagers shop differently?")
    rows = [(label, compare(teens, no_teens, col, len(SHOPPING))) for col, label in SHOPPING]
    clear = [label.lower() for label, result in rows if result and result[4] * result[5] > 0]
    if clear:
        print("Yes. The clearest differences were in " + ", ".join(clear) + ".")
    else:
        print("The data does not show a clear difference on the measures checked.")
    print("The comparison group is all households without teenagers, including those without children.")
    print("Averages per customer are shown for households with teens versus those without.")
    for label, result in rows:
        if result is None:
            print(f"  {label}: too few recorded values.")
            continue
        a, b, n_a, n_b, lo, hi = result
        print(f"  {label}: {a:,.2f} vs {b:,.2f} ({n_a:,} vs {n_b:,} customers).")
        print(f"    Estimated gap (with teens minus without): {lo:+,.2f} to {hi:+,.2f}.")
    print("The ranges account for checking five measures at once (roughly 95% confidence overall).")


def wine_answer(customers):
    print("\nDo big wine buyers respond to campaigns more often?")
    spending = sorted(observed(customers, "MNTWINES"), reverse=True)
    if not spending:
        print("There are no recorded wine spending amounts.")
        return
    cutoff = spending[ceil(len(spending) / 4) - 1]
    big = [c for c in customers if c["MNTWINES"] is not None and c["MNTWINES"] >= cutoff]
    rest = [c for c in customers if c["MNTWINES"] is not None and c["MNTWINES"] < cutoff]
    result = compare(big, rest, "RESPONSE+")
    print(f"Big wine buyers are the top quarter by recorded wine spending ({cutoff:g} or more, including ties).")
    if result is None:
        print("There are too few recorded campaign outcomes to compare the groups.")
        return
    a, b, n_a, n_b, lo, hi = result
    if lo > 0:
        print("Yes. Big wine buyers responded more often to the latest campaign.")
    elif hi < 0:
        print("No. Big wine buyers responded less often to the latest campaign.")
    else:
        print("The latest campaign data does not show a clear difference.")
    print(f"  Response rate: {a:.1%} among big wine buyers ({n_a:,} customers) "
          f"vs {b:.1%} among other buyers ({n_b:,} customers).")
    print(f"  Estimated lift: {(a - b) * 100:+.1f} percentage points "
          f"(roughly 95% confidence, {lo * 100:+.1f} to {hi * 100:+.1f}).")


def main():
    customers = load_customers()
    shopping_answer(customers)
    wine_answer(customers)
    print("\nThese are historical comparisons. They do not establish that contacting either group "
          "would generate extra sales or improve retention.")


if __name__ == "__main__":
    main()
