"""Compare observed customer groups on shopping and campaign response."""

from math import sqrt
from pathlib import Path
from statistics import NormalDist, quantiles

import ezr


SHOPPING = (
    ("MNTTOTAL", "Total spending", False),
    ("MNTWINES", "Wine spending", False),
    ("NUMDEALSPURCHASES+", "Purchases on deal", False),
    ("NUMWEBPURCHASES+", "Online purchases", False),
    ("NUMCATALOGPURCHASES+", "Catalog purchases", False),
    ("NUMSTOREPURCHASES+", "In-store purchases", False),
)
CAMPAIGNS = (
    ("RESPONSE+", "Accepted the latest campaign", True),
    ("ACCEPTEDCMPOVERALL", "Accepted at least one earlier campaign", True),
)


def values(rows, index):
    return [row[index] for row in rows if row[index] != "?"]


def split(rows, index, cutoff):
    above, below = [], []
    for row in rows:
        value = row[index]
        if value != "?":
            (above if value >= cutoff else below).append(row)
    return above, below


def compare(groups, columns, outcomes):
    # Bonferroni adjustment gives approximately 95% simultaneous coverage
    # within each question. The two groups can have different variances.
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * len(outcomes)))
    confirmed = {}
    for name, label, is_rate in outcomes:
        samples = [values(rows, columns[name]) for rows in groups]
        if is_rate:
            samples = [[int(value > 0) for value in sample] for sample in samples]
        first, second = [ezr.adds(sample) for sample in samples]
        if min(first.n, second.n) < 2:
            print(f"  {label}: too few recorded values to compare.")
            continue
        difference = first.mu - second.mu
        margin = critical * sqrt(first.sd**2 / first.n + second.sd**2 / second.n)
        low, high = difference - margin, difference + margin
        confirmed[name] = 1 if low > 0 else -1 if high < 0 else 0
        if is_rate:
            averages = f"{first.mu:.1%} vs {second.mu:.1%}"
            interval = f"{100 * low:+.1f} to {100 * high:+.1f} percentage points"
        else:
            averages = f"{first.mu:,.1f} vs {second.mu:,.1f}"
            interval = f"{low:+,.1f} to {high:+,.1f}"
        print(f"  {label}: {averages} (difference range {interval}).")
    return confirmed


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    columns = {column.txt: column.at for column in table.cols.values()}

    print("1. Do households with teenagers shop differently?")
    teen_groups = split(table.rows, columns["TEENHOME"], 1)
    print(f"With teenagers ({len(teen_groups[0]):,}) vs without ({len(teen_groups[1]):,}).")
    shopping = compare(teen_groups, columns, SHOPPING)
    shifts = [
        f"{'higher' if shopping[name] > 0 else 'lower'} {label.lower()}"
        for name, label, _ in SHOPPING if shopping.get(name)
    ]
    if shifts:
        print("Yes. Households with teenagers averaged " + ", ".join(shifts) + ".")
    else:
        print("The data did not establish a difference on the shopping measures above.")

    print("\n2. Do big wine buyers respond to campaigns more often?")
    wine_index = columns["MNTWINES"]
    cutoff = quantiles(values(table.rows, wine_index), n=4, method="inclusive")[-1]
    wine_groups = split(table.rows, wine_index, cutoff)
    print(f"Top quarter by wine spending, including ties at {cutoff:,.2f} "
          f"({len(wine_groups[0]):,}), vs all other buyers ({len(wine_groups[1]):,}).")
    campaigns = compare(wine_groups, columns, CAMPAIGNS)
    latest = campaigns.get("RESPONSE+")
    earlier = campaigns.get("ACCEPTEDCMPOVERALL")
    if latest == earlier == 1:
        print("Yes. Big wine buyers accepted the latest campaign and earlier campaigns more often.")
    else:
        for period, result in (("the latest campaign", latest), ("earlier campaigns", earlier)):
            if result in (-1, 1):
                direction = "more" if result == 1 else "less"
                print(f"Big wine buyers accepted {period} {direction} often.")
            else:
                print(f"The data did not establish a difference for {period}.")

    print("\nRanges are approximate 95% confidence intervals adjusted within each "
          "question. Missing values are skipped for each comparison.")
    print("These are historical group averages. They do not measure how much "
          "an extra mailing or call would change response.")


if __name__ == "__main__":
    main()
