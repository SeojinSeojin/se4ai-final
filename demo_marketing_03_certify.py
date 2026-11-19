"""Compare shopping and campaign outcomes for two customer segments."""

from math import sqrt
from pathlib import Path
from statistics import NormalDist, quantiles

import ezr


SHOPPING = (
    ("Total recorded spending", "MNTTOTAL"),
    ("Wine spending", "MNTWINES"),
    ("Deal purchases", "NUMDEALSPURCHASES+"),
    ("Online purchases", "NUMWEBPURCHASES+"),
    ("Catalog purchases", "NUMCATALOGPURCHASES+"),
    ("In-store purchases", "NUMSTOREPURCHASES+"),
)
CAMPAIGNS = (
    ("Responded to the latest campaign", "RESPONSE+", bool),
    ("Accepted at least one earlier campaign", "ACCEPTEDCMPOVERALL", bool),
)
# Approximate simultaneous 95% intervals for the planned comparisons.
CRITICAL = NormalDist().inv_cdf(1 - 0.05 / (2 * (len(SHOPPING) + len(CAMPAIGNS))))


def compare(label, first, second, index, transform=float, rate=False):
    """Print group means and an interval for their difference."""
    a, b = (
        ezr.adds(transform(row[index]) for row in group if row[index] != "?")
        for group in (first, second)
    )
    if min(a.n, b.n) < 2:
        print(f"  {label} — too few recorded values to compare")
        return None

    scale = 100 if rate else 1
    difference = scale * (a.mu - b.mu)
    margin = scale * CRITICAL * sqrt(ezr.div(a)**2 / a.n + ezr.div(b)**2 / b.n)
    low, high = difference - margin, difference + margin
    suffix = "%" if rate else ""
    units = " percentage points" if rate else ""
    print(
        f"  {label} — {scale * a.mu:,.2f}{suffix} (n={a.n:,}) vs "
        f"{scale * b.mu:,.2f}{suffix} (n={b.n:,}). "
        f"Gap {difference:+,.2f}{units} [{low:+,.2f} to {high:+,.2f}]."
    )
    return low, high


def split(rows, index, belongs):
    recorded = [row for row in rows if row[index] != "?"]
    return (
        [row for row in recorded if belongs(row[index])],
        [row for row in recorded if not belongs(row[index])],
    )


def main():
    source = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    table = ezr.Tbl(ezr.csv(str(source)))
    columns = {name: i for i, name in enumerate(table.names)}

    teenagers, no_teenagers = split(table.rows, columns["TEENHOME"], bool)
    print("Do households with teenagers shop differently?")
    print(
        f"With teenagers ({len(teenagers):,}) vs without teenagers "
        f"({len(no_teenagers):,}, including households with younger children)."
    )
    differences = []
    for label, name in SHOPPING:
        interval = compare(label, teenagers, no_teenagers, columns[name])
        if interval and (interval[0] > 0 or interval[1] < 0):
            differences.append(f"{'higher' if interval[0] > 0 else 'lower'} {label.lower()}")
    if differences:
        print("Yes. Households with teenagers averaged " + ", ".join(differences) + ".")
    else:
        print("The comparisons did not establish a difference in average shopping.")

    wine_index = columns["MNTWINES"]
    cutoff = quantiles(
        [row[wine_index] for row in table.rows if row[wine_index] != "?"],
        n=4, method="inclusive",
    )[-1]
    big_buyers, other_buyers = split(table.rows, wine_index, lambda spend: spend >= cutoff)
    print("\nDo big wine buyers respond more to campaigns?")
    print(
        f"Top quarter by recorded wine spending ({cutoff:,.0f} or more, "
        f"including ties, {len(big_buyers):,}) vs other customers with "
        f"recorded wine spending ({len(other_buyers):,})."
    )
    latest, _ = [
        compare(label, big_buyers, other_buyers, columns[name], transform, rate=True)
        for label, name, transform in CAMPAIGNS
    ]
    if latest and latest[0] > 0:
        print("Yes. Big wine buyers responded more often to the latest campaign.")
    elif latest and latest[1] < 0:
        print("Big wine buyers responded less often to the latest campaign.")
    else:
        print("The latest campaign data do not establish a higher response rate for big wine buyers.")

    print(
        "\nBrackets show approximate 95% confidence ranges for the gaps, "
        "adjusted for the eight comparisons. Each comparison uses recorded values only."
    )
    print(
        "These are historical comparisons. To measure how many extra responses a "
        "mailing or call generates, randomly hold back some customers in each group."
    )


if __name__ == "__main__":
    main()
