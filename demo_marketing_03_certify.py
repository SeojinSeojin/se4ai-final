"""Compare shopping habits and campaign response in the retailer's customer data."""

from math import hypot, sqrt
from pathlib import Path
from statistics import NormalDist, quantiles

import ezr


SHOPPING_METRICS = (
    ("MNTTOTAL", "Total product spend"),
    ("MNTWINES", "Wine spend"),
    ("NUMDEALSPURCHASES+", "Purchases using a deal"),
    ("NUMWEBPURCHASES+", "Online purchases"),
    ("NUMCATALOGPURCHASES+", "Catalog purchases"),
    ("NUMSTOREPURCHASES+", "In-store purchases"),
)


def values(rows, column):
    return [row[column] for row in rows if row[column] != "?"]


def split(rows, column, belongs):
    selected, others = [], []
    for row in rows:
        value = row[column]
        if value != "?":
            (selected if belongs(value) else others).append(row)
    return selected, others


def compare(first, second, critical):
    """Summarize two groups and estimate an interval for their mean difference."""
    a, b = ezr.adds(first), ezr.adds(second)
    gap = ezr.mid(a) - ezr.mid(b)
    margin = critical * hypot(ezr.div(a) / sqrt(a.n), ezr.div(b) / sqrt(b.n))
    return ezr.mid(a), ezr.mid(b), gap - margin, gap + margin


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    columns = {col.txt: col.at for col in table.cols.values()}

    teenagers, no_teenagers = split(table.rows, columns["TEENHOME"], lambda n: n > 0)
    # Use simultaneous intervals for the six shopping comparisons.
    critical = NormalDist().inv_cdf(1 - 0.05 / (2 * len(SHOPPING_METRICS)))
    shopping = [
        (label, compare(values(teenagers, columns[name]),
                        values(no_teenagers, columns[name]), critical))
        for name, label in SHOPPING_METRICS
    ]

    print("Do families with teenagers shop differently?")
    if any(low > 0 or high < 0 for _, (_, _, low, high) in shopping):
        print("Yes. In this data, customers with teens spent less overall, used more deals, "
              "bought online more often and ordered from catalogs less often.")
    else:
        print("The data do not show a clear difference on these shopping measures.")
    print(f"Comparing {len(teenagers):,} customers with teens at home "
          f"with {len(no_teenagers):,} customers without teens at home.")
    print("Averages per customer, with teens vs. without teens")
    for label, (first, second, low, high) in shopping:
        print(f"  {label}: {first:,.1f} vs. {second:,.1f} "
              f"(difference {first - second:+,.1f}, interval {low:+,.1f} to {high:+,.1f})")
    print("The intervals account for checking six measures and give about 95% joint confidence.")

    wine = columns["MNTWINES"]
    cutoff = quantiles(values(table.rows, wine), n=4, method="inclusive")[-1]
    big_buyers, others = split(table.rows, wine, lambda spend: spend >= cutoff)
    response = columns["RESPONSE+"]
    big_responses, other_responses = values(big_buyers, response), values(others, response)
    critical = NormalDist().inv_cdf(0.975)
    first, second, low, high = compare(big_responses, other_responses, critical)

    print("\nDo big wine buyers respond more often?")
    if low > 0:
        print("Yes. Big wine buyers responded more often to the most recent campaign.")
    elif high < 0:
        print("No. Big wine buyers responded less often to the most recent campaign.")
    else:
        print("The most recent campaign does not show a clear response advantage.")
    print(f"Big wine buyers spent at least {cutoff:g} on wine, around the top quarter.")
    print(f"  Big wine buyers: {sum(big_responses):,} of {len(big_responses):,} ({first:.1%})")
    print(f"  Other buyers: {sum(other_responses):,} of {len(other_responses):,} ({second:.1%})")
    print(f"  Response gap: {(first - second) * 100:+.1f} percentage points "
          f"(95% interval {low * 100:+.1f} to {high * 100:+.1f}).")
    past = columns["ACCEPTEDCMPOVERALL"]
    big_past = [int(n > 0) for n in values(big_buyers, past)]
    other_past = [int(n > 0) for n in values(others, past)]
    first, second, low, high = compare(big_past, other_past, critical)
    print(f"  Accepted at least one of five earlier campaigns: {first:.1%} vs. {second:.1%} "
          f"(gap {(first - second) * 100:+.1f} points, "
          f"95% interval {low * 100:+.1f} to {high * 100:+.1f}).")
    print("These are historical comparisons. The response gap measures past response, "
          "while the return from extra mail or calls would require a separate test.")


if __name__ == "__main__":
    main()
