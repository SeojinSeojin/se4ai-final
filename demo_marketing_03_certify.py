"""Compare observed shopping and campaign response across customer groups."""

from math import ceil, sqrt
from pathlib import Path
from statistics import NormalDist

import ezr


SHOPPING = (
    ("NUMSTOREPURCHASES+", "Store purchases"),
    ("NUMWEBPURCHASES+", "Web purchases"),
    ("NUMCATALOGPURCHASES+", "Catalog purchases"),
    ("NUMDEALSPURCHASES+", "Purchases on a deal"),
)
CAMPAIGNS = (
    ("RESPONSE+", "Latest campaign"),
    ("ACCEPTEDCMPOVERALL", "At least one of the five earlier campaigns"),
)


def compare(groups, column, comparisons, response=False):
    """Print an approximate confidence interval for the difference in means."""
    # Historical campaign acceptance is a count. Treat any acceptance as a yes.
    stats = [
        ezr.adds((row[column] > 0) if response else row[column]
                 for row in group if row[column] != "?")
        for group in groups
    ]
    first, second = stats
    difference = first.mu - second.mu
    standard_error = sqrt(sum(ezr.div(s)**2 / s.n for s in stats))
    # Bonferroni adjustment covers all comparisons within this question.
    margin = NormalDist().inv_cdf(1 - .05 / (2 * comparisons)) * standard_error
    low, high = difference - margin, difference + margin
    if response:
        averages = f"{first.mu:.1%} vs {second.mu:.1%}"
        interval = f"{100 * low:+.1f} to {100 * high:+.1f} percentage points"
    else:
        averages = f"{first.mu:.2f} vs {second.mu:.2f}"
        interval = f"{low:+.2f} to {high:+.2f} purchases per customer"
    print(f"  {averages} (n={first.n:,} vs {second.n:,}), difference {interval}")
    return (low > 0) - (high < 0)


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    table = ezr.Tbl(ezr.csv(str(path)))
    columns = {name: i for i, name in enumerate(table.names) if i in table.cols}

    teenagers = ([], [])
    wine_rows = []
    teen = columns["TEENHOME"]
    wine = columns["MNTWINES"]
    for row in table.rows:
        if row[teen] != "?":
            teenagers[int(row[teen] == 0)].append(row)
        if row[wine] != "?":
            wine_rows.append(row)

    print("Do households with teenagers shop differently?")
    print("  One or more teenagers at home vs none, including households without children.")
    print("  The ranges are approximate 95% confidence intervals, adjusted for each question.")
    shopping_findings = []
    for name, label in SHOPPING:
        print(f"  {label}")
        result = compare(teenagers, columns[name], len(SHOPPING))
        if result:
            direction = "more" if result > 0 else "fewer"
            shopping_findings.append(f"{direction} {label.lower()}")
        else:
            print("  No clear difference on this measure.")
    if shopping_findings:
        print("  Yes. Households with teenagers made " + ", ".join(shopping_findings) + ".")
    else:
        print("  The data do not show a clear difference on these shopping measures.")

    spending = sorted(row[wine] for row in wine_rows)
    cutoff = spending[ceil(.75 * len(spending)) - 1]
    buyers = ([], [])
    for row in wine_rows:
        buyers[int(row[wine] < cutoff)].append(row)

    print()
    print("Do big wine buyers respond to campaigns more often?")
    print(f"  Customers who spent {cutoff:g} or more on wine (roughly the top quarter,")
    print("  including ties at the cutoff) vs all other customers with known wine spending.")
    campaign_results = []
    for name, label in CAMPAIGNS:
        print(f"  {label}")
        campaign_results.append(compare(buyers, columns[name], len(CAMPAIGNS), response=True))
    for (_, label), result in zip(CAMPAIGNS, campaign_results):
        finding = {1: "big wine buyers responded more often",
                   0: "there was no clear difference",
                   -1: "big wine buyers responded less often"}[result]
        print(f"  {label} — {finding}.")
    print("  These comparisons describe past behavior. They cannot tell us how many")
    print("  extra responses a new mailing or phone call would generate.")


if __name__ == "__main__":
    main()
