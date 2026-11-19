"""Compare observed shopping habits and campaign response in the marketing data."""

from math import sqrt
from pathlib import Path
from statistics import NormalDist, quantiles

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SHOPPING = {
    "MNTTOTAL": "Recorded total spend",
    "NUMDEALSPURCHASES+": "Purchases on a deal",
    "NUMWEBPURCHASES+": "Online purchases",
    "NUMCATALOGPURCHASES+": "Catalog purchases",
    "NUMSTOREPURCHASES+": "In-store purchases",
}


def observed(rows, column):
    return [row[column] for row in rows if row[column] != "?"]


def compare(first, second, column, comparisons=1):
    """Summarize two groups and estimate a large-sample interval for their gap."""
    a = ezr.adds(observed(first, column))
    b = ezr.adds(observed(second, column))
    if min(a.n, b.n) < 2:
        raise ValueError(f"Too few observations to compare {column}")
    standard_error = sqrt(ezr.div(a) ** 2 / a.n + ezr.div(b) ** 2 / b.n)
    margin = NormalDist().inv_cdf(1 - 0.05 / (2 * comparisons)) * standard_error
    gap = a.mu - b.mu
    return a, b, gap - margin, gap + margin


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    rows = [dict(zip(header, row)) for row in source]

    teens = [row for row in rows if row["TEENHOME"] != "?" and row["TEENHOME"] > 0]
    no_teens = [row for row in rows if row["TEENHOME"] == 0]
    shopping = {
        label: compare(teens, no_teens, column, comparisons=len(SHOPPING))
        for column, label in SHOPPING.items()
    }
    differs = any(low > 0 or high < 0 for _, _, low, high in shopping.values())
    answer = "Yes, on some measures." if differs else "No clear difference on these measures."
    print(f"Do households with teenagers shop differently? {answer}")
    print(f"Comparing {len(teens):,} customers with teens and {len(no_teens):,} without.")
    for label, (a, b, low, high) in shopping.items():
        if low > 0:
            result = "higher with teens"
        elif high < 0:
            result = "lower with teens"
        else:
            result = "no clear difference"
        print(f"  {label}: {a.mu:,.2f} vs {b.mu:,.2f} per customer ({result}).")
    print("Differences are judged using 95% confidence across all five comparisons.")

    cutoff = quantiles(observed(rows, "MNTWINES"), n=4, method="inclusive")[2]
    known_wine = [row for row in rows if row["MNTWINES"] != "?"]
    big = [row for row in known_wine if row["MNTWINES"] >= cutoff]
    other = [row for row in known_wine if row["MNTWINES"] < cutoff]
    a, b, low, high = compare(big, other, "RESPONSE+")
    if low > 0:
        answer = "Yes, they responded more often to the latest campaign."
    elif high < 0:
        answer = "No, they responded less often to the latest campaign."
    else:
        answer = "The latest campaign shows no clear difference."
    print(f"\nDo big wine buyers respond more than everyone else? {answer}")
    print(f"Big wine buyers are roughly the top quarter by wine spend ({cutoff:,.2f} or more).")
    print(f"  Response rate: {a.mu:.1%} among {a.n:,} big wine buyers vs "
          f"{b.mu:.1%} among {b.n:,} other customers.")
    print(f"  Gap: {(a.mu - b.mu) * 100:+.1f} percentage points "
          f"(95% confidence interval: {low * 100:+.1f} to {high * 100:+.1f}).")
    print("\nThese are patterns in past customer records. The comparisons do not measure "
          "how much extra response either mail or phone would generate.")


if __name__ == "__main__":
    main()
