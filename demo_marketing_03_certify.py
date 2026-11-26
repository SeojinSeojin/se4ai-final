"""Compare shopping and campaign outcomes in the MOOT marketing data."""

import csv
import math
from pathlib import Path
from statistics import NormalDist, fmean, variance


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SHOPPING = {
    "Total product spend": "MNTTOTAL",
    "Wine spend": "MNTWINES",
    "Discounted purchases": "NUMDEALSPURCHASES",
    "Online purchases": "NUMWEBPURCHASES",
    "Catalog purchases": "NUMCATALOGPURCHASES",
    "In-store purchases": "NUMSTOREPURCHASES",
}
PAST_CAMPAIGNS = tuple(f"ACCEPTEDCMP{i}" for i in range(1, 6))


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        return [
            {
                header.rstrip("+-"): (
                    None if value == "?" else
                    float(value) if header[0].isupper() else value
                )
                for header, value in row.items()
                if not header.endswith("X")
            }
            for row in csv.DictReader(source)
        ]


def compare(first, second, scale=1, comparisons=1):
    """Return group averages and an approximate interval for their difference."""
    left, right = fmean(first) * scale, fmean(second) * scale
    se = scale * math.sqrt(variance(first) / len(first) + variance(second) / len(second))
    # Bonferroni adjustment covers the full set of comparisons in a question.
    margin = NormalDist().inv_cdf(1 - 0.05 / (2 * comparisons)) * se
    gap = left - right
    return left, right, gap - margin, gap + margin


def show_shopping(customers):
    teens = [row for row in customers if row["TEENHOME"] is not None and row["TEENHOME"] > 0]
    no_teens = [row for row in customers if row["TEENHOME"] == 0]
    results = []
    for label, column in SHOPPING.items():
        first = [row[column] for row in teens if row[column] is not None]
        second = [row[column] for row in no_teens if row[column] is not None]
        results.append((label, compare(first, second, comparisons=len(SHOPPING))))

    print("Do households with teenagers shop differently?")
    differences = sum(low > 0 or high < 0 for _, (_, _, low, high) in results)
    if differences:
        print(f"Yes. The data show clear differences on {differences} of "
              f"{len(results)} shopping measures.")
    else:
        print("There is no clear difference on the shopping measures checked.")
    print(f"Compared {len(teens):,} customers with teens at home and "
          f"{len(no_teens):,} without. Both groups can include younger children.")
    for label, (left, right, low, high) in results:
        print(f"  {label}: {left:,.1f} vs {right:,.1f} per customer "
              f"(gap {left - right:+,.1f}, range {low:+,.1f} to {high:+,.1f})")


def accepted_earlier(row):
    values = [row[column] for column in PAST_CAMPAIGNS]
    if 1 in values:
        return 1
    return None if None in values else 0


def show_campaigns(customers):
    ranked = sorted(row["MNTWINES"] for row in customers if row["MNTWINES"] is not None)
    cutoff = ranked[-math.ceil(len(ranked) / 4)]
    big = [row for row in customers if row["MNTWINES"] is not None and row["MNTWINES"] >= cutoff]
    rest = [row for row in customers if row["MNTWINES"] is not None and row["MNTWINES"] < cutoff]
    results = []
    for label, outcome in (
        ("Latest campaign", lambda row: row["RESPONSE"]),
        ("Accepted at least one of five earlier campaigns", accepted_earlier),
    ):
        first = [value for row in big if (value := outcome(row)) is not None]
        second = [value for row in rest if (value := outcome(row)) is not None]
        results.append((label, compare(first, second, scale=100, comparisons=2)))

    print("\nDo big wine buyers respond to campaigns more than everyone else?")
    if all(low > 0 for _, (_, _, low, _) in results):
        print("Yes. They responded more often to the latest campaign and were more likely "
              "to have accepted an earlier offer.")
    elif results[0][1][2] > 0:
        print("Yes for the latest campaign. The earlier campaign comparison is less clear.")
    elif results[0][1][3] < 0:
        print("For the latest campaign, big wine buyers responded less often.")
    else:
        print("For the latest campaign, the difference is unclear.")
    print(f"Big wine buyers are the top quarter by recorded wine spend, including ties "
          f"at {cutoff:g} ({len(big):,} customers vs {len(rest):,} other customers).")
    for label, (left, right, low, high) in results:
        print(f"  {label}: {left:.1f}% vs {right:.1f}% "
              f"(gap {left - right:+.1f} percentage points, range {low:+.1f} to {high:+.1f})")


def main():
    customers = read_customers()
    show_shopping(customers)
    show_campaigns(customers)
    print("\nThe ranges are approximate 95% confidence ranges, accounting for the "
          "multiple comparisons within each question. Missing values are left out "
          "of the comparisons that need them.")
    print("These are historical comparisons. Wine spending may overlap with the campaign period. "
          "To see whether this segment is worth the mail or phone budget, use wine spending "
          "recorded before outreach and compare contacted customers with a randomly selected "
          "group that receives no outreach. Track purchases, response, and retention.")


if __name__ == "__main__":
    main()
