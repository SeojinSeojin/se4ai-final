"""Compare shopping and campaign response in the customer export."""

import csv
from math import sqrt
from statistics import NormalDist, mean, quantiles, variance

from demo_marketing_01_remember import CHANNELS, DATA, number
from demo_marketing_02_guess import RESPONSE


TEENS = "TEENHOME"
WINE = "MNTWINES"
SHOPPING = (*zip(CHANNELS, ("Online purchases", "Catalog purchases", "Store purchases")),
            ("MNTTOTAL", "Total product spending"))


def compare(group, rest, comparisons=1):
    """Return group means and an approximate confidence interval for their gap."""
    first, second = mean(group), mean(rest)
    error = sqrt(variance(group) / len(group) + variance(rest) / len(rest))
    margin = NormalDist().inv_cdf(1 - 0.05 / (2 * comparisons)) * error
    gap = first - second
    return first, second, gap - margin, gap + margin


def main():
    fields = (TEENS, WINE, RESPONSE, *(field for field, _ in SHOPPING))
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        customers = [{field: number(row, field) for field in fields}
                     for row in csv.DictReader(source)]

    with_teens = [row for row in customers if row[TEENS] is not None and row[TEENS] > 0]
    without_teens = [row for row in customers if row[TEENS] == 0]

    print("Do families with teenagers shop differently?")
    print(f"Comparing {len(with_teens):,} customers with at least one teen at home "
          f"with {len(without_teens):,} customers with no teens at home.")
    differences = []
    for field, label in SHOPPING:
        teens, others = ([row[field] for row in group if row[field] is not None]
                         for group in (with_teens, without_teens))
        first, second, low, high = compare(teens, others, len(SHOPPING))
        if low > 0 or high < 0:
            differences.append(label.lower())
        print(f"  {label} averaged {first:,.2f} vs. {second:,.2f} "
              f"(gap {first - second:+,.2f}, range {low:+,.2f} to {high:+,.2f}).")
    if differences:
        print(f"Yes. The clearest differences were in {', '.join(differences)}.")
    else:
        print("The shopping measures we compared showed no clear differences.")
    print("The ranges account for checking four shopping measures at once.")

    print("\nDo big wine buyers respond more often?")
    known_wine = [row for row in customers if row[WINE] is not None]
    cutoff = quantiles([row[WINE] for row in known_wine], n=4, method="inclusive")[2]
    big, rest = [], []
    for row in known_wine:
        if row[RESPONSE] is not None:
            (big if row[WINE] >= cutoff else rest).append(row[RESPONSE])
    first, second, low, high = compare(big, rest)
    if low > 0:
        print("Yes. Big wine buyers responded more often to the recorded campaign.")
    elif high < 0:
        print("No. Big wine buyers responded less often to the recorded campaign.")
    else:
        print("There was no clear difference in response to the recorded campaign.")
    print(f"Customers who spent {cutoff:,.0f} or more on wine (roughly the top quarter) "
          f"responded at {first:.1%} ({sum(big):,}/{len(big):,}), "
          f"versus {second:.1%} ({sum(rest):,}/{len(rest):,}) among other buyers.")
    print(f"That's a gap of {100 * (first - second):+.1f} percentage points "
          f"(95% confidence range {100 * low:+.1f} to {100 * high:+.1f}).")
    print("\nEach comparison uses records with known values for that measure. "
          "These are historical differences between groups. "
          "The results can help choose whom to include in a small outreach test.")


if __name__ == "__main__":
    main()
