"""Spot questionable records and unusual spending among similar households."""
from collections import defaultdict
from math import exp, log, log1p
from statistics import median, quantiles

from demo_marketing_01_remember import customers
from demo_marketing_02_guess import NEIGHBORS, nearest

INCOME = "INCOME"
FAMILY = ("KIDHOME", "TEENHOME")
SPEND = "MNTTOTAL"


def fences(values, width):
    lower, _, upper = quantiles(values, n=4, method="inclusive")
    spread = upper - lower
    return lower - width * spread, upper + width * spread


def main():
    records = list(customers())
    incomes = [row[INCOME] for _, row in records if (row.get(INCOME) or 0) > 0]
    low = exp(fences([log(value) for value in incomes], 2.5)[0])
    high = fences(incomes, 1.5)[1]

    print("1. Customer records to check for possible data entry errors")
    print(f"Review nonpositive incomes, unusually low or high incomes "
          f"(below {low:,.0f} or above {high:,.0f}), and negative spending.")
    print("Income cutoffs use the middle half of reported incomes, with a relative cutoff at the low end.")
    print("CSV line numbers include the header as line 1. Check against the original records.")
    groups = defaultdict(list)
    flagged = incomplete = 0
    for line, row in records:
        issues = [
            f"{column} is {amount:,.0f}"
            for column, amount in row.items()
            if column.startswith("MNT") and isinstance(amount, (float, int)) and amount < 0
        ]
        issues = [issue.replace("MNTREGULARPRODS", "regular-product spending") for issue in issues]
        income = row.get(INCOME)
        if income is not None and (income <= 0 or income < low or income > high):
            issues.append(f"unusual income of {income:,.0f}")
        family = tuple(row.get(column) for column in FAMILY)
        if issues:
            flagged += 1
            print(f"  Line {line:,}  {', '.join(issues)}")
        elif None in (*family, income, row.get(SPEND)):
            incomplete += 1
        else:
            groups[family].append((line, row))
    print(f"{flagged:,} of {len(records):,} records flagged for review.")

    print("\n2. Customers who spend far more or far less than similar households")
    print(f"Each customer is compared with up to {NEIGHBORS} other households closest in income")
    print("with the same numbers of children and teens at home. At least 10 peers are required.")
    print("The cutoff uses the middle half of peer spending on a relative scale,")
    print("so the threshold reflects how much spending varies among those peers.")
    print("Spending uses the file's recorded total, which excludes gold products.")
    print(f"Excluded {flagged:,} records for review and {incomplete:,} with missing comparison data.")

    results = {"More": [], "Less": []}
    sparse = 0
    for family, group in groups.items():
        if len(group) <= 10:
            sparse += len(group)
            continue
        for line, row in group:
            peers = nearest(row, [peer for other, peer in group if other != line], (INCOME,), SPEND)
            spending = [peer[SPEND] for peer in peers]
            lower, upper = fences([log1p(value) for value in spending], 1.5)
            actual, typical = row[SPEND], median(spending)
            relative = log1p(actual)
            if relative > upper:
                results["More"].append((relative - upper, line, row[INCOME], family, actual, typical))
            elif relative < lower:
                results["Less"].append((lower - relative, line, row[INCOME], family, actual, typical))
    print(f"Skipped {sparse:,} additional records with fewer than 10 peers.")

    for label, matches in results.items():
        print(f"\n{label} than similar households ({len(matches):,} customers)")
        if matches:
            print(f"{'CSV line':>8}  {'Income':>10}  {'Children':>8}  {'Teens':>5}"
                  f"  {'Spent':>8}  {'Peer median':>11}")
        for _, line, income, (children, teens), actual, typical in sorted(matches, reverse=True):
            print(f"{line:8,}  {income:10,.0f}  {children:8.0f}  {teens:5.0f}"
                  f"  {actual:8,.0f}  {typical:11,.1f}")


if __name__ == "__main__":
    main()
