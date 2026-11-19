"""Flag questionable records and unusually high or low household spending."""

from collections import defaultdict
from math import exp, isfinite, log
from pathlib import Path
from statistics import median, quantiles
from textwrap import fill

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PRODUCTS = (
    "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS", "MNTFISHPRODUCTS",
    "MNTSWEETPRODUCTS", "MNTGOLDPRODS",
)
SPENDING = PRODUCTS + ("MNTTOTAL", "MNTREGULARPRODS")
FAMILY = ("KIDHOME", "TEENHOME")
LABELS = {"MNTTOTAL": "recorded total spending",
          "MNTREGULARPRODS": "regular-product spending"}


def number(value):
    return type(value) in (int, float) and isfinite(value)


def money(value):
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.0f}"


def review_records(records):
    incomes = [log(row["INCOME"]) for _, row in records
               if number(row["INCOME"]) and row["INCOME"] > 0]
    low, _, high = quantiles(incomes)
    spread = 1.5 * (high - low)
    lower, upper = exp(low - spread), exp(high + spread)

    print("1. Records to check for possible data errors")
    print(f"   Unusual income falls outside {money(lower)}–{money(upper)},")
    print("   using a standard outlier rule on the income ratio scale.")
    print("   Line numbers refer to the CSV, with its header on line 1.")
    clean, flagged = [], 0
    for line, row in records:
        reasons = []
        income = row["INCOME"]
        if number(income):
            if income <= 0:
                reasons.append(f"nonpositive income ({money(income)})")
            elif not lower <= income <= upper:
                reasons.append(f"unusual income ({money(income)})")
        for field in SPENDING:
            amount = row[field]
            if number(amount) and amount < 0:
                reasons.append(f"{LABELS.get(field, field)} is negative ({money(amount)})")
        for field in ("INCOME", *FAMILY, *SPENDING):
            if row[field] != "?" and not number(row[field]):
                reasons.append(f"{field} has an invalid number ({row[field]!r})")
        if reasons:
            flagged += 1
            print(f"   Line {line:,} — " + ", ".join(reasons))
        else:
            clean.append((line, row))
    print(f"   {flagged:,} of {len(records):,} records flagged for review.")
    return clean


def compare_spending(records):
    groups = defaultdict(list)
    incomplete = 0
    for line, row in records:
        family = tuple(row[key] for key in FAMILY)
        if not all(number(row[key]) for key in ("INCOME", *FAMILY, *PRODUCTS)):
            incomplete += 1
            continue
        spending = sum(row[key] for key in PRODUCTS)
        groups[family].append((line, row["INCOME"], spending))

    print("\n2. Customers who spend much more or less than similar households")
    print("   Spending adds up the six product categories, including gold products.")
    print("   Peers have the same numbers of children and teens and income within")
    print("   20%. Each comparison uses up to 30 closest incomes and at least 10 peers.")
    print("   High and low spenders fall beyond the peer group's top or bottom tenth")
    print("   and spend at least twice or at most half the peer median, respectively.")
    print("   Records flagged above are left out of these comparisons.")

    higher, lower = [], []
    compared, too_few = 0, 0
    for family, households in groups.items():
        for line, income, spending in households:
            nearby = sorted(
                (abs(other_income - income), other_line, other_spending)
                for other_line, other_income, other_spending in households
                if other_line != line and abs(other_income - income) <= 0.2 * income
            )[:30]
            if len(nearby) < 10:
                too_few += 1
                continue
            compared += 1
            amounts = [amount for _, _, amount in nearby]
            typical = median(amounts)
            bottom, *_, top = quantiles(amounts, n=10, method="inclusive")
            result = (spending - typical, line, income, family, spending, typical, len(nearby))
            if spending > top and spending >= 2 * typical:
                higher.append(result)
            if spending < bottom and spending <= typical / 2:
                lower.append(result)

    print(f"   Compared {compared:,} customers. Skipped {incomplete:,} with missing")
    print(f"   comparison data and {too_few:,} with too few comparable peers.")
    for label, results in (("Much higher", higher), ("Much lower", lower)):
        print(f"\n   {label} spending — {len(results):,} customers")
        if not results:
            continue
        lines = ", ".join(str(line) for line in sorted(result[1] for result in results))
        print(fill("CSV lines " + lines, width=76, initial_indent="   ",
                   subsequent_indent="   "))
        print("   Up to 10 examples with the largest dollar gaps follow.")
        for gap, line, income, (kids, teens), spending, typical, count in sorted(
            results, key=lambda result: (-abs(result[0]), result[1])
        )[:10]:
            direction = "above" if gap > 0 else "below"
            child_label = "child" if kids == 1 else "children"
            teen_label = "teen" if teens == 1 else "teens"
            print(f"   Line {line:,} — income {money(income)}, {kids} {child_label} and "
                  f"{teens} {teen_label}. Spent {money(spending)}, {money(abs(gap))} "
                  f"{direction} the median of {money(typical)} among {count} peers.")


def main():
    rows = ezr.csv(str(DATA))
    header = next(rows)
    records = [
        (line, dict(zip(header, row)))
        for line, row in enumerate(rows, start=2)
    ]
    print("Customer spending review\n")
    compare_spending(review_records(records))


if __name__ == "__main__":
    main()
