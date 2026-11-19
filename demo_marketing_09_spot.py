"""Review suspicious records and spending differences between similar households."""

from collections import defaultdict
from heapq import nsmallest
from math import isfinite
from statistics import median, quantiles

import ezr
from demo_marketing_01_remember import DATA
from demo_marketing_02_guess import NEIGHBORS

FAMILY = ("KIDHOME", "TEENHOME")
FIELDS = {"INCOME": "Income", "KIDHOME": "Children at home", "TEENHOME": "Teens at home",
          "MNTTOTAL": "Total spending", "MNTREGULARPRODS": "Regular-product spending"}
MIN_PEERS = 10


def record_checks(row, spending, low_income, high_income):
    issues = []
    for name in ("INCOME", *FAMILY, *spending):
        value = row[name]
        label = FIELDS.get(name, name)
        if value == "?":
            continue
        if type(value) not in (int, float) or not isfinite(value):
            issues.append(f"{label} has an invalid value ({value})")
        elif value < 0 or (name == "INCOME" and value == 0):
            issues.append(f"{label} is {value:,g}")
        elif name in FAMILY and value % 1:
            issues.append(f"{label} is a fractional count ({value:g})")
        elif name == "INCOME" and (value < low_income or value > high_income):
            issues.append(f"Income of {value:,g} is at the {'low' if value < low_income else 'high'} end of this file")
    return issues


def compare_spending(households):
    high, low = [], []
    compared = 0
    for group in households.values():
        for line, income, spend in group:
            peers = nsmallest(
                NEIGHBORS,
                (other for other in group
                 if other[0] != line and abs(other[1] - income) <= 0.20 * income),
                key=lambda other: abs(other[1] - income),
            )
            if len(peers) < MIN_PEERS:
                continue
            compared += 1
            amounts = [other[2] for other in peers]
            typical = median(amounts)
            bottom, *_, top = quantiles(amounts, n=10, method="inclusive")
            gap = spend - typical
            if abs(gap) >= max(100, 0.5 * typical):
                result = (abs(gap), line, spend, typical, income, len(peers))
                if spend > top:
                    high.append(result)
                elif spend < bottom:
                    low.append(result)
    return compared, high, low


def print_spending(label, results):
    print(f"\n{label} ({len(results):,} customers)")
    if results:
        print("  Largest gaps from typical peer spending")
        for gap, line, spend, typical, income, count in sorted(results, reverse=True)[:10]:
            print(f"  Row {line:,} — spent {spend:,.0f} vs. {typical:,.0f} typically "
                  f"({gap:,.0f} apart), income {income:,.0f}, {count} peers")
        print("  All flagged CSV rows — " +
              ", ".join(str(line) for line in sorted(item[1] for item in results)))


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    rows = [(line, dict(zip(header, values))) for line, values in enumerate(source, 2)]
    spending = [name for name in header if name.startswith("MNT") and not name.endswith("X")]
    incomes = [row["INCOME"] for _, row in rows
               if type(row["INCOME"]) in (int, float) and isfinite(row["INCOME"]) and row["INCOME"] > 0]
    cutoffs = quantiles(incomes, n=400, method="inclusive") if len(incomes) > 1 else []
    low_income, high_income = (cutoffs[0], cutoffs[-1]) if cutoffs else (0, float("inf"))

    print("Which customer records should we double-check?")
    print("CSV row 1 is the header. Income at either extreme (roughly 0.25% per end)")
    print("may be genuine. Check it and any negative spending against the source records.")
    households = defaultdict(list)
    flagged = missing = 0
    for line, row in rows:
        issues = record_checks(row, spending, low_income, high_income)
        if issues:
            flagged += 1
            print(f"  Row {line:,} — " + ", ".join(issues))
        else:
            family = tuple(row[name] for name in FAMILY)
            income, spend = row["INCOME"], row["MNTTOTAL"]
            if "?" in (*family, income, spend):
                missing += 1
            else:
                households[family].append((line, income, spend))
    print(f"  {flagged:,} of {len(rows):,} records flagged for review.")

    print("\nWho spends much more or less than similar customers?")
    print(f"We compare recorded total spending with up to {NEIGHBORS} other customers")
    print("with the same numbers of children and teens at home and incomes within 20%.")
    print(f"We use the closest incomes and require at least {MIN_PEERS} peers.")
    print("Spending must fall beyond the peers’ 10th or 90th percentile and differ")
    print("from their median by at least 100 spending units and at least 50%.")
    compared, high, low = compare_spending(households)
    print(f"  Compared {compared:,} customers. Skipped {flagged:,} flagged for review, "
          f"{missing:,} with missing comparison values, and "
          f"{len(rows) - flagged - missing - compared:,} with too few peers.")
    print_spending("Spends far more", high)
    print_spending("Spends far less", low)


if __name__ == "__main__":
    main()
