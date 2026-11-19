"""Review suspicious customer values and unusually high or low spending."""

from collections import defaultdict
from math import exp, isfinite, log
from statistics import median, quantiles

import ezr
from demo_marketing_02_guess import DATA, NEIGHBORS, PROFILE, nearest


INCOME, _, KIDS, TEENS = PROFILE
TOTAL = "MNTTOTAL"


def number(value):
    return isinstance(value, (int, float)) and isfinite(value)


def main():
    source = ezr.csv(DATA)
    header = next(source)
    spending = [name for name in header if name.startswith("MNT") and not name.endswith("X")]
    records = [
        (line, dict(zip(header, row)))
        for line, row in enumerate(source, start=2)
    ]
    incomes = [log(row[INCOME]) for _, row in records
               if number(row[INCOME]) and row[INCOME] > 0]
    low, high = 0, float("inf")
    if len(incomes) >= 4:
        q1, _, q3 = quantiles(incomes)
        spread = 1.5 * (q3 - q1)
        low, high = exp(q1 - spread), exp(q3 + spread)

    print("1. Records to check for possible entry errors")
    print("CSV line numbers include the header. Verify flagged values against the original records.")
    print(f"The income screen flags nonpositive values and unusually large proportional "
          f"differences from the middle half of incomes. Review range {low:,.0f} to {high:,.0f}.")
    families = defaultdict(list)
    flagged = 0
    for line, row in records:
        income = row[INCOME]
        issues = []
        if income != "?" and (not number(income) or income <= 0 or not low <= income <= high):
            issues.append(f"unusual income {income}")
        for field in spending:
            value = row[field]
            if value != "?" and (not number(value) or value < 0):
                issues.append(f"{field} = {value}")
        if issues:
            flagged += 1
            print(f"  Line {line}  {', '.join(issues)}")
        elif all(number(row[field]) for field in (INCOME, KIDS, TEENS, TOTAL)):
            families[row[KIDS], row[TEENS]].append([income, row[TOTAL], line])
    print(f"{flagged:,} of {len(records):,} records flagged for review.")

    print("\n2. Who spends far more or far less than similar customers?")
    print(f"We compare recorded total spending (MNTTOTAL) with up to {NEIGHBORS} other "
          "customers with the same numbers of kids and teens at home and the closest incomes.")
    print("The lists rank the largest spending gaps from the peer median, "
          "among customers outside their peers' middle half of spending.")
    gaps = []
    for rows in families.values():
        table = ezr.Tbl([[INCOME, TOTAL + "+", "LineX"], *rows])
        for query in rows:
            pool = ezr.o(x=table.x, rows=[row for row in rows if row is not query])
            peers = nearest(pool, query)
            if len(peers) < 4:
                continue
            income, total, line = query
            amounts = [row[1] for row in peers]
            typical = median(amounts)
            q1, _, q3 = quantiles(amounts, method="inclusive")
            gaps.append((total - typical, line, income, total, typical, len(peers), q1, q3))

    print(f"Compared {len(gaps):,} of {len(records):,} records. The rest were flagged, "
          "had missing comparison details, or had fewer than four eligible peers.")
    for above, heading in ((True, "Far above peers"), (False, "Far below peers")):
        print(f"\n{heading}")
        ranked = sorted(gaps, key=lambda result: result[0], reverse=above)
        extremes = [
            result for result in ranked
            if (result[3] > result[7] if above else result[3] < result[6])
        ][:10]
        if not extremes:
            print("  No customers met this screen.")
        for gap, line, income, total, typical, count, _, _ in extremes:
            print(f"  Line {line}  income {income:,.0f} | spent {total:,.0f} | "
                  f"median of {count} peers {typical:,.1f} | gap {gap:+,.1f}")


if __name__ == "__main__":
    main()
