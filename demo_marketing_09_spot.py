"""Review questionable marketing data and spending relative to similar households."""

from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median, quantiles

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
MIN_PEERS = 15
MAX_PEERS = 30
SHOW = 10


def number(value):
    return type(value) in (int, float) and isfinite(value)


def money(value):
    return f"{value:,.0f}"


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    columns = ezr.Tbl([header]).cols
    fields = {col.txt.rstrip("+-"): at for at, col in columns.items()}
    income = fields["INCOME"]
    kids, teens = fields["KIDHOME"], fields["TEENHOME"]
    total = fields["MNTTOTAL"]
    gold = fields["MNTGOLDPRODS"]
    regular = fields["MNTREGULARPRODS"]
    spending = [at for name, at in fields.items() if name.startswith("MNT")]
    components = [
        fields["MNT" + name]
        for name in ("WINES", "FRUITS", "MEATPRODUCTS", "FISHPRODUCTS", "SWEETPRODUCTS")
    ]
    records = list(enumerate(source, start=2))

    # Use empirical tails to surface rare incomes even in a skewed distribution.
    incomes = [row[income] for _, row in records
               if number(row[income]) and row[income] > 0]
    income_band = quantiles(incomes, n=400, method="inclusive") if len(incomes) >= 2 else []
    households = defaultdict(list)
    flagged = 0
    print("DATA QUALITY | Records to check against the source")
    print(f"Reviewed {len(records):,} customer records. CSV line numbers count the header as line 1.")
    if income_band:
        print("Income review uses the lowest and highest 0.25% of positive incomes "
              f"(cutoffs {money(income_band[0])} and {money(income_band[-1])}).")
    for line, row in records:
        issues = []
        for at, col in columns.items():
            value = row[at]
            if value != "?" and isinstance(col, ezr.Num) and not number(value):
                issues.append(f"{col.txt} has an invalid number ({value!r})")

        earnings = row[income]
        if number(earnings):
            if earnings <= 0:
                issues.append(f"nonpositive income {money(earnings)}")
            elif income_band and (earnings < income_band[0] or earnings > income_band[-1]):
                issues.append(f"unusually {'low' if earnings < income_band[0] else 'high'} "
                              f"income {money(earnings)}")

        for at in spending:
            if number(row[at]) and row[at] < 0:
                detail = f"{header[at]} is negative ({money(row[at])})"
                if at == regular and number(row[gold]) and number(row[total]):
                    if row[regular] == row[total] - row[gold]:
                        detail += f" because gold spending ({money(row[gold])}) exceeds the total ({money(row[total])})"
                issues.append(detail)
        if all(number(row[at]) for at in [total, *components]):
            if not isclose_amount(row[total], sum(row[at] for at in components)):
                issues.append("reported total differs from the sum of the five product categories")

        family = (row[kids], row[teens])
        if any(number(count) and (count < 0 or count % 1) for count in family):
            issues.append(f"invalid counts of kids or teens at home ({family})")
        if issues:
            flagged += 1
            print(f"  Line {line:>4}  " + " | ".join(issues))
        elif all(number(value) for value in (earnings, row[total], *family)):
            households[family].append((earnings, line, row[total]))

    print(f"{flagged} records flagged for verification. An unusual income can be genuine.")
    compare_spending(households, len(records) - flagged)


def isclose_amount(a, b):
    return abs(a - b) < 0.01


def compare_spending(households, unflagged):
    high, low = [], []
    eligible = compared = 0
    for (kids, teens), group in households.items():
        eligible += len(group)
        for income, line, spend in group:
            window = max(5_000, 0.20 * income)
            nearby = sorted(
                (abs(other_income - income), other_line, other_spend, other_income)
                for other_income, other_line, other_spend in group
                if other_line != line and abs(other_income - income) <= window
            )[:MAX_PEERS]
            if len(nearby) < MIN_PEERS:
                continue
            compared += 1
            amounts = [peer[2] for peer in nearby]
            typical = median(amounts)
            p10, _, p30, _, _, _, p70, _, p90 = quantiles(amounts, n=10, method="inclusive")
            # Scale by the middle 40% of peer spending to compare across groups.
            gap = spend - typical
            score = abs(gap) / max(p70 - p30, 1)
            if score >= 1 and (spend > p90 or spend < p10):
                peer_incomes = [peer[3] for peer in nearby]
                result = (score, line, income, kids, teens, spend, typical, gap,
                          len(nearby), min(peer_incomes), max(peer_incomes))
                (high if spend > p90 else low).append(result)

    print("\nSPENDING | Customers who spend far more or far less than similar households")
    print("Spending is the recorded total for wine, fruit, meat, fish and sweets.")
    print("Peers have the same counts of kids and teens at home. For each customer,")
    print("we use up to 30 other customers closest in income, within 20% or 5,000")
    print("income units, whichever is wider. At least 15 peers are required.")
    print(f"Compared {compared:,} customers. Skipped {unflagged - eligible:,} for missing")
    print(f"comparison data and {eligible - compared:,} for too few peers. Flagged records were excluded.")
    print("We show the strongest exceptions above the peer 90th percentile or below")
    print("the 10th. The gap from typical spending must also be at least as wide as")
    print("the middle 40% of peer spending. Amounts use the file's units.")

    for label, results in (("Far more", high), ("Far less", low)):
        print(f"\n{label}  ({len(results):,} customers, showing {min(SHOW, len(results))})")
        if results:
            print("Line   Income  Kids Teens    Spent   Typical       Gap  Peers   Peer income range")
        for _, line, income, kids, teens, spend, typical, gap, count, lo, hi in sorted(
            results, key=lambda result: (-result[0], result[1])
        )[:SHOW]:
            print(f"{line:>4} {money(income):>8} {kids:>5} {teens:>5} {money(spend):>8} "
                  f"{money(typical):>9} {gap:>+9,.0f} {count:>6}   {money(lo)}–{money(hi)}")


if __name__ == "__main__":
    main()
