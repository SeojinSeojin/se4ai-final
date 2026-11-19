"""Find records to review and unusual spending among comparable households."""

from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
PEER_LIMIT = 15
MIN_PEERS = 10
DISPLAY_LIMIT = 10


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def review(rows, columns):
    incomes = [
        row[columns["INCOME"]]
        for row in rows
        if number(row[columns["INCOME"]]) and row[columns["INCOME"]] > 0
    ]
    typical_income = median(incomes)
    low_income, high_income = typical_income / 10, typical_income * 2
    print("1. Records to verify before using them for outreach")
    print(
        f"Income review range is {low_income:,.0f} to {high_income:,.0f} "
        "(one-tenth to twice the median positive income)."
    )

    clean = []
    flagged = 0
    for line, row in enumerate(rows, start=2):
        issues = []
        for name, at in columns.items():
            value = row[at]
            if value == "?":
                continue
            if not number(value):
                issues.append(f"{name} has an invalid number ({value})")
            elif value < 0:
                issues.append(f"{name} is negative ({value:,})")
            elif name == "INCOME" and not low_income <= value <= high_income:
                issues.append(f"income looks unusual ({value:,})")
        if issues:
            flagged += 1
            print(f"  CSV line {line}: " + ", ".join(issues))
        else:
            clean.append((line, row))

    print(f"{flagged} of {len(rows):,} records flagged for verification.")
    return clean


def compare(records, columns):
    families = defaultdict(list)
    missing = 0
    for line, row in records:
        income, kids, teens, spend = (
            row[columns[name]] for name in ("INCOME", "KIDHOME", "TEENHOME", "MNTTOTAL")
        )
        if all(number(value) for value in (income, kids, teens, spend)):
            families[kids, teens].append((income, line, spend))
        else:
            missing += 1

    high, low = [], []
    too_few = 0
    for family, members in families.items():
        for income, line, spend in members:
            peers = sorted(
                (abs(other_income - income), other_line, other_spend)
                for other_income, other_line, other_spend in members
                if other_line != line and abs(other_income - income) <= 0.2 * income
            )[:PEER_LIMIT]
            if len(peers) < MIN_PEERS:
                too_few += 1
                continue
            typical = median(peer[2] for peer in peers)
            gap = spend - typical
            result = (abs(gap), line, income, family, spend, typical, len(peers))
            if gap >= 50 and spend >= 2 * typical:
                high.append(result)
            elif gap <= -50 and spend <= typical / 2:
                low.append(result)

    print("\n2. Customers who spend much more or less than similar households")
    print(
        "Each customer is compared with up to 15 other customers who have the same "
        "numbers of children and teens at home and incomes within 20%."
    )
    print(
        "The comparison uses the middle spending amount among the closest incomes. "
        "A customer must spend at least 50 more or less and spend at least twice "
        "or at most half that amount."
    )
    print("Spending uses the file's MNTTOTAL field, which excludes gold products.")
    print(
        f"Compared {len(records) - missing - too_few:,} customers after the data review. "
        f"Skipped {missing} with missing comparison values and {too_few} with fewer than 10 peers."
    )

    for label, results in (("Spend much more", high), ("Spend much less", low)):
        ranked = sorted(results, key=lambda result: (-result[0], result[1]))
        print(f"\n{label}: {len(results):,} customers (largest gaps first)")
        for gap, line, income, (kids, teens), spend, typical, count in ranked[:DISPLAY_LIMIT]:
            print(
                f"  CSV line {line}: spent {spend:,} vs. {typical:,} typical "
                f"({gap:,} {'more' if spend > typical else 'less'}), "
                f"income {income:,}, children at home {kids}, teens at home {teens}, "
                f"{count} peers"
            )
        remaining = sorted(result[1] for result in ranked[DISPLAY_LIMIT:])
        if remaining:
            print("  Other matching CSV lines:")
            for start in range(0, len(remaining), 15):
                print("    " + ", ".join(map(str, remaining[start:start + 15])))


def main():
    source = ezr.csv(str(DATA))
    headers = next(source)
    schema = ezr.Tbl([headers])
    columns = {
        col.txt.rstrip("+-"): col.at
        for col in schema.cols.values()
        if isinstance(col, ezr.Num)
    }
    print("Marketing customer review")
    print("CSV line numbers identify records. The header is line 1.\n")
    compare(review(list(source), columns), columns)


if __name__ == "__main__":
    main()
