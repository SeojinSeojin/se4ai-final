"""Flag questionable records and unusually high or low customer spending."""

import csv
from collections import defaultdict
from statistics import median, quantiles

from demo_marketing_01_remember import DATA, number
from demo_marketing_02_guess import NEIGHBOR_COUNT, similar_customers


INCOME = "INCOME"
FAMILY = ("KIDHOME", "TEENHOME")
TOTAL = "MNTTOTAL"


def review_records(customers, spending_fields):
    incomes = [row[INCOME] for row in customers if row[INCOME] is not None]
    low, *_, high = quantiles(incomes, n=400, method="inclusive") if len(incomes) >= 2 else (
        float("-inf"), float("inf")
    )

    print("Which records should Sam double-check?")
    print("Check negative spending and incomes in the lowest or highest quarter of one "
          "percent. Unusual values can be genuine.")
    usable = []
    flagged = 0
    for row in customers:
        income = row[INCOME]
        issues = []
        if income is not None and (income <= 0 or not low <= income <= high):
            issues.append(f"unusual household income {income:,}")
        for field in spending_fields:
            value = row[field]
            if value is not None and value < 0:
                issues.append(f"negative spending in {field} ({value:,})")
        if issues:
            flagged += 1
            print(f"  Line {row['line']} — " + ", ".join(issues))
        elif all(row[field] is not None for field in (INCOME, *FAMILY, TOTAL)):
            usable.append(row)
    print(f"{flagged:,} records to check. {len(customers) - flagged - len(usable):,} "
          "other records lack income, household counts or total spending.")
    return usable


def compare_spending(customers):
    households = defaultdict(list)
    for row in customers:
        households[tuple(row[field] for field in FAMILY)].append(row)

    higher, lower = [], []
    compared = 0
    for household in households.values():
        for row in household:
            nearby = [peer for peer in household if peer is not row
                      and abs(peer[INCOME] - row[INCOME]) <= 0.20 * row[INCOME]]
            if len(nearby) < 10:
                continue
            peers = similar_customers(row, nearby, (INCOME,), (TOTAL,))
            spending = [peer[TOTAL] for peer in peers]
            typical = median(spending)
            low, *_, high = quantiles(spending, n=10, method="inclusive")
            spent = row[TOTAL]
            compared += 1
            result = (abs(spent - typical), row["line"], spent, typical, len(peers))
            if spent > high and spent > 1.5 * typical:
                higher.append(result)
            elif spent < low and spent < 0.5 * typical:
                lower.append(result)

    print("\nWho spent much more or less than similar shoppers?")
    print(f"Compared {compared:,} shoppers using total recorded spending (MNTTOTAL). "
          f"Each comparison uses 10 to {NEIGHBOR_COUNT} other shoppers with the same "
          "numbers of children and teens at home and incomes within 20%. "
          "The closest incomes come first.")
    print(f"{len(customers) - compared:,} otherwise usable records had too few matches.")
    print("A shopper is flagged if their spending falls outside the middle 80% of their "
          "peers and is more than 50% above or below the peer median.")
    for label, results in (("Spent much more", higher), ("Spent much less", lower)):
        print(f"\n{label} ({len(results):,} shoppers, up to 10 largest spending gaps shown)")
        for _, line, spent, typical, count in sorted(results, key=lambda item: (-item[0], item[1]))[:10]:
            print(f"  Line {line} — spent {spent:,} vs. a median of {typical:,g} "
                  f"among {count} peers")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        spending_fields = tuple(field for field in reader.fieldnames
                                if field.startswith("MNT") and not field.endswith("X"))
        customers = [
            {"line": reader.line_num, **{field: number(row, field)
                                        for field in (INCOME, *FAMILY, *spending_fields)}}
            for row in reader
        ]
    print("Use CSV line numbers to locate records. The header is line 1.")
    compare_spending(review_records(customers, spending_fields))


if __name__ == "__main__":
    main()
