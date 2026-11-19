"""Review customer records and compare spending with similar households."""

from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
FAMILY = ("KIDHOME", "TEENHOME")
TOTAL = "MNTTOTAL"


def review_records(records, spending_fields, typical_income):
    """Flag missing comparison fields, negative spending, and unusual incomes."""
    issues = {}
    for line, record in records:
        reasons = []
        for field in ("INCOME", *FAMILY, TOTAL):
            if record[field] == "?":
                reasons.append(f"{field} is missing")

        income = record["INCOME"]
        if income != "?" and not typical_income / 5 <= income <= typical_income * 2:
            reasons.append(f"income {income:,} is unusually {'low' if income < typical_income else 'high'}")

        for field in spending_fields:
            amount = record[field]
            if amount != "?" and amount < 0:
                reasons.append(f"{field} is negative ({amount:,})")
        if reasons:
            issues[line] = reasons
    return issues


def compare_spending(records):
    households = defaultdict(list)
    for line, record in records:
        households[tuple(record[field] for field in FAMILY)].append(
            (record["INCOME"], line, record[TOTAL])
        )

    higher, lower = [], []
    compared = 0
    for (kids, teens), group in households.items():
        for income, line, spend in group:
            nearby = sorted(
                (abs(other_income - income), other_line, other_spend)
                for other_income, other_line, other_spend in group
                if other_line != line and abs(other_income - income) <= income * 0.20
            )[:40]
            if len(nearby) < 15:
                continue
            compared += 1
            amounts = [amount for _, _, amount in nearby]
            typical = median(amounts)
            deciles = quantiles(amounts, n=10, method="inclusive")
            difference = spend - typical
            result = (abs(difference), line, income, kids, teens, spend, typical, len(nearby))
            if difference >= 100 and spend >= 2 * typical and spend > deciles[-1]:
                higher.append(result)
            if difference <= -100 and spend <= typical / 2 and spend < deciles[0]:
                lower.append(result)
    return higher, lower, compared


def show_results(label, results):
    print(f"\n{len(results):,} customers spent far {label} than their peers.")
    if results:
        print("CSV lines for all matches (spaces separate line numbers).")
        lines = sorted(result[1] for result in results)
        for start in range(0, len(lines), 20):
            print("  " + " ".join(map(str, lines[start:start + 20])))
        print(f"Details for the {min(10, len(results))} largest gaps in spending.")
    for gap, line, income, kids, teens, spend, typical, count in sorted(
        results, key=lambda result: (-result[0], result[1])
    )[:10]:
        print(
            f"  Line {line:,} | income {income:,} | children at home {kids}, teens at home {teens}"
            f" | spent {spend:,} vs. {typical:,.1f} for the typical peer"
            f" | {gap:,.1f} {label} | {count} peers"
        )


def main():
    source = enumerate(ezr.csv(str(DATA)), start=1)
    _, header = next(source)
    columns = {col.at: col.txt.rstrip("+-") for col in ezr.Tbl([header]).cols.values()}
    records = [(line, {name: row[i] for i, name in columns.items()}) for line, row in source]
    spending_fields = [name for name in columns.values() if name.startswith("MNT")]
    typical_income = median(
        record["INCOME"] for _, record in records if record["INCOME"] != "?" and record["INCOME"] > 0
    )
    issues = review_records(records, spending_fields, typical_income)

    print(f"Customer spending review | {len(records):,} records")
    print("Line numbers refer to the CSV, with the header on line 1.")
    print(f"\n1. Possible data errors | {len(issues):,} records to check")
    print(
        f"The median income is {typical_income:,}. Check incomes below "
        f"{typical_income / 5:,.1f} or above {typical_income * 2:,}, "
        "negative spending and missing comparison values."
    )
    for line, reasons in issues.items():
        print(f"  Line {line:,} | " + ", ".join(reasons))
    print("In this file, the regular-product total equals MNTTOTAL minus MNTGOLDPRODS. The three negative values also follow that calculation.")

    eligible = [(line, record) for line, record in records if line not in issues]
    higher, lower, compared = compare_spending(eligible)
    print("\n2. Who spends much more or less than similar households?")
    print(
        "Spending uses the reported total (MNTTOTAL). Each customer is compared with "
        "up to 40 other customers with the same numbers of children and teens at home "
        "and the closest incomes within 20%."
    )
    print(
        f"Compared {compared:,} customers. Held out {len(issues):,} records for review "
        f"and skipped {len(eligible) - compared:,} with fewer than 15 comparable customers."
    )
    print(
        "A large gap means spending at least 100 above or below the peer median, "
        "at least twice or at most half that median, and beyond the corresponding "
        "top or bottom tenth of peer spending."
    )
    show_results("more", higher)
    show_results("less", lower)


if __name__ == "__main__":
    main()
