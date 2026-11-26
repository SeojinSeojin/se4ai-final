"""Find data-quality issues and unusually high or low grocery and wine spending."""

import csv
from collections import defaultdict
from math import isfinite, log, exp
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SPENDING = (
    "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS", "MNTFISHPRODUCTS",
    "MNTSWEETPRODUCTS",
)
AMOUNTS = (*SPENDING, "MNTGOLDPRODS", "MNTTOTAL", "MNTREGULARPRODS")
FAMILY = ("KIDHOME", "TEENHOME")


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        numeric = [
            name for name in reader.fieldnames
            if name[0].isupper() and not name.endswith("X")
        ]
        for row in reader:
            values = {}
            issues = []
            for name in numeric:
                if row[name] in ("?", "", None):
                    continue
                try:
                    value = float(row[name])
                    if not isfinite(value):
                        raise ValueError
                    values[name] = value
                except ValueError:
                    issues.append(f"{name} has an invalid number ({row[name]!r})")
            yield reader.line_num, values, issues


def check_records(customers):
    incomes = [
        log(values["INCOME"]) for _, values, _ in customers
        if values.get("INCOME", 0) > 0
    ]
    lower, _, upper = quantiles(incomes, n=4, method="inclusive")
    spread = upper - lower
    # Log income treats unusually large differences as multiples of typical income.
    low_income = exp(lower - 1.5 * spread)
    high_income = exp(upper + 1.5 * spread)
    print("1. Records to check for possible data errors")
    print(f"Income review range based on this file: {low_income:,.0f} to {high_income:,.0f}.")
    flagged = 0
    for line, values, issues in customers:
        income = values.get("INCOME")
        if income is not None and not low_income <= income <= high_income:
            issues.append(f"unusually {'low' if income < low_income else 'high'} income ({income:,.0f})")
        for field in FAMILY:
            count = values.get(field)
            if count is not None and (count < 0 or not count.is_integer()):
                issues.append(f"invalid {'child' if field == 'KIDHOME' else 'teen'} count ({count:g})")
        for name in AMOUNTS:
            if values.get(name, 0) < 0:
                issues.append(f"negative {'regular-product spending' if name == 'MNTREGULARPRODS' else name} ({values[name]:,.0f})")
        if all(name in values for name in ("MNTTOTAL", *SPENDING)):
            if abs(values["MNTTOTAL"] - sum(values[name] for name in SPENDING)) > 0.01:
                issues.append("reported total differs from the five grocery and wine amounts")
        if issues:
            flagged += 1
            print(f"  CSV line {line:,} — {'; '.join(issues)}")
    print(f"{flagged:,} of {len(customers):,} records flagged for review.")
    print("Verify these entries at the source. A flag alone does not establish a typo.")


def compare_spending(customers):
    households = defaultdict(list)
    for line, values, issues in customers:
        if issues or not all(name in values for name in ("INCOME", *FAMILY, *SPENDING)):
            continue
        family = tuple(values[name] for name in FAMILY)
        spending = sum(values[name] for name in SPENDING)
        households[family].append((line, values["INCOME"], spending))

    print("\n2. Customers spending much more or less than similar households")
    print("Spending is the sum of wine, fruit, meat, fish and sweets in the file's units.")
    print("Peers have the same numbers of children and teens and income within 10,000.")
    print("Each comparison uses up to the 30 closest incomes, with at least 15 peers.")
    print("A flag requires spending beyond the peers' 10th or 90th percentile, at")
    print("least a twofold difference from their median, and a gap of 100 or more.")

    higher, lower = [], []
    compared = 0
    for (children, teens), group in households.items():
        for line, income, spending in group:
            peers = sorted(
                (abs(other_income - income), other_line, other_spending)
                for other_line, other_income, other_spending in group
                if other_line != line and abs(other_income - income) <= 10_000
            )[:30]
            if len(peers) < 15:
                continue
            compared += 1
            peer_spending = [amount for _, _, amount in peers]
            typical = median(peer_spending)
            deciles = quantiles(peer_spending, n=10, method="inclusive")
            gap = spending - typical
            result = (abs(gap), line, income, children, teens, spending, typical, len(peers))
            if spending > deciles[-1] and spending >= 2 * typical and gap >= 100:
                higher.append(result)
            elif spending < deciles[0] and 2 * spending <= typical and gap <= -100:
                lower.append(result)

    eligible = sum(map(len, households.values()))
    print(f"Compared {compared:,} customers. Skipped {len(customers) - eligible:,} with")
    print(f"flagged or incomplete records and {eligible - compared:,} with too few peers.")
    for label, results in (("Spent much more", higher), ("Spent much less", lower)):
        print(f"\n{label} ({len(results):,} customers, largest spending gaps first)")
        for gap, line, income, children, teens, spending, typical, count in sorted(
            results, key=lambda result: (-result[0], result[1])
        ):
            print(
                f"  CSV line {line:,} — spent {spending:,.0f} vs. {typical:,.1f} typical "
                f"({count} peers), gap {gap:,.1f} | income {income:,.0f}, "
                f"children {children:.0f}, teens {teens:.0f}"
            )


def main():
    customers = list(read_customers())
    print("Grocery and wine customer review")
    print("CSV line numbers identify records because the file has no customer ID.\n")
    check_records(customers)
    compare_spending(customers)


if __name__ == "__main__":
    main()
