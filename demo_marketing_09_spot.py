"""Review data quality and compare spending among similar households."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SPENDING = {
    "MNTWINES": "wine spending",
    "MNTFRUITS": "fruit spending",
    "MNTMEATPRODUCTS": "meat spending",
    "MNTFISHPRODUCTS": "fish spending",
    "MNTSWEETPRODUCTS": "sweets spending",
    "MNTGOLDPRODS": "gold-product spending",
    "MNTTOTAL": "reported total spending",
    "MNTREGULARPRODS": "reported regular-product spending",
}
FAMILY = ("KIDHOME", "TEENHOME")


def read_customers():
    customers = {}
    issues = defaultdict(list)
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        for raw in reader:
            line = reader.line_num
            customer = {}
            for header in reader.fieldnames:
                if header.endswith("X"):
                    continue
                field = header.rstrip("+-")
                value = (raw[header] or "").strip()
                if value in ("", "?"):
                    customer[field] = None
                elif header[0].isupper():
                    try:
                        number = float(value)
                        if not math.isfinite(number):
                            raise ValueError
                        customer[field] = number
                    except ValueError:
                        customer[field] = None
                        issues[line].append(f"{field} has an invalid number ({value!r})")
                else:
                    customer[field] = value
            customers[line] = customer
    return customers, issues


def review_records(customers, issues):
    incomes = [
        math.log(row["INCOME"]) for row in customers.values()
        if row["INCOME"] is not None and row["INCOME"] > 0
    ]
    limits = None
    if incomes:
        center = median(incomes)
        spread = median(abs(value - center) for value in incomes)
        if spread:
            limits = (math.exp(center - 4.5 * 1.4826 * spread),
                      math.exp(center + 4.5 * 1.4826 * spread))

    for line, row in customers.items():
        income = row["INCOME"]
        if income is not None:
            if income <= 0:
                issues[line].append(f"income is {income:,.0f}")
            elif limits and not limits[0] <= income <= limits[1]:
                issues[line].append(f"income of {income:,.0f} is unusually far from typical")
        for field, label in SPENDING.items():
            value = row[field]
            if value is not None and value < 0:
                issues[line].append(f"{label} is negative ({value:,.0f})")
        for field in FAMILY:
            count = row[field]
            if count is not None and (count < 0 or not count.is_integer()):
                issues[line].append(f"invalid household count for {field} ({count:g})")

    print("1. Customer records to verify")
    print(f"Flagged {len(issues):,} of {len(customers):,} records for review.")
    if limits:
        print(f"The income check uses the spread of incomes on a percentage scale "
              f"and flags values outside about {limits[0]:,.0f} to {limits[1]:,.0f}.")
    for line, reasons in sorted(issues.items()):
        print(f"  CSV line {line:,} | " + " / ".join(reasons))
    if any(row["MNTREGULARPRODS"] is not None and row["MNTREGULARPRODS"] < 0
           for row in customers.values()):
        print("  Check how regular-product spending was calculated. A negative "
              "figure can come from subtracting gold-product spending from the reported total.")


def compare_spending(customers, issues):
    households = defaultdict(list)
    for line, row in customers.items():
        income, spending = row["INCOME"], row["MNTTOTAL"]
        family = tuple(row[field] for field in FAMILY)
        if line not in issues and None not in (income, spending, *family):
            households[family].append((income, line, spending))

    higher, lower = [], []
    compared = 0
    for family, group in households.items():
        for income, line, spending in group:
            nearby = sorted(
                (abs(other_income - income), other_line, other_spending)
                for other_income, other_line, other_spending in group
                if other_line != line and abs(other_income - income) <= 0.2 * income
            )[:30]
            if len(nearby) < 15:
                continue
            compared += 1
            amounts = [item[2] for item in nearby]
            typical = median(amounts)
            deciles = quantiles(amounts, n=10, method="inclusive")
            difference = spending - typical
            result = (abs(difference), line, income, family, spending, typical, len(nearby))
            if spending > deciles[-1] and difference >= max(50, 0.5 * typical):
                higher.append(result)
            if spending < deciles[0] and difference <= -max(50, 0.5 * typical):
                lower.append(result)

    eligible = sum(map(len, households.values()))
    print("\n2. Who spends much more or less than similar customers?")
    print("Compared reported total spending with up to 30 other customers with the "
          "same numbers of children and teens at home and the closest incomes within 20%.")
    print(f"Compared {compared:,} customers. Skipped {eligible - compared:,} with fewer "
          f"than 15 peers and {len(customers) - eligible:,} with flagged or missing data.")
    print("Spending had to fall outside the middle 80% of peer spending and differ "
          "from the peer median by at least 50 spending units and at least 50%.")
    for label, results in (("Much higher", higher), ("Much lower", lower)):
        ranked = sorted(results, key=lambda result: (-result[0], result[1]))
        print(f"\n{label} spending ({len(results):,} customers, largest gaps first)")
        for gap, line, income, (kids, teens), spending, typical, count in ranked[:10]:
            print(f"  CSV line {line:,} | income {income:,.0f} | children {kids:g}, "
                  f"teens {teens:g} | spent {spending:,.0f} vs {typical:,.1f} typical "
                  f"among {count} peers | gap {gap:,.1f}")
        if len(ranked) > 10:
            print("  Other matching CSV lines, in file order")
            lines = sorted(result[1] for result in ranked[10:])
            for start in range(0, len(lines), 20):
                print("   ", ", ".join(str(line) for line in lines[start:start + 20]))


def main():
    customers, issues = read_customers()
    print("Customer spending review")
    print("CSV line numbers identify records because the file has no customer ID. "
          "The header is line 1. Amounts use the units in the file.\n")
    review_records(customers, issues)
    compare_spending(customers, issues)


if __name__ == "__main__":
    main()
