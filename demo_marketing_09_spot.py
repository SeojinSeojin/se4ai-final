"""Review data quality and compare grocery and wine spending with similar households."""

import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PRODUCTS = {
    "MNTWINES": "wine",
    "MNTFRUITS": "fruit",
    "MNTMEATPRODUCTS": "meat",
    "MNTFISHPRODUCTS": "fish",
    "MNTSWEETPRODUCTS": "sweets",
}
SPENDING = {
    **PRODUCTS,
    "MNTGOLDPRODS": "gold products",
    "MNTTOTAL": "recorded total",
    "MNTREGULARPRODS": "recorded regular-product spending",
}
INCOME_WINDOW = 10_000
PEER_COUNT = 30
MIN_PEERS = 15


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        columns = next(reader)
        customers = []
        while True:
            line = reader.line_num + 1
            row = next(reader, None)
            if row is None:
                break
            if not row:
                continue
            values = {}
            issues = []
            for header, raw in zip(columns, row, strict=True):
                if header.endswith("X"):
                    continue
                name = header.rstrip("+-")
                raw = raw.strip()
                if raw in {"", "?"}:
                    values[name] = None
                elif header[0].isupper():
                    try:
                        number = float(raw)
                    except ValueError:
                        number = float("nan")
                    if isfinite(number):
                        values[name] = number
                    else:
                        values[name] = None
                        issues.append(f"{name} has an invalid number ({raw!r})")
                else:
                    values[name] = raw
            customers.append((line, values, issues))
    return customers


def check_record(values, issues):
    income = values.get("INCOME")
    if income is not None and income <= 0:
        issues.append(f"nonpositive income ({income:,.0f})")

    for name in ("KIDHOME", "TEENHOME"):
        count = values.get(name)
        if count is not None and (count < 0 or not count.is_integer()):
            issues.append(f"{name} must be a whole number of zero or more ({count:g})")

    for name, label in SPENDING.items():
        amount = values.get(name)
        if amount is not None and amount < 0:
            issues.append(f"negative {label} ({amount:,.0f})")

    total = values.get("MNTTOTAL")
    products = [values.get(name) for name in PRODUCTS]
    if total is not None and all(amount is not None for amount in products):
        expected = sum(products)
        if abs(total - expected) > 0.01:
            issues.append(f"recorded total {total:,.2f} differs from product sum {expected:,.2f}")


def compare_spending(customers):
    households = defaultdict(list)
    missing = 0
    for line, values, issues in customers:
        if issues:
            continue
        income, kids, teens, total = (
            values.get(name) for name in ("INCOME", "KIDHOME", "TEENHOME", "MNTTOTAL")
        )
        if None in (income, kids, teens, total):
            missing += 1
            continue
        households[kids, teens].append((line, income, total))

    high, low = [], []
    compared = sparse = 0
    for (kids, teens), group in households.items():
        for line, income, total in group:
            nearby = [
                (abs(other_income - income), other_line, other_total)
                for other_line, other_income, other_total in group
                if other_line != line and abs(other_income - income) <= INCOME_WINDOW
            ]
            peers = [amount for _, _, amount in sorted(nearby)[:PEER_COUNT]]
            if len(peers) < MIN_PEERS:
                sparse += 1
                continue
            compared += 1
            lower, typical, upper = quantiles(peers, n=4, method="inclusive")
            spread = upper - lower
            hit = (abs(total - typical), line, income, kids, teens, total, typical, len(peers))
            if total > upper + 1.5 * spread:
                high.append(hit)
            elif total < lower - 1.5 * spread:
                low.append(hit)
    return high, low, compared, missing, sparse


def print_flags(label, results):
    print(f"\n{label} ({len(results)} records)")
    for gap, line, income, kids, teens, total, typical, count in sorted(
        results, key=lambda hit: (-hit[0], hit[1])
    ):
        print(
            f"  Line {line:,} | income {income:,.0f} | children {kids:g}, teens {teens:g}"
            f" | spent {total:,.0f} vs. {typical:,.0f} typical"
            f" ({count} peers, gap {gap:,.0f})"
        )


def main():
    customers = load_customers()
    print(f"Reviewed {len(customers):,} customer records. Line numbers refer to the CSV.")
    print("\n1. Records to verify")
    for _, values, issues in customers:
        check_record(values, issues)

    flagged = 0
    for line, _, issues in customers:
        if issues:
            flagged += 1
            print(f"  Line {line:,} — " + ", ".join(issues))
    print(f"  {flagged:,} records with invalid values or inconsistent totals.")

    incomes = [
        (values["INCOME"], line)
        for line, values, _ in customers
        if values.get("INCOME") is not None and values["INCOME"] > 0
    ]
    if len(incomes) >= 2:
        cutoffs = quantiles([income for income, _ in incomes], n=400, method="inclusive")
        low, high = cutoffs[0], cutoffs[-1]
        typical = median(income for income, _ in incomes)
        print(f"  Income entries at or beyond the outer 0.25% cutoffs (median {typical:,.0f}).")
        print("  These may be genuine. Check them against the original records.")
        for income, line in sorted(incomes):
            if income <= low or income >= high:
                print(f"    Line {line:,} — income {income:,.0f}")

    print("\n2. Customers who spend far more or far less than similar households")
    print("Spending is the recorded total for wine, fruit, meat, fish and sweets.")
    print(
        f"Each customer is compared with up to {PEER_COUNT} other customers with the same"
        f" child and teen counts and the closest incomes within {INCOME_WINDOW:,}."
    )
    print(
        "Typical spending is the peer median. A gap is flagged when spending is outside"
        " the middle half of peer spending by more than 1.5 times the width of that range."
    )
    high, low, compared, missing, sparse = compare_spending(customers)
    print(
        f"Compared {compared:,} records. Skipped {flagged:,} with data issues,"
        f" {missing:,} missing comparison values and {sparse:,} with fewer than"
        f" {MIN_PEERS} comparable customers."
    )
    print_flags("Far more spending", high)
    print_flags("Far less spending", low)


if __name__ == "__main__":
    main()
