"""Flag possible data errors and unusual customer spending."""
import csv
from math import exp, isfinite, log
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PRODUCTS = (
    "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS", "MNTFISHPRODUCTS",
    "MNTSWEETPRODUCTS",
)
SPENDING = (*PRODUCTS, "MNTGOLDPRODS", "MNTTOTAL", "MNTREGULARPRODS")
FAMILY = ("KIDHOME", "TEENHOME")


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        columns = [
            (index, name.rstrip("+-"), name[0].isupper())
            for index, name in enumerate(next(reader))
            if name and not name.endswith("X")
        ]
        customers = []
        for row in reader:
            values = {}
            for index, name, numeric in columns:
                raw = row[index].strip()
                values[name] = None if raw in {"", "?"} else float(raw) if numeric else raw
            customers.append((reader.line_num, values))
        return customers


def present(value):
    return value is not None and isfinite(value)


def income_limits(customers):
    incomes = [
        row["INCOME"] for _, row in customers
        if present(row["INCOME"]) and row["INCOME"] > 0
    ]
    if len(incomes) < 4:
        return 0, float("inf")
    low, _, high = quantiles(incomes, method="inclusive")
    # Measure low incomes by ratios and high incomes by absolute amounts.
    log_low, _, log_high = quantiles(map(log, incomes), method="inclusive")
    return exp(log_low - 1.5 * (log_high - log_low)), high + 1.5 * (high - low)


def review_customer(row, low, high):
    issues = []
    income = row["INCOME"]
    if not present(income):
        issues.append("income is missing or invalid")
    elif income <= 0:
        issues.append(f"income is {income:,.0f}")
    elif not low <= income <= high:
        issues.append(f"unusually {'low' if income < low else 'high'} income ({income:,.0f})")
    labels = {
        "MNTWINES": "wine", "MNTFRUITS": "fruit", "MNTMEATPRODUCTS": "meat",
        "MNTFISHPRODUCTS": "fish", "MNTSWEETPRODUCTS": "sweets",
        "MNTGOLDPRODS": "gold products", "MNTTOTAL": "total",
        "MNTREGULARPRODS": "regular products",
    }
    for field in SPENDING:
        value = row[field]
        if not present(value):
            issues.append(f"{labels[field]} spending is missing or invalid")
        elif value < 0:
            issues.append(f"negative {labels[field]} spending ({value:,.0f})")
    if all(present(row[field]) for field in (*PRODUCTS, "MNTTOTAL")):
        product_sum = sum(row[field] for field in PRODUCTS)
        if abs(product_sum - row["MNTTOTAL"]) > 0.01:
            issues.append(f"total ({row['MNTTOTAL']:,.0f}) differs from product sum ({product_sum:,.0f})")
    for field, label in zip(FAMILY, ("children", "teens")):
        value = row[field]
        if not present(value) or value < 0 or not value.is_integer():
            issues.append(f"missing or invalid number of {label} at home")
    return issues


def spending_outliers(customers):
    families = {}
    for line, row in customers:
        family = tuple(row[field] for field in FAMILY)
        families.setdefault(family, []).append((row["INCOME"], line, row["MNTTOTAL"]))

    high, low = [], []
    too_few = 0
    for (children, teens), group in families.items():
        for income, line, spend in group:
            nearby = (
                (abs(other_income - income), other_line, other_spend)
                for other_income, other_line, other_spend in group
                if other_line != line and abs(other_income - income) <= 0.20 * income
            )
            peers = [other_spend for _, _, other_spend in sorted(nearby)[:30]]
            if len(peers) < 12:
                too_few += 1
                continue
            typical = median(peers)
            gap = spend - typical
            result = (gap, line, income, children, teens, spend, typical, len(peers))
            if gap >= 100 and sum(value >= spend for value in peers) / len(peers) <= 0.05:
                high.append(result)
            elif gap <= -100 and sum(value <= spend for value in peers) / len(peers) <= 0.05:
                low.append(result)
    return sorted(high, key=lambda item: -item[0]), sorted(low), too_few


def main():
    customers = load_customers()
    low_income, high_income = income_limits(customers)
    print(f"Customer spending review | {len(customers):,} records")
    print("CSV line numbers identify records because the file has no customer ID.")
    print("\n1. Records to check for possible data errors")
    print(f"Income review range from this file: {low_income:,.0f} to {high_income:,.0f}.")
    print("An unusual income is a reason to check the record. Negative spending may reflect a data error or an adjustment.")
    eligible = []
    for line, row in customers:
        issues = review_customer(row, low_income, high_income)
        if issues:
            print(f"  CSV line {line}: " + "; ".join(issues))
        else:
            eligible.append((line, row))
    print(f"{len(customers) - len(eligible):,} records flagged for review.")

    print("\n2. Customers who spend much more or less than similar households")
    print("Spending covers wine, fruit, meat, fish, and sweets.")
    print("Peers have the same numbers of children and teens at home and income within 20%.")
    print("Each comparison uses up to 30 of the closest-income peers, with a minimum of 12.")
    print("A customer is listed if spending differs from the peer median by at least 100")
    print("and at most 5% of peers spend as much or more (high) or as little or less (low).")
    high, low, too_few = spending_outliers(eligible)
    print(f"Compared {len(eligible) - too_few:,} customers. Skipped {too_few:,} with too few peers")
    print("and excluded records flagged for review above.")
    for label, results in (("Much higher spending", high), ("Much lower spending", low)):
        print(f"\n{label} ({len(results):,} customers)")
        for gap, line, income, children, teens, spend, typical, count in results:
            print(
                f"  CSV line {line}: spent {spend:,.0f} vs. {typical:,.1f} typical "
                f"({gap:+,.1f}, {count} peers). Income {income:,.0f}, "
                f"{children:.0f} children and {teens:.0f} teens at home."
            )


if __name__ == "__main__":
    main()
