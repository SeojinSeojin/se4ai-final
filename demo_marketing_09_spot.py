"""Review unusual customer records and compare grocery and wine spending."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PRODUCTS = {
    "MNTWINES": "wine",
    "MNTFRUITS": "fruit",
    "MNTMEATPRODUCTS": "meat",
    "MNTFISHPRODUCTS": "fish",
    "MNTSWEETPRODUCTS": "sweets",
    "MNTGOLDPRODS": "gold products",
}
SPENDING = {**PRODUCTS, "MNTTOTAL": "grocery and wine total",
            "MNTREGULARPRODS": "reported regular-product spending"}
FAMILY = ("KIDHOME", "TEENHOME")


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [name for name in reader.fieldnames if not name.endswith("X")]
        for raw in reader:
            values = {}
            for name in columns:
                value = raw[name].strip()
                values[name.removesuffix("+").removesuffix("-")] = (
                    None if value in ("?", "") else
                    float(value) if name[0].isupper() else value
                )
            yield reader.line_num, values


def fences(values):
    lower, _, upper = quantiles(values, n=4, method="inclusive")
    padding = 1.5 * (upper - lower)
    return lower - padding, upper + padding


def money(amount):
    return f"{'-' if amount < 0 else ''}${abs(amount):,.0f}"


def review_records(customers):
    incomes = [row["INCOME"] for _, row in customers
               if row["INCOME"] is not None and row["INCOME"] > 0]
    income_limits = fences(incomes) if len(incomes) >= 4 else None
    flagged = set()
    income_flags = 0
    for line, row in customers:
        reasons = []
        income = row["INCOME"]
        if income is not None and (
            income < 0 or (income_limits and not income_limits[0] <= income <= income_limits[1])
        ):
            reasons.append(f"unusual income of {money(income)}")
            income_flags += 1
        for field, label in SPENDING.items():
            amount = row[field]
            if amount is not None and amount < 0:
                reason = f"{label} is {money(amount)}"
                if field == "MNTREGULARPRODS":
                    total, gold = row["MNTTOTAL"], row["MNTGOLDPRODS"]
                    if total is not None and gold is not None and total - gold == amount:
                        reason += f" ({money(total)} grocery and wine total minus {money(gold)} in gold products)"
                reasons.append(reason)
        if reasons:
            flagged.add(line)
            print(f"  CSV line {line} — " + ", ".join(reasons))
    print(f"  {len(flagged):,} records to review. {income_flags:,} unusual incomes flagged.")
    if income_limits:
        print("  Income is flagged when negative or well outside the middle half of recorded incomes"
              " (using 1.5 times the width of that middle half).")
    return flagged


def compare_spending(customers, flagged):
    families = defaultdict(list)
    incomplete = 0
    for line, row in customers:
        if line in flagged:
            continue
        if any(row[key] is None for key in ("INCOME", "MNTTOTAL", *FAMILY)):
            incomplete += 1
            continue
        family = tuple(row[key] for key in FAMILY)
        families[family].append((line, row["INCOME"], row["MNTTOTAL"]))

    high, low = [], []
    too_few = 0
    for family, group in families.items():
        for line, income, total in group:
            neighbors = sorted(
                (abs(other_income - income), other_line, spend)
                for other_line, other_income, spend in group
                if other_line != line and abs(other_income - income) <= 10_000
            )[:25]
            if len(neighbors) < 12:
                too_few += 1
                continue
            spends = [spend for _, _, spend in neighbors]
            lower, upper = fences(spends)
            typical = median(spends)
            result = (total - typical, line, income, family, total, typical, len(spends))
            if total > upper:
                high.append(result)
            elif total < lower:
                low.append(result)

    compared = len(customers) - len(flagged) - incomplete - too_few
    print(f"  Compared {compared:,} customers. Skipped {len(flagged):,} flagged records, "
          f"{incomplete:,} with missing data and {too_few:,} with too few peers.")
    print("  Peers have the same numbers of children and teens at home, and income within $10,000.")
    print("  Each comparison uses the closest 12 to 25 peers by income and their median spending.")
    print("  Spending is the recorded grocery and wine total, excluding gold products.")
    print("  A flag means spending falls more than 1.5 times the width of the peers’ middle"
          " spending range beyond either end of that range.")
    for label, results in (("Spent far more", high), ("Spent far less", low)):
        print(f"\n  {label} — {len(results):,} customers")
        ranked = sorted(results, key=lambda result: (-abs(result[0]), result[1]))
        for gap, line, income, (kids, teens), total, typical, count in ranked[:8]:
            direction = "above" if gap > 0 else "below"
            child_label = "child" if kids == 1 else "children"
            teen_label = "teen" if teens == 1 else "teens"
            print(f"    CSV line {line} — spent {money(total)}, {money(abs(gap))} {direction} "
                  f"the {money(typical)} peer median ({count} peers). "
                  f"Income {money(income)}, {kids:g} {child_label} and {teens:g} {teen_label} at home.")
        if len(results) > 8:
            other_lines = sorted(result[1] for result in ranked[8:])
            print("    Other flagged CSV lines")
            for start in range(0, len(other_lines), 12):
                print("      " + ", ".join(map(str, other_lines[start:start + 12])))


def main():
    customers = list(read_customers())
    print(f"Reviewed {len(customers):,} customers. CSV line numbers include the header on line 1.")
    print("\n1. Which records should we check for typos or calculation problems?")
    flagged = review_records(customers)
    print("\n2. Who spends far more or far less than similar households?")
    compare_spending(customers, flagged)


if __name__ == "__main__":
    main()
