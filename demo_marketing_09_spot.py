"""Find records to review and customers with unusual spending for their household."""

import csv
from pathlib import Path
from statistics import quantiles


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
FAMILY = ("KIDHOME", "TEENHOME")
SPEND = {
    "MNTWINES": "wine",
    "MNTFRUITS": "fruit",
    "MNTMEATPRODUCTS": "meat",
    "MNTFISHPRODUCTS": "fish",
    "MNTSWEETPRODUCTS": "sweets",
    "MNTGOLDPRODS": "gold products",
    "MNTTOTAL": "reported total spending",
    "MNTREGULARPRODS": "reported regular-product spending",
}
MIN_PEERS = 15
MAX_PEERS = 30


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        rows = csv.reader(source)
        headers = next(rows)
        while True:
            line = rows.line_num + 1
            cells = next(rows, None)
            if cells is None:
                break
            if not cells:
                continue
            record = {}
            for header, cell in zip(headers, cells, strict=True):
                header, cell = header.strip(), cell.strip()
                if header.endswith("X"):
                    continue
                name = header.rstrip("+-")
                if cell == "?":
                    record[name] = None
                elif name[0].isupper():
                    record[name] = float(cell)
                else:
                    record[name] = cell
            yield line, record


def data_quality(customers):
    incomes = sorted(row["INCOME"] for _, row in customers
                     if row["INCOME"] is not None and row["INCOME"] > 0)
    income_cutoffs = quantiles(incomes, n=100, method="inclusive") if len(incomes) >= 2 else None
    usable = []
    flagged = 0
    print("1. Which customer records should Sam check?")
    if income_cutoffs:
        low, high = income_cutoffs[0], income_cutoffs[-1]
        print(f"Unusually low or high incomes fall below {low:,.0f} or above {high:,.0f},")
        print("the bottom and top 1% cutoffs among positive incomes in this file.")
    for line, row in customers:
        income = row["INCOME"]
        issues = []
        if income is not None and income <= 0:
            issues.append(f"nonpositive income ({income:,.0f})")
        for field, label in SPEND.items():
            amount = row[field]
            if amount is not None and amount < 0:
                issues.append(f"negative {label} ({amount:,.0f})")
        for field, label in zip(FAMILY, ("children", "teens")):
            count = row[field]
            if count is not None and (count < 0 or not count.is_integer()):
                issues.append(f"invalid count of {label} ({count:g})")
        if all(row[field] is not None for field in ("MNTTOTAL", "MNTGOLDPRODS", "MNTREGULARPRODS")):
            if row["MNTTOTAL"] - row["MNTGOLDPRODS"] != row["MNTREGULARPRODS"]:
                issues.append("regular-product spending differs from reported total minus gold products")
        invalid = bool(issues)
        if income_cutoffs and income is not None and income > 0 and (income < low or income > high):
            issues.append(f"unusually {'low' if income < low else 'high'} income ({income:,.0f})")
        if issues:
            flagged += 1
            status = "excluded from spending comparison" if invalid else "income value worth verifying"
            print(f"  Line {line:,} — {', '.join(issues)} ({status})")
        if not invalid and all(row[field] is not None for field in ("INCOME", *FAMILY, "MNTTOTAL")):
            usable.append((line, row))
    print(f"{flagged:,} of {len(customers):,} records flagged for review.")
    print("The income flags can reflect real customers. Negative regular-product spending")
    print("can come from subtracting gold purchases from a total that already excludes them.")
    return usable


def compare_spending(usable):
    groups = {}
    for line, row in usable:
        family = tuple(row[field] for field in FAMILY)
        groups.setdefault(family, []).append((row["INCOME"], line, row["MNTTOTAL"]))

    above, below = [], []
    compared = 0
    for family, group in groups.items():
        for income, line, spend in group:
            neighbors = sorted(
                (abs(other_income - income), other_line, other_spend)
                for other_income, other_line, other_spend in group
                if other_line != line and abs(other_income - income) <= 0.20 * income
            )[:MAX_PEERS]
            if len(neighbors) < MIN_PEERS:
                continue
            compared += 1
            amounts = [amount for _, _, amount in neighbors]
            lower, typical, upper = quantiles(amounts, n=4, method="inclusive")
            spread = upper - lower
            result = (line, income, family, spend, typical, len(neighbors))
            if spend > upper + 1.5 * spread:
                above.append(result)
            elif spend < lower - 1.5 * spread:
                below.append(result)

    print("\n2. Who spends far more or less than similar customers?")
    print("Spending uses the file's reported total, which excludes gold products.")
    print("Each comparison uses the 15 to 30 closest other incomes within 20%,")
    print("with the same numbers of children and teens at home.")
    print("A flag means spending falls beyond the middle half of peer spending")
    print("by more than 1.5 times the width of that middle half.")
    print(f"Compared {compared:,} customers. {len(usable) - compared:,} had too few peers.")
    for label, results in (("Far above peers", above), ("Far below peers", below)):
        print(f"\n{label} — {len(results):,} customers")
        ranked = sorted(results, key=lambda item: (-abs(item[3] - item[4]), item[0]))
        for line, income, (kids, teens), spend, typical, count in ranked:
            print(f"  Line {line:,} — income {income:,.0f}, children {kids:.0f}, teens {teens:.0f}"
                  f" | spent {spend:,.0f}, typical for {count} peers {typical:,.1f}"
                  f" | gap {spend - typical:+,.1f}")


def main():
    customers = list(read_customers())
    print("Customer references are CSV line numbers, counting the header as line 1.\n")
    usable = data_quality(customers)
    skipped = len(customers) - len(usable)
    print(f"{skipped:,} records had an invalid value or lacked a field needed for comparison.")
    compare_spending(usable)


if __name__ == "__main__":
    main()
