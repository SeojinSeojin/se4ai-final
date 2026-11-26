"""Find records to verify and unusual spending among comparable households."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SPENDING = (
    "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS", "MNTFISHPRODUCTS",
    "MNTSWEETPRODUCTS", "MNTGOLDPRODS", "MNTTOTAL", "MNTREGULARPRODS",
)
MIN_PEERS = 10
MAX_PEERS = 30


def load_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file)
        headers = next(reader)
        for cells in reader:
            row = {}
            for name, cell in zip(headers, cells):
                if name.endswith("X"):
                    continue
                key = name.rstrip("+-")
                cell = cell.strip()
                if cell in ("?", ""):
                    row[key] = None
                elif name[0].isupper():
                    row[key] = float(cell)
                else:
                    row[key] = cell
            yield reader.line_num, row


def amount(value):
    return f"{value:,.0f}"


def review_records(customers):
    incomes = [row["INCOME"] for _, row in customers
               if row["INCOME"] is not None and row["INCOME"] > 0]
    low, *_, high = quantiles(incomes, n=200, method="inclusive")
    print("1. Customer records to verify")
    print(f"   Review the lowest and highest 0.5% of positive incomes "
          f"(below {amount(low)} or above {amount(high)}).")
    print("   An unusual income can be genuine. Negative spending may reflect "
          "an adjustment or a calculation issue.")
    flagged = set()
    for line, row in customers:
        reasons = []
        income = row["INCOME"]
        if income is not None and not low <= income <= high:
            reasons.append(f"unusual income of {amount(income)}")
        for field in SPENDING:
            value = row[field]
            if value is not None and value < 0:
                label = {
                    "MNTTOTAL": "total spending",
                    "MNTREGULARPRODS": "regular-product spending",
                }.get(field, field)
                reasons.append(f"negative {label} ({amount(value)})")
        if reasons:
            flagged.add(line)
            print(f"   Line {line}: {'; '.join(reasons)}")
    print(f"   {len(flagged)} records to verify.")
    return flagged


def compare_spending(customers, flagged):
    families = defaultdict(list)
    for line, row in customers:
        income, kids, teens, spend = (
            row[key] for key in ("INCOME", "KIDHOME", "TEENHOME", "MNTTOTAL")
        )
        if line not in flagged and None not in (income, kids, teens, spend):
            families[kids, teens].append((line, income, spend))

    higher, lower = [], []
    compared = 0
    for (kids, teens), family in families.items():
        for line, income, spend in family:
            peers = [peer for peer in family
                     if peer[0] != line and 0.8 * income <= peer[1] <= 1.2 * income]
            peers.sort(key=lambda peer: abs(peer[1] - income))
            peers = peers[:MAX_PEERS]
            if len(peers) < MIN_PEERS:
                continue
            compared += 1
            logged = [math.log1p(peer[2]) for peer in peers]
            center = median(logged)
            spread = 1.4826 * median(abs(value - center) for value in logged)
            gap = math.log1p(spend) - center
            if abs(gap) < max(math.log(2), 3 * spread):
                continue
            result = (abs(gap), line, income, kids, teens, spend,
                      math.expm1(center), len(peers))
            (higher if gap > 0 else lower).append(result)
    return compared, higher, lower


def main():
    customers = list(load_customers())
    print(f"Checked {len(customers):,} customer records. Line numbers refer to the CSV, "
          "with the header on line 1.")
    flagged = review_records(customers)

    compared, higher, lower = compare_spending(customers, flagged)
    print("\n2. Customers who spend much more or less than similar households")
    print("   Spending covers wine, fruit, meat, fish and sweets.")
    print(f"   Compared {compared:,} customers with {MIN_PEERS}–{MAX_PEERS} other "
          "customers who had the same numbers of kids and teens at home "
          "and incomes within 20%.")
    print(f"   Skipped {len(customers) - compared:,} records due to review flags, "
          "missing values or too few peers.")
    print("   Flagged spending roughly twice or half the peer norm or more extreme, "
          "with a stricter cutoff where peer spending varies widely.")
    for label, results in (("Much higher spending", higher), ("Much lower spending", lower)):
        print(f"\n   {label} ({len(results)} customers)")
        for _, line, income, kids, teens, spend, typical, count in sorted(
            results, key=lambda result: (-result[0], result[1])
        ):
            print(f"   Line {line}: spent {amount(spend)} vs. {amount(typical)} typical "
                  f"for {count} peers (income {amount(income)}, "
                  f"{kids:.0f} kids, {teens:.0f} teens).")


if __name__ == "__main__":
    main()
