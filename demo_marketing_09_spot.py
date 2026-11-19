"""Review questionable records and compare spending with similar households."""

import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PRODUCTS = {
    "MNTWINES": "wine",
    "MNTFRUITS": "fruit",
    "MNTMEATPRODUCTS": "meat",
    "MNTFISHPRODUCTS": "fish",
    "MNTSWEETPRODUCTS": "sweets",
    "MNTGOLDPRODS": "gold products",
}
SPENDING = {**PRODUCTS, "MNTTOTAL": "total spending",
            "MNTREGULARPRODS": "reported regular-product spending"}
FAMILY = ("KIDHOME", "TEENHOME")
FIELDS = ("INCOME", *FAMILY, *SPENDING)
MAX_INCOME_GAP = 10_000
MIN_PEERS = 15
MAX_PEERS = 30
MIN_SPEND_GAP = 200
SHOW_PER_DIRECTION = 10


def read_records():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        numeric = {
            name.rstrip("+-"): name for name in reader.fieldnames
            if name[0].isupper() and not name.endswith("X")
        }
        for raw in reader:
            values = {}
            invalid = []
            for field in FIELDS:
                token = (raw[numeric[field]] or "").strip()
                if token in ("", "?"):
                    values[field] = None
                    continue
                try:
                    value = float(token)
                except ValueError:
                    value = float("nan")
                values[field] = value if isfinite(value) else None
                if values[field] is None:
                    invalid.append(field)
            yield reader.line_num, values, invalid


def quality_flags(row, invalid):
    flags = [f"{field} has an invalid number" for field in invalid]
    income = row["INCOME"]
    if income is not None:
        if income <= 0:
            flags.append(f"nonpositive income ({income:,.0f})")
        elif income < 5_000 or income > 110_000:
            flags.append(f"income at the edge of this file ({income:,.0f})")

    for field, label in SPENDING.items():
        value = row[field]
        if value is not None and value < 0:
            flags.append(f"negative {label} ({value:,.0f})")

    for field, label in zip(FAMILY, ("children", "teens")):
        count = row[field]
        if count is not None and (count < 0 or not count.is_integer()):
            flags.append(f"invalid count of {label} at home ({count:g})")

    total = row["MNTTOTAL"]
    categories = [row[field] for field in PRODUCTS if field != "MNTGOLDPRODS"]
    if total is not None and all(value is not None for value in categories):
        subtotal = sum(categories)
        if abs(total - subtotal) > 0.01:
            flags.append(f"total spending ({total:,.0f}) differs from the five "
                         f"food and wine categories ({subtotal:,.0f})")
    return flags


def compare_spending(groups):
    higher, lower = [], []
    insufficient = 0
    for (kids, teens), household in groups.items():
        for line, income, spend in household:
            peers = sorted(
                (abs(other_income - income), other_line, other_spend)
                for other_line, other_income, other_spend in household
                if other_line != line and abs(other_income - income) <= MAX_INCOME_GAP
            )
            if len(peers) < MIN_PEERS:
                insufficient += 1
                continue

            # Include all ties at the income cutoff so CSV order cannot affect results.
            cutoff = peers[min(len(peers), MAX_PEERS) - 1][0]
            amounts = sorted(amount for distance, _, amount in peers if distance <= cutoff)
            typical = median(amounts)
            gap = spend - typical
            tail_size = len(amounts) // 10
            result = (gap, line, income, kids, teens, spend, typical, len(amounts))
            if gap >= MIN_SPEND_GAP and spend > amounts[-tail_size - 1]:
                higher.append(result)
            elif gap <= -MIN_SPEND_GAP and spend < amounts[tail_size]:
                lower.append(result)
    return higher, lower, insufficient


def print_spending(title, results, direction):
    print(f"\n{title} ({len(results):,} records qualify)")
    if not results:
        print("  No records met the comparison rule.")
        return
    print(f"  Showing up to {SHOW_PER_DIRECTION} with the largest spending gaps.")
    ranked = sorted(results, key=lambda result: (-direction * result[0], result[1]))
    for gap, line, income, kids, teens, spend, typical, peers in ranked[:SHOW_PER_DIRECTION]:
        print(f"  Line {line:,} | income {income:,.0f} | children {kids:g}, teens {teens:g}"
              f" | spent {spend:,.0f} vs. peer median {typical:,.0f}"
              f" ({abs(gap):,.0f} {('more' if gap > 0 else 'less')}, {peers} peers)")

    remaining = ranked[SHOW_PER_DIRECTION:]
    if remaining:
        print("  Other qualifying CSV lines, in order of spending gap")
        for start in range(0, len(remaining), 15):
            print("    " + ", ".join(str(result[1]) for result in remaining[start:start + 15]))


def main():
    records = list(read_records())
    groups = defaultdict(list)
    flagged = []
    missing = 0
    print(f"Reviewed {len(records):,} customer records.")
    print("Line numbers locate records in the CSV. The header is line 1.")
    print("\n1. Customer records to verify")
    print("   Income review thresholds are below 5,000 or above 110,000.")
    for line, row, invalid in records:
        flags = quality_flags(row, invalid)
        if flags:
            flagged.append(line)
            print(f"   Line {line:,} | " + " / ".join(flags))
        elif any(row[field] is None for field in ("INCOME", *FAMILY, "MNTTOTAL")):
            missing += 1
        else:
            family = tuple(row[field] for field in FAMILY)
            groups[family].append((line, row["INCOME"], row["MNTTOTAL"]))
    print(f"   {len(flagged):,} records flagged for review. Verify them against the source.")

    higher, lower, insufficient = compare_spending(groups)
    print("\n2. Customers spending much more or less than similar households")
    print("   Spending is the recorded total for the five food and wine categories.")
    print("   Peers have the same counts of children and teens at home. We use the")
    print(f"   {MAX_PEERS} closest incomes within {MAX_INCOME_GAP:,}, including ties,")
    print(f"   and require at least {MIN_PEERS} peers. A large gap means spending")
    print(f"   at least {MIN_SPEND_GAP:,} above or below the peer median and")
    print("   toward the top or bottom tenth of the peer spending range.")
    compared = len(records) - len(flagged) - missing - insufficient
    print(f"   Compared {compared:,} records. Skipped {len(flagged):,} flagged records,")
    print(f"   {missing:,} with missing comparison values, and {insufficient:,} with too few peers.")
    print_spending("Spent much more", higher, 1)
    print_spending("Spent much less", lower, -1)


if __name__ == "__main__":
    main()
