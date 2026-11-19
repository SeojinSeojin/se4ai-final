"""Review data quality and find unusually high and low spenders."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PEER_LIMIT = 25
MIN_PEERS = 10
INCOME_WINDOW = 10_000
MIN_SPENDING_GAP = 100
DISPLAY_LIMIT = 8


def review_reasons(record, spending_fields, purchase_fields):
    reasons = []
    income = record["INCOME"]
    if income == "?":
        reasons.append("income is missing")
    elif income < 5_000 or income > 100_000:
        reasons.append(f"income of {income:,} is outside the review range")

    for field in spending_fields:
        amount = record[field]
        if amount != "?" and amount < 0:
            reasons.append(f"{field} is negative ({amount:,})")

    for field in purchase_fields:
        count = record[field]
        if count != "?" and (count < 0 or count > 20):
            reasons.append(f"{field.removesuffix('+')} has an unusual count ({count:,})")
    return reasons


def peer_comparisons(groups):
    high, low = [], []
    too_few_peers = 0
    for customers in groups.values():
        for line, income, spent in customers:
            neighbors = sorted(
                (abs(income - other_income), other_line, other_spent)
                for other_line, other_income, other_spent in customers
                if other_line != line and abs(income - other_income) <= INCOME_WINDOW
            )[:PEER_LIMIT]
            if len(neighbors) < MIN_PEERS:
                too_few_peers += 1
                continue

            peer_spending = [amount for _, _, amount in neighbors]
            typical = median(peer_spending)
            deciles = quantiles(peer_spending, n=10, method="inclusive")
            comparison = (spent - typical, line, income, spent, typical, len(neighbors))
            if spent >= 2 * typical and spent - typical >= MIN_SPENDING_GAP and spent > deciles[-1]:
                high.append(comparison)
            elif spent <= typical / 2 and typical - spent >= MIN_SPENDING_GAP and spent < deciles[0]:
                low.append(comparison)

    return high, low, too_few_peers


def show_spenders(label, comparisons, limit):
    print(f"\n{label} ({len(comparisons)} flagged)")
    if not comparisons:
        print("  No customers met the threshold.")
    for gap, line, income, spent, typical, count in sorted(
        comparisons, key=lambda result: (-abs(result[0]), result[1])
    )[:limit]:
        print(
            f"  Line {line:,} | income {income:,} | spent {spent:,} | "
            f"peer median {typical:,.0f} ({count} peers) | gap {gap:+,.0f}"
        )


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="show every flagged spender")
    limit = None if parser.parse_args().all else DISPLAY_LIMIT

    table = ezr.Tbl(ezr.csv(str(DATA)))
    fields = [column.txt for column in table.cols.values()]
    spending_fields = [name for name in fields if name.startswith("MNT")]
    purchase_fields = [name for name in fields if "PURCHASES" in name]
    flagged = []
    missing = 0
    groups = defaultdict(list)

    for line, row in enumerate(table.rows, start=2):
        record = dict(zip(table.names, row))
        reasons = review_reasons(record, spending_fields, purchase_fields)
        if reasons:
            flagged.append((line, reasons))
            continue

        family = (record["KIDHOME"], record["TEENHOME"])
        spent = record["MNTTOTAL"]
        if "?" in (*family, spent):
            missing += 1
            continue
        groups[family].append((line, record["INCOME"], spent))

    print(f"Reviewed {len(table.rows):,} customer records. Line numbers refer to the CSV, including its header.")
    print(f"\n1. Possible data-entry errors ({len(flagged)} records to verify)")
    print("   Review income below 5,000 or above 100,000, negative spending,")
    print("   and purchase counts below zero or above 20. Unusual values can be genuine.")
    for line, reasons in flagged:
        print(f"   Line {line:,} | " + ", ".join(reasons))

    print("\n2. Customers spending much more or less than similar households")
    print("   Spending is the recorded total (MNTTOTAL), in the file's units.")
    print("   Peers have the same counts of children and teens at home. Each customer")
    print("   is compared with up to 25 other customers closest in income, within 10,000.")
    print("   A flag requires spending above the peer 90th percentile and at least twice")
    print("   the median, or below the peer 10th percentile and at most half the median.")
    print("   Both groups require a gap of at least 100. Largest gaps are shown first.")
    if limit is not None:
        print(f"   Showing up to {limit} per group. Use --all to see every flagged spender.")
    high, low, too_few_peers = peer_comparisons(groups)
    compared = sum(map(len, groups.values())) - too_few_peers
    print(f"   Compared {compared:,}. Skipped {len(flagged)} under review, {missing} with missing")
    print(f"   spending or household details, and {too_few_peers} with fewer than 10 peers.")
    show_spenders("Much higher spending", high, limit)
    show_spenders("Much lower spending", low, limit)


if __name__ == "__main__":
    main()
