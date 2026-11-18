"""Review marketing data quality and compare spending with similar households."""

from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PEER_LIMIT = 30
MIN_PEERS = 10
MIN_SPENDING_GAP = 100


def amount(value):
    return f"{value:,.2f}".removesuffix(".00")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    columns = {col.txt.rstrip("+-"): col.at for col in table.cols.values()}
    income, kids, teens, total = (
        columns[name] for name in ("INCOME", "KIDHOME", "TEENHOME", "MNTTOTAL")
    )
    spending = {name: index for name, index in columns.items() if name.startswith("MNT")}
    positive_incomes = [row[income] for row in table.rows
                        if row[income] != "?" and row[income] > 0]
    typical_income = median(positive_incomes) if positive_incomes else None
    records = list(enumerate(table.rows, start=2))
    households = defaultdict(list)
    review_count = 0
    missing_count = 0

    print(f"Reviewed {len(records):,} customer records. Numbers identify CSV lines "
          "(the header is line 1).")
    print("\n1. Records to check for possible typos")
    print("Income review flags nonpositive values and values below one tenth "
          "or above twice the median. Spending review flags negative amounts.")
    if typical_income is not None:
        print(f"Median income {amount(typical_income)}. Unusual positive income can be genuine.")

    for line, row in records:
        pay = row[income]
        reasons = []
        if pay != "?" and pay <= 0:
            reasons.append(f"nonpositive income {amount(pay)}")
        elif pay != "?" and typical_income is not None and (
            pay < typical_income / 10 or pay > typical_income * 2
        ):
            reasons.append(f"unusually {'low' if pay < typical_income else 'high'} "
                           f"income {amount(pay)}")
        for name, index in spending.items():
            value = row[index]
            if value != "?" and value < 0:
                reasons.append(f"negative {'regular-product spending' if name == 'MNTREGULARPRODS' else name} "
                               f"({amount(value)})")
        incomplete = any(row[index] == "?" for index in (income, kids, teens, total))
        if reasons:
            review_count += 1
            print(f"  Line {line:,} — " + ", ".join(reasons))
        elif incomplete:
            missing_count += 1
        else:
            households[row[kids], row[teens]].append((line, pay, row[total]))
    print(f"{review_count:,} records flagged for review.")
    print("Check how regular-product spending was calculated wherever it appears negative.")

    print("\n2. Customers who spend far more or less than similar households")
    print("Each customer is compared with up to 30 of the closest incomes, among "
          "other customers with the same numbers of children and teens at home "
          "and income within 20% of theirs. "
          "At least 10 peers are required. Records flagged above are excluded.")
    print("The cutoff starts with the range covering the middle half of peer spending. "
          "We extend both ends by 1.5 times the width of that range. "
          "Listed customers fall outside the extended range and spend at least 100 "
          "more or less than the peer median.")

    high, low = [], []
    thin_count = 0
    for (kid_count, teen_count), group in households.items():
        for line, pay, spent in group:
            neighbors = sorted(
                (abs(other_pay - pay), other_line, other_spent)
                for other_line, other_pay, other_spent in group
                if other_line != line and abs(other_pay - pay) <= pay * 0.20
            )[:PEER_LIMIT]
            if len(neighbors) < MIN_PEERS:
                thin_count += 1
                continue
            peer_spending = [other_spent for _, _, other_spent in neighbors]
            lower, center, upper = quantiles(peer_spending, n=4, method="inclusive")
            spread = upper - lower
            gap = spent - center
            details = (abs(gap), line, pay, kid_count, teen_count, spent,
                       center, len(neighbors))
            if gap >= MIN_SPENDING_GAP and spent > upper + 1.5 * spread:
                high.append(details)
            elif gap <= -MIN_SPENDING_GAP and spent < lower - 1.5 * spread:
                low.append(details)

    print(f"Compared {len(records) - review_count - missing_count - thin_count:,} records. "
          f"Skipped {missing_count:,} with missing comparison fields and "
          f"{thin_count:,} with too few peers.")
    for label, results in [("Spend far more", high), ("Spend far less", low)]:
        print(f"\n{label} ({len(results):,})")
        for gap, line, pay, kid_count, teen_count, spent, center, peer_count in sorted(
            results, key=lambda result: (-result[0], result[1])
        ):
            print(f"  Line {line:,} — income {amount(pay)}, children at home {kid_count}, "
                  f"teens at home {teen_count}, spent {amount(spent)} vs. {amount(center)} "
                  f"for a typical peer ({amount(gap)} difference, {peer_count} peers).")


if __name__ == "__main__":
    main()
