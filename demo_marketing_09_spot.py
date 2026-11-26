"""Spot records to verify and customers whose spending differs most from peers."""

from collections import defaultdict
from statistics import median, quantiles

from demo_marketing_01_remember import read_customers
from demo_marketing_02_guess import NEIGHBORS, nearest_examples


INCOME = "INCOME"
FAMILY = ("KIDHOME", "TEENHOME")
SPENDING = "MNTTOTAL"
SHORTLIST_SIZE = 5


def review_records(customers):
    incomes = [row[INCOME] for _, row in customers
               if row[INCOME] is not None and row[INCOME] > 0]
    low, high = 0, float("inf")
    if len(incomes) > 1:
        cutoffs = quantiles(incomes, n=400, method="inclusive")
        low, high = cutoffs[0], cutoffs[-1]
    print("Which customer records should we verify?")
    print("Check negative spending, nonpositive income, and the lowest and highest")
    print("0.25% of positive incomes. Unusual values can be genuine.")
    print("Data row numbers start at 1 after the header.")
    clean = []
    for record, row in customers:
        income = row[INCOME]
        issues = []
        if income is not None and (income <= 0 or income < low or income > high):
            issues.append(f"unusual income ({income:,.0f})")
        issues.extend(
            f"negative spending in {name} ({value:,.0f})"
            for name, value in row.items()
            if name.startswith("MNT") and value is not None and value < 0
        )
        if issues:
            print(f"  Data row {record:,} — {', '.join(issues)}")
        else:
            clean.append((record, row))
    print(f"{len(customers) - len(clean):,} of {len(customers):,} records flagged.")
    return clean


def compare_spending(customers):
    households = defaultdict(list)
    for record, row in customers:
        family = tuple(row[field] for field in FAMILY)
        if None not in (*family, row[INCOME], row[SPENDING]):
            households[family].append((record, row))

    gaps = []
    for group in households.values():
        for record, row in group:
            others = [peer for peer_record, peer in group if peer_record != record]
            peers = nearest_examples(row, others, (INCOME,), SPENDING)[:NEIGHBORS]
            if peers:
                typical = median(peer[SPENDING] for peer in peers)
                gaps.append((row[SPENDING] - typical, record, row, typical, len(peers)))

    print("\nWho spends much more or less than similar customers?")
    print(f"Compared {len(gaps):,} customers using recorded total spending (excluding gold products).")
    print(f"Each benchmark is the median for up to {NEIGHBORS} other customers with")
    print("the same numbers of children and teens at home and the closest incomes.")
    print("Flagged records and records missing income, family details or spending were excluded.")
    for label, direction in (("more", 1), ("less", -1)):
        print(f"\nLargest spending gaps among customers who spend {label} than their peers")
        ranked = sorted(gaps, key=lambda entry: direction * entry[0], reverse=True)
        selected = [entry for entry in ranked if direction * entry[0] > 0][:SHORTLIST_SIZE]
        if not selected:
            print("  None found.")
        for gap, record, row, typical, count in selected:
            kids, teens = (int(row[field]) for field in FAMILY)
            print(f"  Data row {record:,} — spent {row[SPENDING]:,.0f} vs. {typical:,.1f} "
                  f"typical for {count} peers ({abs(gap):,.1f} {label}). "
                  f"Income {row[INCOME]:,.0f}, children {kids}, teens {teens}.")


def main():
    compare_spending(review_records(list(read_customers())))


if __name__ == "__main__":
    main()
