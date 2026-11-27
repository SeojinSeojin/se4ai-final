"""Flag questionable records and compare spending with similar households."""

from collections import defaultdict
from statistics import median, quantiles

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import similar_customers

INCOME = "INCOME"
FAMILY = ("KIDHOME", "TEENHOME")
SPENDING = "MNTTOTAL"
PEERS = 15


def main():
    customers = load_customers()
    rows = {id(customer): row for row, customer in enumerate(customers, 1)}
    incomes = [c[INCOME] for c in customers if c[INCOME] is not None]
    lower, _, upper = quantiles(incomes, n=4, method="inclusive")
    margin = 1.25 * (upper - lower)
    low_income, high_income = max(0, lower - margin), upper + margin
    spending_fields = [field for field in customers[0] if field.startswith("MNT")]

    print("Customer record 1 is the first record after the CSV header.")
    print("\n1. Records to check before using them for targeting")
    print(f"Review negative spending and incomes outside the screening range "
          f"of {low_income:,.0f} to {high_income:,.0f}.")
    print("The range extends the middle half of incomes by 1.25 times its width "
          "on each side, with a floor of zero.")
    groups = defaultdict(list)
    flagged = 0
    for customer in customers:
        income = customer[INCOME]
        reasons = []
        if income is not None and not low_income <= income <= high_income:
            reasons.append(f"unusual income ({income:,.0f})")
        for field in spending_fields:
            amount = customer[field]
            if amount is not None and amount < 0:
                label = "regular-product spending" if field == "MNTREGULARPRODS" else field
                reasons.append(f"negative {label} ({amount:,.0f})")
        if reasons:
            flagged += 1
            print(f"  Record {rows[id(customer)]:,} — " + ", ".join(reasons))
            continue
        family = tuple(customer[field] for field in FAMILY)
        if None not in (*family, income, customer[SPENDING]):
            groups[family].append(customer)

    print(f"{flagged:,} records flagged for review. Check the original records "
          "before correcting any values.")
    print("\n2. Customers spending much more or less than similar households")
    print(f"Compare total recorded spending (MNTTOTAL) with the median for the "
          f"{PEERS} other customers closest in income who have the same numbers "
          "of children and teens at home.")
    results = []
    for group in groups.values():
        if len(group) <= PEERS:
            continue
        matches = similar_customers(group, group, (INCOME,), SPENDING, neighbors=PEERS + 1)
        for customer, neighbors in zip(group, matches):
            peers = [peer for peer in neighbors if peer is not customer][:PEERS]
            typical = median(peer[SPENDING] for peer in peers)
            results.append((customer[SPENDING] - typical, rows[id(customer)], customer, typical))

    print(f"Compared {len(results):,} of {len(customers):,} records. Comparisons "
          "require complete matching and spending data, enough peers, and no review flags.")
    for label, direction in (("More than peers", 1), ("Less than peers", -1)):
        print(f"\n{label} — five largest gaps, when available")
        ranked = sorted(
            (result for result in results if direction * result[0] > 0),
            key=lambda result: (-direction * result[0], result[1]),
        )
        if not ranked:
            print("  No customers in this direction.")
        for gap, row, customer, typical in ranked[:5]:
            kids, teens = (customer[field] for field in FAMILY)
            print(f"  Record {row:,} — spent {customer[SPENDING]:,.0f} vs. "
                  f"{typical:,.0f} for peers ({abs(gap):,.0f} "
                  f"{'more' if gap > 0 else 'less'}). Income {customer[INCOME]:,.0f}, "
                  f"children {kids:.0f}, teens {teens:.0f}.")


if __name__ == "__main__":
    main()
