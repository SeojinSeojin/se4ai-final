"""Review unusual customer records and spending gaps among similar households."""

from collections import defaultdict
from statistics import median, quantiles

from demo_marketing_01_remember import read_customers
from demo_marketing_02_guess import NEIGHBORS, make_neighbor_finder


INCOME = "INCOME"
FAMILY = ("KIDHOME", "TEENHOME")
SPEND = "MNTTOTAL"
PEER_COUNT = NEIGHBORS - 1


def review_records(customers):
    incomes = [row[INCOME] for row in customers if row[INCOME] is not None]
    lower, *_, upper = quantiles(incomes, n=200, method="inclusive") if len(incomes) > 1 else (
        float("-inf"), float("inf")
    )
    spending_fields = [key for key in customers[0] if key.startswith("MNT")]
    flagged = set()
    print("\nWhich records should we check for possible typos?")
    print("Review incomes in the lowest or highest half percent, nonpositive incomes, "
          "and negative spending entries.")
    print("Extreme incomes may be genuine. Check negative amounts against the source "
          "and verify how spending totals were calculated.")
    for row in customers:
        income = row[INCOME]
        reasons = []
        if income is None:
            reasons.append("income missing")
        elif income <= 0 or income < lower or income > upper:
            reasons.append(f"unusual income {income:,.0f}")
        reasons.extend(
            f"{key} = {row[key]:,.0f}" for key in spending_fields
            if row[key] is not None and row[key] < 0
        )
        if reasons:
            flagged.add(row["record"])
            print(f"  Record {row['record']} — {', '.join(reasons)}")
    print(f"{len(flagged):,} of {len(customers):,} records flagged for review.")
    return flagged


def compare_spending(customers, flagged):
    families = defaultdict(list)
    for row in customers:
        if row["record"] in flagged or any(row[key] is None for key in (INCOME, SPEND, *FAMILY)):
            continue
        families[tuple(row[key] for key in FAMILY)].append(row)

    comparisons = []
    for family in families.values():
        if len(family) <= PEER_COUNT:
            continue
        nearby = make_neighbor_finder(family, (INCOME,), SPEND)
        for row in family:
            peer_spending = [
                spending for _, record, spending in nearby(row) if record != row["record"]
            ][:PEER_COUNT]
            typical = median(peer_spending)
            comparisons.append((row[SPEND] - typical, typical, row))

    print("\nWho spends far more or far less than similar customers?")
    print(f"Compared {len(comparisons):,} of {len(customers):,} records. Each comparison uses "
          f"the median spending of {PEER_COUNT} other customers with the "
          "same numbers of children and teens at home and the closest incomes.")
    print(f"Households need at least {PEER_COUNT} eligible peers. Flagged records and records "
          "missing income, family details, or total spending are excluded.")
    print("The table shows the largest gaps in recorded total spending, in the file's units.")
    for direction, label in ((1, "Spends more"), (-1, "Spends less")):
        print(f"\n{label}")
        ranked = sorted(
            (item for item in comparisons if direction * item[0] > 0),
            key=lambda item: (-direction * item[0], item[2]["record"]),
        )[:5]
        if not ranked:
            print("  No records in this group.")
            continue
        print(f"{'Record':>6}  {'Income':>9}  {'Kids':>4}  {'Teens':>5}"
              f"  {'Spent':>8}  {'Typical':>8}  {'Gap':>9}")
        for gap, typical, row in ranked:
            print(f"{row['record']:>6}  {row[INCOME]:>9,.0f}  {row['KIDHOME']:>4.0f}"
                  f"  {row['TEENHOME']:>5.0f}  {row[SPEND]:>8,.0f}"
                  f"  {typical:>8,.1f}  {gap:>+9,.1f}")


def main():
    customers = list(read_customers())
    if not customers:
        print("The file has no customer records to review or compare.")
        return
    print("Record numbers count data rows starting at 1, below the header.")
    flagged = review_records(customers)
    compare_spending(customers, flagged)


if __name__ == "__main__":
    main()
