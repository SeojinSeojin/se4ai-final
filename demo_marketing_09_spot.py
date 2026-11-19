"""Flag questionable records and compare spending with similar households."""

from collections import defaultdict
from statistics import median

from demo_marketing_01_remember import read_customers
from demo_marketing_02_guess import NEIGHBORS, similar_customers


FAMILY = ("KIDHOME", "TEENHOME")
SPEND = "MNTTOTAL"
REGULAR = "MNTREGULARPRODS"
GOLD = "MNTGOLDPRODS"
INCOME_WINDOW = 0.20
MIN_PEERS = 5
SHOW = 5


def review_flags(customer, typical_income):
    income = customer["INCOME"]
    if income is not None and (income < typical_income / 10 or income > 2 * typical_income):
        yield f"income {income:,.0f} is unusually low or high for this file"
    for field, amount in customer.items():
        if field.startswith("MNT") and amount is not None and amount < 0:
            total, gold = customer[SPEND], customer[GOLD]
            if field == REGULAR and total is not None and gold is not None and amount == total - gold:
                yield (f"regular-products spending is {amount:,.0f} "
                       f"(recorded total {total:,.0f} minus gold-products spending {gold:,.0f}); "
                       "check how this figure was calculated")
            else:
                yield f"{field} shows negative spending ({amount:,.0f})"


def spending_gaps(households):
    for group in households.values():
        closest = similar_customers(group, ("INCOME",), (SPEND,))
        for row, customer in group:
            income = customer["INCOME"]
            peers = [
                peer for peer_row, peer in closest(customer)
                if peer_row != row and abs(peer["INCOME"] - income) <= INCOME_WINDOW * income
            ][:NEIGHBORS - 1]
            if len(peers) >= MIN_PEERS:
                typical = median(peer[SPEND] for peer in peers)
                yield customer[SPEND] - typical, row, customer, typical, len(peers)


def main():
    customers = list(read_customers())
    incomes = [c["INCOME"] for _, c in customers if c["INCOME"] is not None and c["INCOME"] > 0]
    typical_income = median(incomes) if incomes else 0
    households = defaultdict(list)

    print("Records to verify")
    print(f"Median positive income is {typical_income:,.0f}. Check incomes below "
          f"{typical_income / 10:,.0f} or above {2 * typical_income:,.0f}, and any negative spending.")
    print("Row numbers refer to the CSV, with the header on row 1.")
    flagged = 0
    for row, customer in customers:
        flags = list(review_flags(customer, typical_income))
        if flags:
            flagged += 1
            print(f"  Row {row:,} — " + ". ".join(flags) + ".")
        elif all(customer[field] is not None for field in ("INCOME", *FAMILY, SPEND)):
            households[tuple(customer[field] for field in FAMILY)].append((row, customer))
    print(f"{flagged:,} of {len(customers):,} records flagged for review.")

    print("\nWho spends much more or less than similar households?")
    print("We compare recorded total spending with the median for nearby incomes "
          "and the same numbers of children and teens at home.")
    print(f"Each comparison uses up to {NEIGHBORS - 1} other customers within "
          f"{INCOME_WINDOW:.0%} of the customer's income, excluding flagged records. "
          f"At least {MIN_PEERS} peers are required.")
    gaps = sorted(spending_gaps(households), key=lambda result: result[0])
    print(f"Compared {len(gaps):,} of {len(customers):,} records. "
          f"Showing up to {SHOW} customers in each direction, ranked by the spending gap.")

    for title, results in (("Biggest gaps above peers", reversed(gaps)),
                           ("Biggest gaps below peers", iter(gaps))):
        print(f"\n{title}")
        above = title == "Biggest gaps above peers"
        examples = [result for result in results if (result[0] > 0 if above else result[0] < 0)]
        if not examples:
            print("  No customers in this direction with enough eligible peers.")
        for gap, row, customer, typical, count in examples[:SHOW]:
            print(f"  Row {row:,} — income {customer['INCOME']:,.0f}, "
                  f"{customer['KIDHOME']:.0f} children and {customer['TEENHOME']:.0f} teens at home. "
                  f"Spent {customer[SPEND]:,.0f} vs. {typical:,.1f} typical for {count} peers "
                  f"({gap:+,.1f}).")


if __name__ == "__main__":
    main()
