"""Rank campaign contacts using a small sample of recorded responses."""

from random import Random

from demo_marketing_01_remember import FEATURES, RESPONSE, load_customers
from demo_marketing_02_guess import predict


RESPONSE_BUDGET = 100
SHORTLIST_SIZE = 10
NEIGHBORS = 15


def show_shortlist(title, ranked):
    print(f"\n{title}")
    print("CSV data row   Similar customers who responded")
    for row, _, rate in ranked[:SHORTLIST_SIZE]:
        print(f"{row:>12}   {rate:>31.0%}")


def main():
    customers = list(enumerate(load_customers(), 1))
    Random(42).shuffle(customers)
    history = []
    candidates = []
    looked_up = 0
    for row, customer in customers:
        if looked_up < RESPONSE_BUDGET:
            looked_up += 1
            if customer[RESPONSE] is not None:
                history.append(customer)
                continue
        candidates.append((row, customer))

    print(f"Checked {looked_up:,} past response records out of {len(customers):,}.")
    if not history:
        print("Both shortlists need at least one known past response.")
        return

    features = (
        *FEATURES, "KIDHOME", "TEENHOME", *(f"ACCEPTEDCMP{i}" for i in range(1, 6)),
    )
    profiles = [customer for _, customer in candidates]
    rates = predict(history, profiles, features, RESPONSE, neighbors=NEIGHBORS)
    ranked = sorted(
        ((row, customer, rate) for (row, customer), rate in zip(candidates, rates)),
        key=lambda entry: (-entry[2], entry[0]),
    )

    print(f"Each estimate uses up to {NEIGHBORS} similar customers from the sample.")
    print("Start at the top of the relevant list and stop when the budget runs out.")
    print("CSV data rows start at 1 below the header and break ties in the estimates.")
    show_shortlist("1. Who should we contact first for the general campaign?", ranked)
    families = [
        entry for entry in ranked
        if any((entry[1][field] or 0) > 0 for field in ("KIDHOME", "TEENHOME"))
    ]
    show_shortlist("2. Who should we contact first for the family campaign?", families)
    print("The family list includes households with a child or teen recorded at home.")
    print("Both lists use the same past response sample.")


if __name__ == "__main__":
    main()
