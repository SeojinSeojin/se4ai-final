"""Estimate campaign response and channel purchases from similar customers."""

from heapq import nsmallest
from statistics import mean

from demo_marketing_01_remember import (
    COMPLAINT, PURCHASES, RECENCY, RESPONSE, TENURE, read_customers,
)


CAMPAIGN_FEATURES = (RECENCY, TENURE, COMPLAINT, *PURCHASES)
SIGNUP_FEATURES = ("AGE", "INCOME", "KIDHOME", "TEENHOME")
CHANNELS = dict(zip(PURCHASES, ("Online", "Catalog", "In store")))
NEIGHBORS = 50


def guess(profile, history, features, target):
    examples = [row for row in history if row[target] is not None]
    if not examples:
        return None, 0

    scales = {}
    for feature in features:
        values = [row[feature] for row in examples if row[feature] is not None]
        if values and profile[feature] is not None:
            span = max(values) - min(values)
            if span:
                scales[feature] = span

    def distance(row):
        # A missing comparison gets the maximum normalized distance.
        return sum(
            abs(row[feature] - profile[feature]) / span
            if row[feature] is not None else 1
            for feature, span in scales.items()
        )

    comparable = [
        row for row in examples if any(row[feature] is not None for feature in scales)
    ]
    neighbors = nsmallest(NEIGHBORS, comparable, key=distance) if comparable else examples
    return mean(row[target] for row in neighbors), len(neighbors)


def main():
    customers = list(read_customers())
    record, profile = customers[0]
    history = [row for _, row in customers[1:]]
    print(f"Example customer from data row {record}, held out from the comparisons.")

    print("\nWill this customer say yes to the next campaign?")
    chance, count = guess(profile, history, CAMPAIGN_FEATURES, RESPONSE)
    if chance is None:
        print("There are no past campaign results to make a guess.")
    else:
        answer = "Yes" if chance >= 0.5 else "No"
        print(f"Best guess: {answer}. {chance:.0%} of {count} customers with similar")
        print("shopping and account histories said yes to the recorded campaign.")

    print("\nHow often might a new sign-up shop with us?")
    print("For a sign-up with this customer's age, income and children at home:")
    for target in reversed(PURCHASES):
        estimate, count = guess(profile, history, SIGNUP_FEATURES, target)
        if estimate is None:
            print(f"  {CHANNELS[target]}: no purchase records available")
        else:
            print(f"  {CHANNELS[target]}: {estimate:.1f} purchases on average "
                  f"across {count} comparable customers")
    print("These estimates use the purchase counts as recorded in the data.")


if __name__ == "__main__":
    main()
