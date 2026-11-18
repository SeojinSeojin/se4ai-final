"""Estimate campaign response and purchases from similar past customers."""

from heapq import nsmallest
from statistics import mean, pstdev

from demo_marketing_01_remember import CHANNELS, RESPONSE, read_customers


SIGNUP = ("AGE", "INCOME", "KIDHOME", "TEENHOME")
PAST_CAMPAIGNS = tuple(f"ACCEPTEDCMP{i}" for i in range(1, 6))
NEIGHBORS = 50


def nearest_customers(profile, customers, features, outcomes):
    eligible = [
        (line, row) for line, row in customers
        if all(row[target] is not None for target in outcomes)
    ]
    # Use only inputs available for this customer, scaled using historical rows.
    scales = {}
    for name in features:
        values = [row[name] for _, row in eligible if row[name] is not None]
        if profile[name] is not None and len(values) > 1:
            scale = pstdev(values)
            if scale:
                scales[name] = scale

    def distance(row):
        return sum(
            ((row[name] - profile[name]) / scale) ** 2
            if row[name] is not None else 1
            for name, scale in scales.items()
        )

    return nsmallest(NEIGHBORS, eligible, key=lambda customer: distance(customer[1]))


def predict(profile, customers, features, outcomes):
    similar = [row for _, row in nearest_customers(profile, customers, features, outcomes)]
    return [mean(row[target] for row in similar) for target in outcomes], len(similar)


def main():
    # Hold out the first customer for both examples.
    (line, profile), *history = read_customers()
    (chance,), matched = predict(
        profile, history, SIGNUP + PAST_CAMPAIGNS, (RESPONSE,)
    )
    answer = "Yes" if chance >= 0.5 else "No"
    print(f"1. Will the customer on CSV line {line} say yes to the next offer?")
    print(f"Best guess: {answer}. {chance:.0%} of {matched} similar customers")
    print("accepted the recorded offer. The comparison uses demographics and")
    print("earlier campaign responses. Use the percentage to rank calls within budget.")

    counts, matched = predict(profile, history, SIGNUP, CHANNELS)
    print("\n2. How often will a new sign-up shop with us?")
    print(f"For a new customer with the demographics of CSV line {line},")
    print(f"here are the average purchase counts among {matched} similar customers:")
    for label, count in zip(("In store", "Online", "By catalog"), (counts[2], *counts[:2])):
        print(f"  {label}: {count:.1f} purchases")
    print("These estimates use age, income and counts of children and teens.")
    print("The CSV gives no purchase time window for a monthly or annual forecast.")


if __name__ == "__main__":
    main()
