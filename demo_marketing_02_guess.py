"""Estimate campaign response and shopping frequency from similar customers."""

from heapq import nsmallest
from random import Random
from statistics import mean

from demo_marketing_01_remember import CHANNELS, read_customers


RESPONSE = "RESPONSE+"
SIGNUP = ("AGE", "INCOME", "KIDHOME", "TEENHOME")
OUTREACH = (*SIGNUP, "RECENCY", "CUSTOMER_DAYS+", *CHANNELS,
            "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4", "ACCEPTEDCMP5")


def nearest_customers(training, customer, features, target):
    """Return the historical rows used to estimate the target."""
    eligible = [row for row in training if row.get(target) is not None]
    if not eligible:
        return []

    scales = {}
    for name in features:
        values = [row[name] for row in eligible if row.get(name) is not None]
        if values and customer.get(name) is not None:
            scales[name] = max(values) - min(values) or 1

    def distance(row):
        differences = [
            ((row[name] - customer[name]) / scale) ** 2
            for name, scale in scales.items() if row.get(name) is not None
        ]
        return mean(differences) if differences else float("inf")

    comparable = [row for row in eligible if any(row.get(name) is not None for name in scales)]
    return nsmallest(25, comparable, key=distance) if comparable else eligible


def estimate(training, customer, features, target):
    neighbors = nearest_customers(training, customer, features, target)
    return mean(row[target] for row in neighbors) if neighbors else None


def main():
    customers = list(read_customers())
    if len(customers) < 3:
        print("There are too few customer records to demonstrate both predictions.")
        return

    Random(42).shuffle(customers)
    (call_line, caller), (signup_line, signup), *training_records = customers
    training = [row for _, row in training_records]

    print(f"1. Will this customer say yes to the next campaign? (CSV line {call_line})")
    rate = estimate(training, caller, OUTREACH, RESPONSE)
    if rate is None:
        print("   No past campaign responses are available to make a guess.")
    else:
        answer = "Yes" if rate > 0.5 else "No"
        print(f"   Best guess: {answer}. An estimated {rate:.0%} of similar customers said yes.")
        print("   The estimate uses past campaign replies and shopping history available before the call.")

    print(f"\n2. How often will a new sign-up shop? (CSV line {signup_line}, treated as a new sign-up)")
    print("   Expected purchases over the same period covered by the historical purchase counts.")
    print("   The estimate uses age, income and the number of children and teens at home.")
    web, catalog, store = CHANNELS
    for label, target in (("In store", store), ("Online", web), ("By catalog", catalog)):
        count = estimate(training, signup, SIGNUP, target)
        result = f"{count:.1f} purchases" if count is not None else "insufficient purchase history"
        print(f"   {label}: {result}")


if __name__ == "__main__":
    main()
