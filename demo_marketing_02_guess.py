"""Predict campaign response and shopping counts from similar customers."""
from statistics import mean

from demo_marketing_01_remember import CHANNELS, RESPONSE, customers

PROFILE = ("INCOME", "AGE", "KIDHOME", "TEENHOME")
PAST_CAMPAIGNS = tuple(f"ACCEPTEDCMP{number}" for number in range(1, 6))
NEIGHBORS = 31


def nearest(customer, history, features, target):
    """Return the closest records with known outcomes."""
    comparable = [row for row in history if row.get(target) is not None]
    if not comparable:
        return []

    scales = {}
    for feature in features:
        known = [row[feature] for row in comparable if row.get(feature) is not None]
        if customer.get(feature) is not None and len(set(known)) > 1:
            scales[feature] = max(known) - min(known)

    def distance(row):
        return sum(
            abs(row[feature] - customer[feature]) / scale
            if row.get(feature) is not None else 1
            for feature, scale in scales.items()
        )

    return sorted(comparable, key=distance)[:NEIGHBORS] if scales else comparable


def guess(customer, history, features, target):
    """Average known outcomes from the closest comparable records."""
    neighbors = nearest(customer, history, features, target)
    if not neighbors:
        return None, 0
    return mean(row[target] for row in neighbors), len(neighbors)


def main():
    records = list(customers())
    (line, caller), *remaining = records
    history = [row for _, row in remaining]

    print(f"1. Will the customer on CSV line {line} say yes to the next campaign?")
    chance, count = guess(caller, history, PROFILE + PAST_CAMPAIGNS, RESPONSE)
    if chance is None:
        print("   There are no known campaign responses to use for a prediction.")
    else:
        answer = "Yes" if chance >= 0.5 else "No"
        print(f"   {answer} is the more likely answer (estimated yes chance {chance:.0%}).")
        print(f"   Based on {count} historical customers with similar profiles and past campaign responses.")

    signup = {"INCOME": 55000, "AGE": 40, "KIDHOME": 1, "TEENHOME": 0}
    print("\n2. How often might a new sign-up shop with us?")
    print("   Example profile: age 40, income 55,000, one child and no teens at home.")
    for label, channel in zip(("In store", "Online", "By catalog"), CHANNELS):
        count, _ = guess(signup, history, PROFILE, channel)
        estimate = f"about {count:.1f} purchases" if count is not None else "unknown"
        print(f"   {label}: {estimate}")
    print("   These are counts over the purchase history represented in the data.")
    print("   The file does not specify a purchase-count period, so a monthly forecast is unavailable.")


if __name__ == "__main__":
    main()
