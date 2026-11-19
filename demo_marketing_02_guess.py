"""Estimate campaign response and purchase counts from similar customers."""

from heapq import nsmallest
from random import Random
from statistics import mean

from demo_marketing_01_remember import CHANNELS, RESPONSE, read_customers


SIGNUP_FIELDS = ("AGE", "INCOME", "KIDHOME", "TEENHOME")
CAMPAIGN_FIELDS = SIGNUP_FIELDS + (
    "RECENCY", *CHANNELS, "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3",
    "ACCEPTEDCMP4", "ACCEPTEDCMP5",
)
NEIGHBORS = 35


def estimate_from(training, fields, targets):
    find_similar = similar_customers(training, fields, targets)

    def predict(profile):
        similar = find_similar(profile)
        return tuple(mean(customer[target] for _, customer in similar) for target in targets)

    return predict


def similar_customers(training, fields, targets):
    """Build a lookup that returns the historical rows behind an estimate."""
    known = [(row, customer) for row, customer in training
             if all(customer[target] is not None for target in targets)]
    scales = {}
    for field in fields:
        values = [customer[field] for _, customer in known if customer[field] is not None]
        if values and max(values) > min(values):
            scales[field] = max(values) - min(values)

    def find_similar(profile):
        available = [(field, profile[field], scale) for field, scale in scales.items()
                     if profile.get(field) is not None]

        def distance(customer):
            return sum(
                abs(value - customer[field]) / scale if customer[field] is not None else 1
                for field, value, scale in available
            )

        return nsmallest(NEIGHBORS, known, key=lambda item: distance(item[1])) if available else known

    return find_similar


def main():
    training = list(read_customers())
    row, profile = training.pop(Random(42).randrange(len(training)))

    response = estimate_from(training, CAMPAIGN_FIELDS, (RESPONSE,))
    chance, = response(profile)
    print(f"Will the customer on CSV row {row} say yes to the next campaign?")
    print(f"Best guess: {'yes' if chance >= 0.5 else 'no'}. "
          f"About {chance:.0%} of similar customers said yes.")
    print("Use the estimate to rank customers when there are only a few calls to make.")

    purchases = estimate_from(training, SIGNUP_FIELDS, CHANNELS)
    signup = dict(AGE=40, INCOME=60_000, KIDHOME=1, TEENHOME=0)
    online, catalog, store = purchases(signup)
    print("\nHow often might a new customer shop with us?")
    print("Example sign-up: age 40, income 60,000, one child and no teens at home.")
    print(f"Estimated purchases: {store:.1f} in store, {online:.1f} online, "
          f"and {catalog:.1f} by catalog.")
    print("These are counts over the purchase history captured in the data. "
          "The CSV gives no fixed period for those counts.")


if __name__ == "__main__":
    main()
