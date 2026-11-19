"""Estimate campaign response and purchase counts from similar customers."""

from random import Random
from statistics import mean

from demo_marketing_01_remember import PURCHASE_CHANNELS, load_customers

RESPONSE = "RESPONSE+"
SIGNUP = ("AGE", "INCOME", "KIDHOME", "TEENHOME")
OUTREACH = SIGNUP + (
    "RECENCY", "CUSTOMER_DAYS+", "MNTTOTAL", "ACCEPTEDCMPOVERALL",
) + PURCHASE_CHANNELS
CHANNEL_NAMES = dict(zip(PURCHASE_CHANNELS, ("online", "by catalog", "in store")))


def find_neighbors(training, features, neighbors=30):
    scales = {}
    for name in features:
        known = [row[name] for row in training if name in row]
        if known:
            scales[name] = max(known) - min(known) or 1

    def closest(customer):
        def distance(row):
            return sum(
                min(abs(row[name] - customer[name]) / span, 1) if name in row else 1
                for name, span in scales.items() if name in customer
            )

        return sorted(training, key=distance)[:neighbors]

    return closest


def predict_from_neighbors(training, features, targets, neighbors=30):
    closest = find_neighbors(training, features, neighbors)

    def predict(customer):
        matches = closest(customer)
        return tuple(mean(row[target] for row in matches) for target in targets)

    return predict


def main():
    customers = list(load_customers())
    Random(42).shuffle(customers)
    split = len(customers) // 5
    held_out, training = customers[:split], customers[split:]

    campaign_training = [row for _, row in training if RESPONSE in row]
    predict_response = predict_from_neighbors(campaign_training, OUTREACH, (RESPONSE,))
    scored = [
        (predict_response(row)[0], record, row[RESPONSE])
        for record, row in held_out if RESPONSE in row
    ]
    score, record, _ = scored[0]
    print("Should we call this customer about the next campaign?")
    print(f"Example customer (CSV record {record}) — {'Yes' if score >= .5 else 'No'}, "
          f"estimated chance of saying yes: {score:.0%}.")
    print("For a limited call list, start with customers who have the highest estimates.")
    top = sorted(scored, key=lambda result: result[0], reverse=True)[:max(1, len(scored) // 5)]
    print(f"In a check on {len(scored):,} past customers, "
          f"{mean(actual for _, _, actual in top):.0%} of the highest-ranked fifth said yes, "
          f"compared with {mean(actual for _, _, actual in scored):.0%} across the full group.")

    purchase_training = [
        row for _, row in training if all(channel in row for channel in PURCHASE_CHANNELS)
    ]
    predict_purchases = predict_from_neighbors(purchase_training, SIGNUP, PURCHASE_CHANNELS)
    signup = {"AGE": 45, "INCOME": 50_000, "KIDHOME": 1, "TEENHOME": 0}
    estimates = dict(zip(PURCHASE_CHANNELS, predict_purchases(signup)))
    print("\nHow often will a new sign-up shop with us?")
    print("Example sign-up — age 45, income 50,000, one child and no teens at home.")
    print("Expected purchases over the period covered by the recorded counts:")
    for channel in reversed(PURCHASE_CHANNELS):
        print(f"  {CHANNEL_NAMES[channel].capitalize()}: {estimates[channel]:.1f}")
    print("The CSV gives no time window for the channel counts, so these are totals.")

    checked = [
        (row, predict_purchases(row)) for _, row in held_out
        if all(channel in row for channel in PURCHASE_CHANNELS)
    ]
    errors = [
        mean(abs(estimates[index] - row[channel]) for row, estimates in checked)
        for index, channel in enumerate(PURCHASE_CHANNELS)
    ]
    print(f"On {len(checked):,} held-out customers, estimates were off by "
          f"{errors[2]:.1f} purchases in store, {errors[0]:.1f} online "
          f"and {errors[1]:.1f} by catalog on average.")


if __name__ == "__main__":
    main()
