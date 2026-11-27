"""Estimate campaign response and shopping frequency from similar customers."""

from heapq import nsmallest
from random import Random
from statistics import mean, stdev

from demo_marketing_01_remember import CHANNELS, read_customers


SIGNUP = ("AGE", "INCOME", "KIDHOME", "TEENHOME")
CAMPAIGN = SIGNUP + tuple(f"ACCEPTEDCMP{i}" for i in range(1, 6))
RESPONSE = "RESPONSE+"
CHANNEL_NAMES = dict(zip(CHANNELS, ("Online", "By catalog", "In store")))
NEIGHBORS = 25


def make_neighbor_finder(training, features, target):
    eligible = [row for row in training if row[target] is not None]
    scales = {}
    for feature in features:
        values = [row[feature] for row in eligible if row[feature] is not None]
        scales[feature] = (stdev(values) if len(values) > 1 else 0) or 1

    def find_neighbors(customer):
        nearby = []
        for row in eligible:
            differences = [
                ((customer[key] - row[key]) / scales[key]) ** 2 for key in features
                if customer[key] is not None and row[key] is not None
            ]
            if differences:
                nearby.append((sum(differences) / len(differences), row["record"], row[target]))
        return nsmallest(NEIGHBORS, nearby)

    return find_neighbors


def make_predictor(training, features, target):
    training = list(training)
    find_neighbors = make_neighbor_finder(training, features, target)

    def predict(customer):
        neighbors = find_neighbors(customer)
        return mean(value for _, _, value in neighbors) if neighbors else mean(
            row[target] for row in training if row[target] is not None
        )

    return predict


def main():
    customers = list(read_customers())
    # Reserve the first record for the examples and keep it out of training.
    example, *history = customers
    Random(42).shuffle(history)
    split = len(history) // 5
    holdout, training = history[:split], history[split:]

    campaign = make_predictor(training, CAMPAIGN, RESPONSE)
    chance = campaign(example)
    baseline = mean(row[RESPONSE] for row in training if row[RESPONSE] is not None)
    answer = "Yes" if chance >= 0.5 else "No"
    print("Will this customer say yes to the next campaign?")
    print(f"Record {example['record']} (first data row) — {answer} is the best guess.")
    print(f"Estimated chance of a yes: {chance:.0%}, versus {baseline:.0%} across past customers.")
    print("The estimate uses customer details and responses to earlier offers.")
    ranked = sorted(
        (row for row in holdout if row[RESPONSE] is not None),
        key=campaign,
        reverse=True,
    )
    top = ranked[:max(1, len(ranked) // 5)]
    top_rate = mean(row[RESPONSE] for row in top)
    overall_rate = mean(row[RESPONSE] for row in ranked)
    print(f"In a check on separate past records, {top_rate:.0%} of the top-ranked fifth "
          f"said yes, compared with {overall_rate:.0%} overall.")

    print("\nHow often will a new sign-up shop with us?")
    profile = ", ".join(
        f"{label} {example[key]:,.0f}" for key, label in zip(
            SIGNUP, ("age", "income", "children at home", "teens at home")
        ) if example[key] is not None
    )
    print(f"Example sign-up ({profile}).")
    print("Expected purchases over the period covered by the historical counts.")
    print("The file gives no calendar window for those counts.")
    for channel in reversed(CHANNELS):
        predict = make_predictor(training, SIGNUP, channel)
        error = mean(
            abs(predict(row) - row[channel]) for row in holdout if row[channel] is not None
        )
        print(f"- {CHANNEL_NAMES[channel]}: about {predict(example):.1f} purchases "
              f"(average miss on separate past records: {error:.1f}).")


if __name__ == "__main__":
    main()
