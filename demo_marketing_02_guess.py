"""Predict campaign acceptance and purchase counts from historical customers."""

import csv
import random
from heapq import nsmallest
from pathlib import Path
from statistics import mean


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SIGNUP_FEATURES = ("AGE", "INCOME", "KIDHOME", "TEENHOME")
CAMPAIGN_FEATURES = SIGNUP_FEATURES + (
    "RECENCY",
    "MNTWINES",
    "MNTTOTAL",
    "NUMSTOREPURCHASES+",
    "NUMWEBPURCHASES+",
    "NUMCATALOGPURCHASES+",
    "ACCEPTEDCMPOVERALL",
)
RESPONSE = ("RESPONSE+",)
CHANNELS = (
    ("NUMSTOREPURCHASES+", "in store"),
    ("NUMWEBPURCHASES+", "online"),
    ("NUMCATALOGPURCHASES+", "by catalog"),
)


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        return [
            {
                name: None if value.strip() == "?" else
                float(value) if name[0].isupper() else value.strip()
                for name, value in row.items()
                if not name.endswith("X")
            }
            for row in csv.DictReader(source)
        ]


class SimilarCustomers:
    """Average each outcome among the closest customers with that outcome."""

    def __init__(self, customers, features, outcomes, neighbors=40):
        self.customers = customers
        self.outcomes = outcomes
        self.neighbors = neighbors
        self.scales = {}
        for name in features:
            values = [row[name] for row in customers if row[name] is not None]
            if len(values) > 1 and min(values) != max(values):
                self.scales[name] = max(values) - min(values) if name[0].isupper() else 1

    def distance(self, profile, row):
        differences = []
        for name, scale in self.scales.items():
            left, right = profile.get(name), row[name]
            if left is None:
                continue
            if right is None:
                differences.append(1.0)
            elif name[0].isupper():
                differences.append(min(abs(left - right) / scale, 1.0))
            else:
                differences.append(float(left != right))
        return sum(differences) / len(differences) if differences else 1.0

    def predict(self, profile):
        scored = [(self.distance(profile, row), row) for row in self.customers]
        estimates = {}
        for name in self.outcomes:
            closest = nsmallest(
                self.neighbors,
                ((distance, row[name]) for distance, row in scored if row[name] is not None),
                key=lambda pair: pair[0],
            )
            estimates[name] = mean(value for _, value in closest)
        return estimates


def main():
    customers = read_customers()
    random.Random(42).shuffle(customers)
    # Keep duplicate records together so copies cannot leak into the check.
    unique_customers = list({tuple(row.items()): row for row in customers}.values())
    split = len(unique_customers) * 4 // 5
    history, holdout = unique_customers[:split], unique_customers[split:]
    example = next(row for row in holdout if all(row[name] is not None for name in SIGNUP_FEATURES))
    channel_names = tuple(name for name, _ in CHANNELS)

    campaign = SimilarCustomers(history, CAMPAIGN_FEATURES, RESPONSE)
    signup = SimilarCustomers(history, SIGNUP_FEATURES, channel_names)
    chance = campaign.predict(example)[RESPONSE[0]]
    usual_chance = mean(row[RESPONSE[0]] for row in history if row[RESPONSE[0]] is not None)
    guess = "yes" if chance >= 0.5 else "no"
    print("1. Will this customer say yes to the next campaign?")
    print(f"   Example existing customer. Best guess: {guess} ({chance:.0%} estimated chance of yes).")
    print(f"   The historical yes rate was {usual_chance:.0%}. With a limited calling budget,")
    print("   start with customers who have the highest estimated chances of saying yes.")
    print("   This estimates who may respond. The data do not show who would respond because of a call.")

    profile = {name: example[name] for name in SIGNUP_FEATURES}
    estimates = signup.predict(profile)
    print("\n2. How often will a new sign-up shop with us?")
    print(
        f"   Example sign-up: age {profile['AGE']:.0f}, reported income {profile['INCOME']:,.0f}, "
        f"children at home ({profile['KIDHOME']:.0f} younger, {profile['TEENHOME']:.0f} teenage)."
    )
    for name, label in CHANNELS:
        print(f"   About {estimates[name]:.1f} purchases {label}.")
    print("   These are totals over the purchase period represented in the data.")
    print("   The CSV gives no period length for these counts.")

    print("\nHow the estimates performed on customers held out from training")
    response_name = RESPONSE[0]
    actual_and_predicted = [
        (row[response_name], campaign.predict(row)[response_name])
        for row in holdout if row[response_name] is not None
    ]
    response_error = mean((actual - predicted) ** 2 for actual, predicted in actual_and_predicted)
    baseline_error = mean((actual - usual_chance) ** 2 for actual, _ in actual_and_predicted)
    print(f"   Campaign probability error (lower is better): {response_error:.3f}")
    print(f"   Using the same historical yes rate for everyone: {baseline_error:.3f}")
    checked = [(row, signup.predict(row)) for row in holdout]
    for name, label in CHANNELS:
        error = mean(abs(row[name] - prediction[name]) for row, prediction in checked if row[name] is not None)
        print(f"   Purchase estimates {label} were off by {error:.1f} purchases on average.")


if __name__ == "__main__":
    main()
