"""Predict campaign response and shopping by channel from the marketing CSV."""

import csv
from heapq import nsmallest
from pathlib import Path
from random import Random
from statistics import mean


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
SIGNUP_FIELDS = (
    "INCOME", "AGE", "KIDHOME", "TEENHOME",
    "MARITAL_DIVORCED", "MARITAL_MARRIED", "MARITAL_SINGLE",
    "MARITAL_TOGETHER", "MARITAL_WIDOW", "EDUCATION_2N CYCLE",
    "EDUCATION_BASIC", "EDUCATION_GRADUATION", "EDUCATION_MASTER",
    "EDUCATION_PHD",
)
CAMPAIGN_FIELDS = (
    "INCOME", "AGE", "KIDHOME", "TEENHOME", "RECENCY", "CUSTOMER_DAYS+",
    "MNTTOTAL", "NUMSTOREPURCHASES+", "NUMWEBPURCHASES+",
    "NUMCATALOGPURCHASES+", "ACCEPTEDCMP1", "ACCEPTEDCMP2",
    "ACCEPTEDCMP3", "ACCEPTEDCMP4", "ACCEPTEDCMP5",
)
RESPONSE = "RESPONSE+"
CHANNELS = {
    "In store": "NUMSTOREPURCHASES+",
    "Online": "NUMWEBPURCHASES+",
    "By catalog": "NUMCATALOGPURCHASES+",
}


def load_customers():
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
    """Average the outcomes of customers with the closest known profiles."""

    def __init__(self, rows, fields, targets, neighbors):
        self.targets = targets
        self.neighbors = neighbors
        self.scales = {}
        for field in fields:
            values = [row[field] for row in rows if row[field] is not None]
            if values and max(values) > min(values):
                self.scales[field] = max(values) - min(values)
        self.examples = [
            (self.profile(row), tuple(row[target] for target in targets))
            for row in rows
        ]

    def profile(self, customer):
        return tuple(
            None if customer.get(field) is None else customer[field] / scale
            for field, scale in self.scales.items()
        )

    def predict(self, customer):
        profile = self.profile(customer)

        def distance(example):
            differences = [
                abs(left - right)
                for left, right in zip(profile, example[0])
                if left is not None and right is not None
            ]
            return sum(differences) / len(differences) if differences else float("inf")

        ranked = nsmallest(
            self.neighbors,
            ((distance(example), index) for index, example in enumerate(self.examples)),
        )
        outcomes = [self.examples[index][1] for gap, index in ranked if gap < float("inf")]
        predictions = []
        for index in range(len(self.targets)):
            known = [row[index] for row in outcomes if row[index] is not None]
            if not known:
                known = [
                    values[index] for _, values in self.examples
                    if values[index] is not None
                ]
            predictions.append(mean(known))
        return predictions


def main():
    customers = load_customers()
    Random(42).shuffle(customers)
    split = len(customers) * 4 // 5
    train, test = customers[:split], customers[split:]

    campaign = SimilarCustomers(train, CAMPAIGN_FIELDS, (RESPONSE,), neighbors=25)
    signup = SimilarCustomers(train, SIGNUP_FIELDS, tuple(CHANNELS.values()), neighbors=50)

    example = test[0]
    yes_share, = campaign.predict(example)
    print("Will this customer say yes to the next campaign?")
    print(f"Example existing customer (age {example['AGE']:.0f}, last purchase "
          f"{example['RECENCY']:.0f} days ago)")
    print(f"  Best guess: {'Yes' if yes_share >= 0.5 else 'No'}. "
          f"{yes_share:.0%} of similar customers said yes.")
    print("  For a limited call list, start with customers who have the highest yes estimates.")
    results = [
        (campaign.predict(row)[0] >= 0.5, row[RESPONSE] == 1)
        for row in test if row[RESPONSE] is not None
    ]
    calls = sum(predicted for predicted, _ in results)
    yes_calls = sum(predicted and actual for predicted, actual in results)
    overall_rate = mean(actual for _, actual in results)
    if calls:
        print(f"  In {len(results)} test records, {yes_calls} of the {calls} customers "
              f"flagged as yes actually said yes. The overall yes rate was {overall_rate:.0%}.")
    else:
        print(f"  In {len(results)} test records, nobody reached the 50% yes threshold. "
              f"The overall yes rate was {overall_rate:.0%}.")
    print("  This assumes the purchase history and earlier campaign results were known before the offer.")

    print("\nHow often will a new sign-up shop by each channel?")
    print(f"Example sign-up (age {example['AGE']:.0f}), using only the profile "
          "details available at sign-up")
    print("  Estimated purchases over the same period as the recorded counts.")
    print("  The CSV does not specify how long that period is.")
    estimates = signup.predict(example)
    errors = {channel: [] for channel in CHANNELS}
    for row in test:
        for (channel, target), prediction in zip(CHANNELS.items(), signup.predict(row)):
            if row[target] is not None:
                errors[channel].append(abs(prediction - row[target]))
    for channel, estimate in zip(CHANNELS, estimates):
        print(f"  {channel}: about {estimate:.1f} purchases "
              f"(typically off by {mean(errors[channel]):.1f} purchases on the test records).")


if __name__ == "__main__":
    main()
