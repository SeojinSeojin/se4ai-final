"""Estimate campaign response and shopping frequency from past customers."""

import csv
import random
from pathlib import Path
from statistics import mean, stdev


SIGNUP_FIELDS = (
    "INCOME", "KIDHOME", "TEENHOME", "AGE",
    "MARITAL_DIVORCED", "MARITAL_MARRIED", "MARITAL_SINGLE",
    "MARITAL_TOGETHER", "MARITAL_WIDOW", "EDUCATION_2N CYCLE",
    "EDUCATION_BASIC", "EDUCATION_GRADUATION", "EDUCATION_MASTER",
    "EDUCATION_PHD",
)
CAMPAIGN_FIELDS = SIGNUP_FIELDS + (
    "RECENCY", "CUSTOMER_DAYS", "MNTTOTAL", "NUMSTOREPURCHASES",
    "NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "ACCEPTEDCMPOVERALL",
)
CHANNELS = (
    ("in store", "NUMSTOREPURCHASES"),
    ("online", "NUMWEBPURCHASES"),
    ("by catalog", "NUMCATALOGPURCHASES"),
)


def load_customers(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        columns = [
            (index, header.rstrip("+-"), header[0].isupper())
            for index, header in enumerate(next(reader))
            if not header.endswith("X")
        ]
        return [
            {
                name: float(row[index]) if numeric else row[index]
                for index, name, numeric in columns
                if row[index] not in ("?", "")
            }
            for row in reader
            if row
        ]


class SimilarCustomers:
    """Predict by averaging the outcomes of nearby training customers."""

    def __init__(self, customers, fields, targets, neighbors=35):
        self.targets = targets
        self.neighbors = neighbors
        self.features = []
        for field in fields:
            values = [row[field] for row in customers if field in row]
            if not values:
                continue
            if isinstance(values[0], float):
                center = mean(values)
                scale = (stdev(values) if len(values) > 1 else 0) or 1
                self.features.append((field, center, scale))
            else:
                self.features.append((field, None, None))
        self.examples = [
            (self.encode(row), tuple(row[target] for target in targets))
            for row in customers
            if all(target in row for target in targets)
        ]

    def encode(self, customer):
        return tuple(
            customer.get(field) if scale is None
            else (customer.get(field, center) - center) / scale
            for field, center, scale in self.features
        )

    def predict(self, customer):
        profile = self.encode(customer)

        def distance(example):
            return sum(
                (left - right) ** 2 if scale is not None else left != right
                for left, right, (_, _, scale) in zip(
                    profile, example[0], self.features
                )
            )

        nearby = sorted(self.examples, key=distance)[:self.neighbors]
        return tuple(mean(outcomes) for outcomes in zip(*(row[1] for row in nearby)))


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    customers = load_customers(path)

    # Keep evaluation customers out of both training and feature scaling.
    random.Random(42).shuffle(customers)
    split = len(customers) * 4 // 5
    training, held_out = customers[:split], customers[split:]

    campaign = SimilarCustomers(training, CAMPAIGN_FIELDS, ("RESPONSE",))
    scored = [
        (campaign.predict(row)[0], row["RESPONSE"])
        for row in held_out if "RESPONSE" in row
    ]
    ranked = sorted(scored, key=lambda result: result[0], reverse=True)
    top = ranked[:max(1, len(ranked) // 5)]
    chance = ranked[0][0]
    answer = "Yes" if chance >= 0.5 else "No"

    print("Would this customer say yes to the next campaign?")
    print(f"  Example existing customer: {answer}. Estimated yes rate: {chance:.0%}.")
    print("  This example is the highest-scoring customer in the test group.")
    print(
        f"  Among {len(scored)} customers held back for testing, "
        f"{mean(actual for _, actual in scored):.0%} said yes overall, "
        f"compared with {mean(actual for _, actual in top):.0%} "
        "in the highest-scoring fifth."
    )
    print("  If call costs are similar, start with the highest yes estimates.")

    print("\nHow often will a new sign-up shop with us?")
    print("  Example: age 40, income 60,000, married, college graduate,")
    print("  with one child and no teens at home.")
    signup = dict.fromkeys(SIGNUP_FIELDS, 0)
    signup.update(
        AGE=40, INCOME=60000, KIDHOME=1, MARITAL_MARRIED=1,
        EDUCATION_GRADUATION=1,
    )
    targets = tuple(field for _, field in CHANNELS)
    shopping = SimilarCustomers(training, SIGNUP_FIELDS, targets)
    predictions = shopping.predict(signup)
    errors = [
        tuple(abs(guess - row[field]) for guess, field in zip(shopping.predict(row), targets))
        for row in held_out if all(field in row for field in targets)
    ]
    for (channel, _), count, channel_errors in zip(CHANNELS, predictions, zip(*errors)):
        print(
            f"  {channel.capitalize()}: about {count:.1f} purchases "
            f"(average test error: {mean(channel_errors):.1f} purchases)."
        )
    print("  Counts use the purchase-history period in the file. Its length is unspecified.")


if __name__ == "__main__":
    main()
