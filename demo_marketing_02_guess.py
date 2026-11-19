"""Estimate campaign response and channel purchases from similar customers."""

import csv
import random
from collections import Counter
from pathlib import Path
from statistics import mean, pstdev


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SIGNUP_FIELDS = (
    "INCOME", "AGE", "KIDHOME", "TEENHOME", "MARITAL_DIVORCED",
    "MARITAL_MARRIED", "MARITAL_SINGLE", "MARITAL_TOGETHER", "MARITAL_WIDOW",
    "EDUCATION_2N CYCLE", "EDUCATION_BASIC", "EDUCATION_GRADUATION",
    "EDUCATION_MASTER", "EDUCATION_PHD",
)
CAMPAIGN_FIELDS = SIGNUP_FIELDS + (
    "RECENCY", "CUSTOMER_DAYS+", "NUMSTOREPURCHASES+", "NUMWEBPURCHASES+",
    "NUMCATALOGPURCHASES+", "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3",
    "ACCEPTEDCMP4", "ACCEPTEDCMP5",
)
RESPONSE = "RESPONSE+"
CHANNELS = {
    "In store": "NUMSTOREPURCHASES+",
    "Online": "NUMWEBPURCHASES+",
    "By catalog": "NUMCATALOGPURCHASES+",
}
NEIGHBORS = 50


def load_customers():
    def parse(name, value):
        value = value.strip()
        if value in {"?", ""}:
            return None
        return float(value) if name[0].isupper() else value

    with DATA.open(newline="", encoding="utf-8-sig") as source:
        return [
            {name: parse(name, value) for name, value in row.items()
             if not name.endswith("X")}
            for row in csv.DictReader(source)
        ]


class SimilarCustomers:
    def __init__(self, customers, fields, targets):
        self.targets = tuple(targets)
        self.customers = [
            customer for customer in customers
            if all(customer[target] is not None for target in self.targets)
        ]
        self.fields = {}
        for field in fields:
            values = {row[field] for row in self.customers if row[field] is not None}
            if len(values) < 2:
                continue
            if field[0].isupper():
                observed = [row[field] for row in self.customers if row[field] is not None]
                self.fields[field] = 1 if values <= {0, 1} else pstdev(observed)
            else:
                self.fields[field] = None
        self.baseline = {
            target: mean(row[target] for row in self.customers) for target in self.targets
        }

    def predict(self, profile):
        fields = [
            (field, scale, profile[field]) for field, scale in self.fields.items()
            if profile.get(field) is not None
        ]

        def distance(row):
            differences = []
            for field, scale, value in fields:
                other = row[field]
                if other is not None:
                    difference = (value - other) / scale if scale else float(value != other)
                    differences.append(difference ** 2)
            return sum(differences) / len(differences) if differences else float("inf")

        ranked = sorted((distance(row), index) for index, row in enumerate(self.customers))
        neighbors = [self.customers[index] for score, index in ranked[:NEIGHBORS]
                     if score < float("inf")]
        if not neighbors:
            return self.baseline
        return {target: mean(row[target] for row in neighbors) for target in self.targets}


def main():
    customers = load_customers()
    random.Random(42).shuffle(customers)
    split = len(customers) * 4 // 5
    training, holdout = customers[:split], customers[split:]

    campaign = SimilarCustomers(training, CAMPAIGN_FIELDS, [RESPONSE])
    example = next(row for row in holdout if row[RESPONSE] is not None and row["AGE"] is not None)
    chance = campaign.predict(example)[RESPONSE]
    guess = "Yes" if chance >= 0.5 else "No"
    response_check = [
        (campaign.predict(row)[RESPONSE], row[RESPONSE])
        for row in holdout if row[RESPONSE] is not None
    ]
    top = sorted(response_check, key=lambda pair: pair[0], reverse=True)
    top = top[:max(1, len(top) // 5)]

    print("Will this customer say yes to the next campaign?")
    print(f"  Example existing customer, age {example['AGE']:.0f}")
    print(f"  Best guess: {guess}. Estimated chance of saying yes: {chance:.0%}.")
    print(f"  The average response rate in the training data was {campaign.baseline[RESPONSE]:.0%}.")
    print("  For a limited call budget, start with customers who have the highest scores.")
    print(f"  In the held-out records, {mean(actual for _, actual in top):.0%} of the top-scoring fifth")
    print(f"  said yes, compared with {mean(actual for _, actual in response_check):.0%} across all held-out customers.")

    shopping = SimilarCustomers(training, SIGNUP_FIELDS, CHANNELS.values())
    signup = dict.fromkeys(SIGNUP_FIELDS, 0)
    signup.update(INCOME=60000, AGE=40, KIDHOME=1, MARITAL_SINGLE=1, EDUCATION_GRADUATION=1)
    estimates = shopping.predict(signup)
    errors = Counter()
    checked = 0
    for row in holdout:
        if any(row[target] is None for target in CHANNELS.values()):
            continue
        prediction = shopping.predict(row)
        checked += 1
        for target in CHANNELS.values():
            errors[target] += abs(prediction[target] - row[target])

    print("\nHow often will a new sign-up shop with us?")
    print("  Example: a 40-year-old single graduate with one child and an income of 60,000.")
    print("  Expected purchases over the reporting period represented in the data:")
    for label, target in CHANNELS.items():
        print(f"  {label}: {estimates[target]:.1f} purchases "
              f"(off by {errors[target] / checked:.1f} on average in held-out records).")
    print("  The file gives no reporting-period length for these purchase counts.")
    print("  The checks use a random split of historical records.")


if __name__ == "__main__":
    main()
