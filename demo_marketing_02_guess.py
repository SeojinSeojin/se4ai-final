"""Predict campaign response and purchase counts from past customer records."""

import csv
import random
from pathlib import Path
from statistics import mean


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
CHANNELS = {
    "In store": "NUMSTOREPURCHASES+",
    "Online": "NUMWEBPURCHASES+",
    "By catalog": "NUMCATALOGPURCHASES+",
}
SIGNUP_FIELDS = (
    "INCOME", "AGE", "KIDHOME", "TEENHOME",
    "MARITAL_DIVORCED", "MARITAL_MARRIED", "MARITAL_SINGLE",
    "MARITAL_TOGETHER", "MARITAL_WIDOW",
    "EDUCATION_2N CYCLE", "EDUCATION_BASIC", "EDUCATION_GRADUATION",
    "EDUCATION_MASTER", "EDUCATION_PHD",
)
CAMPAIGN_FIELDS = SIGNUP_FIELDS + (
    "RECENCY", "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS",
    "MNTFISHPRODUCTS", "MNTSWEETPRODUCTS", "MNTGOLDPRODS",
    "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4",
    "ACCEPTEDCMP5",
)
NEIGHBORS = 25


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        return [
            {
                name: None if value in ("?", "") else (
                    float(value) if name[0].isupper() else value
                )
                for name, value in row.items()
                if not name.endswith("X")
            }
            for row in reader
        ]


class NeighborModel:
    def __init__(self, customers, fields, target):
        self.target = target
        self.customers = [row for row in customers if row[target] is not None]
        self.average = mean(row[target] for row in self.customers)
        self.fields = []
        for field in fields:
            values = {row[field] for row in self.customers if row[field] is not None}
            if len(values) > 1:
                span = max(values) - min(values) if field[0].isupper() else None
                self.fields.append((field, span))

    def predict(self, profile):
        distances = []
        for row in self.customers:
            total = 0
            compared = 0
            for field, span in self.fields:
                left, right = profile.get(field), row[field]
                if left is None:
                    continue
                compared += 1
                if right is None:
                    total += 1
                elif span is None:
                    total += left != right
                else:
                    total += min(abs(left - right) / span, 1)
            if compared:
                distances.append((total / compared, row[self.target]))

        # Sort only by distance so target values never break ties.
        distances.sort(key=lambda pair: pair[0])
        nearest = distances[:NEIGHBORS]
        return mean(value for _, value in nearest) if nearest else self.average


def main():
    customers = load_customers()
    random.Random(42).shuffle(customers)
    split = int(0.8 * len(customers))
    training, held_out = customers[:split], customers[split:]
    example = held_out[0]

    campaign = NeighborModel(training, CAMPAIGN_FIELDS, RESPONSE)
    chance = campaign.predict(example)
    decision = "Likely to say yes" if chance >= 0.5 else "More likely to say no"
    print("Should we call this customer about the next campaign?")
    print(f"  {decision}. Estimated chance of a yes: {chance:.0%}.")
    print(f"  The usual yes rate in the training records was {campaign.average:.0%}.")
    print("  The estimate uses the customer's profile, past spending and earlier campaign responses.")

    # Use only sign-up details from the example customer for the cold-start forecast.
    signup = {field: example[field] for field in SIGNUP_FIELDS}
    print("\nHow often might a new sign-up shop with us?")
    print("  For an example sign-up, using household and profile details alone:")
    for label, target in CHANNELS.items():
        model = NeighborModel(training, SIGNUP_FIELDS, target)
        print(f"  {label}: about {model.predict(signup):.1f} purchases.")
    print("  These estimates cover the purchase period represented in the data.")
    print("  The file gives no timeframe for converting them to monthly or yearly counts.")
    print("\nBoth examples use a customer whose results were held out of training.")


if __name__ == "__main__":
    main()
