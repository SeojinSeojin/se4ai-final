"""Estimate campaign response and channel purchases using historical neighbors."""

import csv
import random
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
CHANNELS = (
    ("in store", "NUMSTOREPURCHASES+"),
    ("online", "NUMWEBPURCHASES+"),
    ("by catalog", "NUMCATALOGPURCHASES+"),
)
SIGNUP_FEATURES = ("AGE", "INCOME", "KIDHOME", "TEENHOME")
CALL_FEATURES = SIGNUP_FEATURES + (
    "RECENCY", "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS",
    "MNTFISHPRODUCTS", "MNTSWEETPRODUCTS", "MNTGOLDPRODS",
    "NUMDEALSPURCHASES+", "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+",
    "NUMSTOREPURCHASES+", "NUMWEBVISITSMONTH+", "CUSTOMER_DAYS+",
)


def load_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            yield {
                name: None if value.strip() == "?" else
                float(value) if name[0].isupper() else value.strip()
                for name, value in row.items()
                if not name.endswith("X")
            }


class Neighbors:
    def __init__(self, customers, features, target, count):
        self.features = features
        self.target = target
        self.count = count
        self.customers = [row for row in customers if row[target] is not None]
        self.bounds = {}
        for name in features:
            if name[0].isupper():
                values = [row[name] for row in customers if row[name] is not None]
                if values and min(values) < max(values):
                    self.bounds[name] = (min(values), max(values))

    def distance(self, profile, customer):
        differences = []
        for name in self.features:
            value, other = profile.get(name), customer[name]
            if value is None:
                continue
            if other is None:
                differences.append(1.0)
            elif name in self.bounds:
                low, high = self.bounds[name]
                differences.append(min(1.0, abs(value - other) / (high - low)))
            else:
                differences.append(float(value != other))
        return sum(differences) / len(differences) if differences else 1.0

    def predict(self, profile):
        closest = sorted(self.customers, key=lambda row: self.distance(profile, row))
        closest = closest[:self.count]
        return sum(row[self.target] for row in closest) / len(closest)


def main():
    customers = list(load_customers())
    example = customers[0]
    training = customers[1:]
    random.Random(42).shuffle(training)
    campaign = Neighbors(training, CALL_FEATURES, RESPONSE, count=35)

    print("Should Sam call this customer?")
    print("Example from the customer file, using prior shopping activity.")
    probability = campaign.predict(example)
    if probability >= 0.5:
        print(f"Likely yes. About {probability:.0%} of similar customers said yes.")
    else:
        print(f"Likely no. About {probability:.0%} of similar customers said yes.")
    print("For a limited call budget, start with customers with the highest estimates.")

    signup = {"AGE": 40, "INCOME": 60000, "KIDHOME": 1, "TEENHOME": 0}
    print()
    print("How often might a new sign-up shop?")
    print("Example sign-up aged 40, with income of 60,000, one child and no teens.")
    print("Estimated purchase counts over the period represented in the data")
    for label, target in CHANNELS:
        model = Neighbors(training, SIGNUP_FEATURES, target, count=50)
        print(f"  {label.capitalize():12} {model.predict(signup):.1f} purchases")


if __name__ == "__main__":
    main()
