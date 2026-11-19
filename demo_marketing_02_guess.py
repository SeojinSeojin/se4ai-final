"""Estimate campaign response and purchase counts from historical customers."""

import csv
import random
from heapq import nsmallest
from pathlib import Path
from statistics import mean


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
CHANNELS = {
    "in store": "NUMSTOREPURCHASES+",
    "online": "NUMWEBPURCHASES+",
    "by catalog": "NUMCATALOGPURCHASES+",
}
SIGNUP = ("AGE", "INCOME", "KIDHOME", "TEENHOME")
CAMPAIGN = SIGNUP + (
    "RECENCY", *CHANNELS.values(), "NUMDEALSPURCHASES+",
    "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4",
    "ACCEPTEDCMP5",
)
NEIGHBORS = 25


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            yield {
                name: float(value) if name[0].isupper() else value
                for name, raw in row.items()
                if not name.endswith("X") and (value := raw.strip()) not in ("?", "")
            }


class SimilarCustomers:
    def __init__(self, rows, features, targets):
        self.targets = targets
        self.rows = [row for row in rows if all(target in row for target in targets)]
        self.scales = {}
        for feature in features:
            values = sorted(row[feature] for row in self.rows if feature in row)
            if values and isinstance(values[0], float):
                # Use the middle 80% to limit the influence of unusually large values.
                span = values[int(0.9 * (len(values) - 1))] - values[
                    int(0.1 * (len(values) - 1))
                ]
                self.scales[feature] = span or values[-1] - values[0] or 1
            elif values:
                self.scales[feature] = None
        self.fallback = tuple(mean(row[target] for row in self.rows) for target in targets)

    def predict(self, customer):
        features = [(name, scale) for name, scale in self.scales.items() if name in customer]

        def distance(row):
            differences = [
                1 if name not in row else
                float(customer[name] != row[name]) if scale is None else
                min(abs(customer[name] - row[name]) / scale, 1)
                for name, scale in features
            ]
            return mean(differences)

        if not features:
            return self.fallback
        comparable = (row for row in self.rows if any(name in row for name, _ in features))
        neighbors = nsmallest(NEIGHBORS, comparable, key=distance)
        if not neighbors:
            return self.fallback
        return tuple(mean(row[target] for row in neighbors) for target in self.targets)


def main():
    customers = list(load_customers())
    random.Random(42).shuffle(customers)
    split = len(customers) // 5
    held_out, history = customers[:split], customers[split:]

    campaign = SimilarCustomers(history, CAMPAIGN, (RESPONSE,))
    shopping = SimilarCustomers(history, SIGNUP, tuple(CHANNELS.values()))
    example = held_out[0]
    yes_rate, = campaign.predict(example)
    answer = "Yes" if yes_rate > 0.5 else "No"

    print("Will this customer say yes to the next campaign?")
    print(f"  Example existing customer: {answer}. About {yes_rate:.0%} of similar")
    print("  customers said yes to the recorded campaign. For a limited budget,")
    print("  call the customers with the highest estimated response rates first.")
    print()
    print("How often will a new sign-up shop with us?")
    signup = {"AGE": 45, "INCOME": 50000, "KIDHOME": 1, "TEENHOME": 0}
    print("  Example sign-up: age 45, income 50,000, one child and no teens at home.")
    for channel, count in zip(CHANNELS, shopping.predict(signup)):
        print(f"  {count:.1f} purchases {channel} on average among similar customers.")
    print("  These estimates cover the dataset's purchase-count period, whose length")
    print("  is unspecified. They cannot be expressed as monthly or yearly rates.")
    print()
    print("Campaign estimates assume the recorded shopping history was available")
    print("before the campaign and that future campaigns have similar response patterns.")


if __name__ == "__main__":
    main()
