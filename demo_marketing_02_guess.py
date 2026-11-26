"""Forecast campaign replies and purchase counts from Marketing_Analytics.csv."""

import csv
from heapq import nsmallest
from pathlib import Path
from random import Random


SIGNUP_FIELDS = ("INCOME", "KIDHOME", "TEENHOME", "AGE")
CAMPAIGN_FIELDS = SIGNUP_FIELDS + (
    "RECENCY", "MNTTOTAL", "NUMDEALSPURCHASES+", "NUMWEBPURCHASES+",
    "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+", "NUMWEBVISITSMONTH+",
    "CUSTOMER_DAYS+", "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3",
    "ACCEPTEDCMP4", "ACCEPTEDCMP5",
)
RESPONSE = "RESPONSE+"
CHANNELS = {
    "In store": "NUMSTOREPURCHASES+",
    "Online": "NUMWEBPURCHASES+",
    "By catalog": "NUMCATALOGPURCHASES+",
}


def read_customers(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source, skipinitialspace=True):
            customer = {}
            for column, value in row.items():
                if column.endswith("X"):
                    continue
                value = value.strip()
                if value in ("", "?"):
                    customer[column] = None
                elif column[0].isupper():
                    customer[column] = float(value)
                else:
                    customer[column] = value
            yield customer


class SimilarCustomers:
    def __init__(self, customers, features, targets, neighbors):
        self.features = features
        self.targets = targets
        self.neighbors = neighbors
        self.examples = [
            row for row in customers if all(row[target] is not None for target in targets)
        ]
        self.ranges = {}
        for field in features:
            if field[0].isupper():
                values = [row[field] for row in self.examples if row[field] is not None]
                if values and max(values) > min(values):
                    self.ranges[field] = max(values) - min(values)

    def distance(self, query, example):
        total = 0.0
        compared = 0
        for field in self.features:
            left, right = query.get(field), example[field]
            if left is None:
                continue
            if field in self.ranges:
                difference = 1.0 if right is None else min(
                    1.0, abs(left - right) / self.ranges[field]
                )
            elif not field[0].isupper():
                difference = float(left != right)
            else:
                continue
            total += difference ** 2
            compared += 1
        return total / compared if compared else float("inf")

    def predict(self, query):
        nearest = nsmallest(
            self.neighbors, self.examples, key=lambda row: self.distance(query, row)
        )
        if self.distance(query, nearest[0]) == float("inf"):
            nearest = self.examples
        return tuple(
            sum(row[target] for row in nearest) / len(nearest) for target in self.targets
        )


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    customers = list(read_customers(path))
    Random(42).shuffle(customers)
    split = len(customers) * 4 // 5
    training, holdout = customers[:split], customers[split:]
    campaign = SimilarCustomers(training, CAMPAIGN_FIELDS, (RESPONSE,), neighbors=35)
    shopping = SimilarCustomers(training, SIGNUP_FIELDS, tuple(CHANNELS.values()), neighbors=50)

    # Use two held-out customer records to demonstrate the two kinds of forecast.
    caller = holdout[0]
    chance, = campaign.predict(caller)
    answer = "yes" if chance >= 0.5 else "no"
    print("1. Will this existing customer say yes to the next campaign?")
    print(f"   Example forecast: {answer} ({chance:.0%} estimated chance of a yes).")
    print("   For a limited call list, start with the highest estimated chances.")

    responses = [
        (campaign.predict(row)[0], row[RESPONSE])
        for row in holdout if row[RESPONSE] is not None
    ]
    top = sorted(responses, reverse=True, key=lambda pair: pair[0])[:len(responses) // 5]
    top_rate = sum(reply for _, reply in top) / len(top)
    overall_rate = sum(reply for _, reply in responses) / len(responses)
    print(f"   In a historical check, {top_rate:.0%} of the highest-scored fifth")
    print(f"   said yes, compared with {overall_rate:.0%} across the whole check group.")

    signup = holdout[1]
    print("\n2. How often will this new customer shop through each channel?")
    print("   Example forecast using age, income, and children and teens at home.")
    fields = tuple(CHANNELS.values())
    errors = [0.0] * len(fields)
    checked = 0
    for row in holdout:
        if all(row[field] is not None for field in fields):
            checked += 1
            for index, (prediction, field) in enumerate(zip(shopping.predict(row), fields)):
                errors[index] += abs(prediction - row[field])

    for channel, count, error in zip(CHANNELS, shopping.predict(signup), errors):
        print(f"   {channel}: about {count:.1f} purchases "
              f"(average error in the historical check: {error / checked:.1f}).")
    print("   Counts use the same reporting period as the retailer's historical data.")


if __name__ == "__main__":
    main()
