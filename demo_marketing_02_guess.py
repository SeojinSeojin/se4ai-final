"""Predict campaign response and purchase counts from similar customers."""

import csv
import random
from pathlib import Path
from statistics import mean


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE"
CHANNELS = ("NUMSTOREPURCHASES", "NUMWEBPURCHASES", "NUMCATALOGPURCHASES")
SIGNUP_FIELDS = ("INCOME", "AGE", "KIDHOME", "TEENHOME")
CAMPAIGN_FIELDS = SIGNUP_FIELDS + (
    "RECENCY", "MNTTOTAL", "CUSTOMER_DAYS", *CHANNELS,
    "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4",
    "ACCEPTEDCMP5",
)
NEIGHBORS = 35


def load_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        columns = {
            header: header.rstrip("+-")
            for header in reader.fieldnames
            if not header.endswith("X")
        }
        customers = []
        for raw in reader:
            customer = {}
            for header, name in columns.items():
                value = raw[header].strip()
                if value in ("?", ""):
                    customer[name] = None
                else:
                    customer[name] = float(value) if header[0].isupper() else value
            customers.append(customer)
    return customers


class SimilarCustomers:
    def __init__(self, training, fields, targets):
        self.targets = targets
        self.rows = [
            row for row in training if all(row[target] is not None for target in targets)
        ]
        self.scales = {}
        for field in fields:
            values = sorted(row[field] for row in self.rows if row[field] is not None)
            if values:
                # The middle 90% gives a scale less sensitive to extreme values.
                scale = values[int(0.95 * (len(values) - 1))] - values[
                    int(0.05 * (len(values) - 1))
                ]
                self.scales[field] = scale or values[-1] - values[0] or 1

    def predict(self, profile):
        fields = [field for field in self.scales if profile.get(field) is not None]
        if not fields:
            return tuple(mean(row[target] for row in self.rows) for target in self.targets)

        def distance(row):
            differences = []
            for field in fields:
                value = row[field]
                if value is None:
                    differences.append(1)
                else:
                    differences.append(min(1, abs(profile[field] - value) / self.scales[field]))
            return sum(differences) / len(fields)

        nearest = sorted(self.rows, key=distance)[:NEIGHBORS]
        return tuple(mean(row[target] for row in nearest) for target in self.targets)


def main():
    customers = load_customers()
    random.Random(42).shuffle(customers)
    split = len(customers) * 4 // 5
    training, holdout = customers[:split], customers[split:]

    campaign = SimilarCustomers(training, CAMPAIGN_FIELDS, (RESPONSE,))
    shopping = SimilarCustomers(training, SIGNUP_FIELDS, CHANNELS)

    campaign_cases = [row for row in holdout if row[RESPONSE] is not None]
    ranked = sorted(
        ((campaign.predict(row)[0], row) for row in campaign_cases),
        key=lambda entry: entry[0],
        reverse=True,
    )
    average_response = mean(row[RESPONSE] for row in campaign.rows)
    # Select the example by score without looking at the actual response.
    probability, example = ranked[0]
    decision = "Yes" if probability >= 0.5 else "No"

    print("Should we call this customer?")
    print(f"Example existing customer: days since last purchase = {example['RECENCY']:.0f}.")
    print(f"Prediction: {decision}, with an estimated {probability:.0%} chance of saying yes.")
    print(f"The historical response rate was {average_response:.0%} in the training data.")
    print("For a limited call list, start with the highest estimated chances of saying yes.")
    top_count = max(1, len(ranked) // 10)
    top_rate = mean(row[RESPONSE] for _, row in ranked[:top_count])
    holdout_rate = mean(row[RESPONSE] for row in campaign_cases)
    print(f"In the test group, {top_rate:.0%} of the {top_count} highest-ranked "
          f"customers said yes, compared with {holdout_rate:.0%} across all "
          f"{len(ranked)} test customers.")

    signup = {"AGE": 40, "INCOME": 55000, "KIDHOME": 1, "TEENHOME": 0}
    print("\nHow often will a new sign-up shop?")
    print("Example sign-up: age 40, income 55,000, one child and no teens at home.")
    print("Expected purchases over the dataset's recording period (duration unspecified):")
    shopping_cases = [row for row in holdout if all(row[channel] is not None for channel in CHANNELS)]
    forecasts = [shopping.predict(row) for row in shopping_cases]
    for index, (label, estimate) in enumerate(zip(
        ("In store", "Online", "By catalog"), shopping.predict(signup)
    )):
        target = CHANNELS[index]
        error = mean(abs(prediction[index] - row[target])
                     for prediction, row in zip(forecasts, shopping_cases))
        print(f"  {label}: {estimate:.1f} purchases (average error {error:.1f} "
              f"on {len(shopping_cases)} held-out customers).")


if __name__ == "__main__":
    main()
