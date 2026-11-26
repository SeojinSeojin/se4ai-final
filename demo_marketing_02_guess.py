"""Demonstrate campaign and shopping predictions using historical customers."""

import csv
import math
import random
from heapq import nsmallest
from pathlib import Path
from statistics import mean, pstdev


SIGNUP_FIELDS = (
    "INCOME", "KIDHOME", "TEENHOME", "AGE",
    "MARITAL_DIVORCED", "MARITAL_MARRIED", "MARITAL_SINGLE",
    "MARITAL_TOGETHER", "MARITAL_WIDOW",
    "EDUCATION_2N CYCLE", "EDUCATION_BASIC", "EDUCATION_GRADUATION",
    "EDUCATION_MASTER", "EDUCATION_PHD",
)
CAMPAIGN_FIELDS = SIGNUP_FIELDS + (
    "RECENCY", "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS",
    "MNTFISHPRODUCTS", "MNTSWEETPRODUCTS", "MNTGOLDPRODS",
    "NUMDEALSPURCHASES+", "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+",
    "NUMSTOREPURCHASES+", "NUMWEBVISITSMONTH+", "ACCEPTEDCMP1",
    "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4", "ACCEPTEDCMP5",
    "COMPLAIN-", "CUSTOMER_DAYS+",
)
RESPONSE = "RESPONSE+"
CHANNELS = {
    "In store": "NUMSTOREPURCHASES+",
    "Online": "NUMWEBPURCHASES+",
    "By catalog": "NUMCATALOGPURCHASES+",
}


def load_customers(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        fields = [name for name in reader.fieldnames if not name.endswith("X")]
        return [
            {
                name: (None if row[name].strip() in {"", "?"}
                       else float(row[name]) if name[0].isupper()
                       else row[name].strip())
                for name in fields
            }
            for row in reader
        ]


class SimilarCustomers:
    """Average outcomes from the nearest historical customers."""

    def __init__(self, training, fields, targets, neighbors=25):
        self.fields = fields
        self.targets = targets
        self.neighbors = neighbors
        self.training = [
            (tuple(row[field] for field in fields), row)
            for row in training
            if all(row[target] is not None for target in targets)
        ]
        self.scales = []
        for index, field in enumerate(fields):
            observed = [
                profile[index] for profile, _ in self.training
                if profile[index] is not None
            ]
            scale = pstdev(observed) if field[0].isupper() and observed else 1
            self.scales.append(scale or 1)
        self.averages = {
            target: mean(row[target] for _, row in self.training)
            for target in targets
        }

    def predict(self, customer):
        observed = [
            (index, customer[field], scale)
            for index, (field, scale) in enumerate(zip(self.fields, self.scales))
            if customer[field] is not None
        ]

        def distance(profile):
            total = 0
            compared = 0
            for index, value, scale in observed:
                other = profile[index]
                if other is None:
                    continue
                compared += 1
                if isinstance(value, str):
                    total += value != other
                else:
                    total += ((value - other) / scale) ** 2
            return total / compared if compared else math.inf

        candidates = (
            (distance(profile), row) for profile, row in self.training
        )
        nearest = nsmallest(
            self.neighbors,
            ((gap, row) for gap, row in candidates if math.isfinite(gap)),
            key=lambda pair: pair[0],
        )
        if not nearest:
            return self.averages.copy()
        return {
            target: mean(row[target] for _, row in nearest)
            for target in self.targets
        }


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    customers = load_customers(path)
    random.Random(42).shuffle(customers)
    split = len(customers) * 4 // 5
    training, held_out = customers[:split], customers[split:]
    campaign = SimilarCustomers(training, CAMPAIGN_FIELDS, (RESPONSE,))
    shopping = SimilarCustomers(training, SIGNUP_FIELDS, tuple(CHANNELS.values()))
    example = held_out[0]

    print("1. Is this customer likely to say yes to the next campaign?")
    chance = campaign.predict(example)[RESPONSE]
    outlook = "Yes is more likely" if chance > 0.5 else (
        "No is more likely" if chance < 0.5 else "Yes and no are equally likely"
    )
    print(f"   Example customer: {outlook}. Estimated yes rate: {chance:.0%}.")
    print("   With a limited call budget, start with customers with the highest estimates.")

    scored = sorted(
        ((campaign.predict(row)[RESPONSE], row[RESPONSE])
         for row in held_out if row[RESPONSE] is not None),
        key=lambda pair: pair[0], reverse=True,
    )
    top = scored[:math.ceil(len(scored) / 5)]
    print(f"   In the historical check, {mean(actual for _, actual in top):.0%} "
          f"of the top {len(top)} scored customers said yes, versus "
          f"{mean(actual for _, actual in scored):.0%} across all {len(scored)}.")

    print("\n2. How often might a new sign-up shop through each channel?")
    print("   Example sign-up estimate using profile details alone:")
    predictions = shopping.predict(example)
    for label, target in CHANNELS.items():
        print(f"   {label}: about {predictions[target]:.1f} purchases.")
    print("   These counts use the purchase window in the data. Its length is unspecified.")
    checked = [(shopping.predict(row), row) for row in held_out]
    errors = [
        f"{label.lower()} {mean(abs(guess[target] - row[target]) for guess, row in checked if row[target] is not None):.1f}"
        for label, target in CHANNELS.items()
    ]
    print(f"   In the historical check, typical errors in purchases averaged "
          f"{', '.join(errors)}.")
    print(f"\nBoth checks used {len(held_out)} historical customers held back from training.")


if __name__ == "__main__":
    main()
