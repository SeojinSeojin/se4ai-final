"""Estimate campaign response and shopping frequency from similar customers."""

import csv
from pathlib import Path
from statistics import mean, stdev


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
SIGNUP_FEATURES = (
    "INCOME", "KIDHOME", "TEENHOME", "AGE",
    "MARITAL_DIVORCED", "MARITAL_MARRIED", "MARITAL_SINGLE",
    "MARITAL_TOGETHER", "MARITAL_WIDOW",
    "EDUCATION_2N CYCLE", "EDUCATION_BASIC", "EDUCATION_GRADUATION",
    "EDUCATION_MASTER", "EDUCATION_PHD",
)
CHANNELS = {
    "In store": "NUMSTOREPURCHASES",
    "Online": "NUMWEBPURCHASES",
    "By catalog": "NUMCATALOGPURCHASES",
}
NEIGHBORS = 40


def read_customers(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        columns = [
            (index, header.rstrip("+-"), header[0].isupper())
            for index, name in enumerate(next(reader))
            if (header := name.strip()) and not header.endswith("X")
        ]
        customers = []
        for row in reader:
            if not row:
                continue
            customer = {}
            for index, name, numeric in columns:
                value = row[index].strip()
                if value not in {"", "?"}:
                    customer[name] = float(value) if numeric else value
            customers.append(customer)
        return customers


def estimate(customer, history, features, target):
    """Average known outcomes from up to 40 customers with similar profiles."""
    eligible = [row for row in history if target in row]
    if not eligible:
        return None, 0

    scales = {}
    for feature in features:
        values = [row[feature] for row in history if feature in row]
        if len(values) > 1 and isinstance(values[0], float):
            scales[feature] = stdev(values) or 1.0

    def distance(row):
        differences = []
        for feature in features:
            if feature not in customer or feature not in row:
                continue
            left, right = customer[feature], row[feature]
            if isinstance(left, float):
                differences.append(min(abs(left - right) / scales.get(feature, 1.0), 3))
            else:
                differences.append(float(left != right))
        if not differences:
            return float("inf")
        # A row with many missing fields should not win on one close match.
        return (sum(differences) + len(features) - len(differences)) / len(features)

    ranked = sorted(eligible, key=distance)
    nearby = [row for row in ranked[:NEIGHBORS] if distance(row) != float("inf")]
    comparable_count = len(nearby)
    return mean(row[target] for row in (nearby or eligible)), comparable_count


def main():
    customers = read_customers(DATA)
    example, *history = customers
    campaign_features = SIGNUP_FEATURES + (
        "RECENCY", "CUSTOMER_DAYS", "NUMSTOREPURCHASES", "NUMWEBPURCHASES",
        "NUMCATALOGPURCHASES", "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3",
        "ACCEPTEDCMP4", "ACCEPTEDCMP5",
    )

    print("Both examples use the first customer record, held out from the estimates.")
    print()
    print("1. Will this customer say yes if we call about the next campaign?")
    probability, count = estimate(example, history, campaign_features, "RESPONSE")
    if probability is None:
        print("   There are no recorded campaign outcomes to make a prediction.")
    else:
        answer = "Yes" if probability >= 0.5 else "No"
        print(f"   Best guess: {answer}. Estimated chance of saying yes: {probability:.0%}.")
        basis = f"{count} similar customers" if count else "the overall response rate"
        print(f"   Based on {basis}. A yes prediction requires at least a 50% chance.")

    print()
    print("2. How often will a new sign-up shop with us?")
    print("   Using profile details available at sign-up, the expected purchases are:")
    for channel, target in CHANNELS.items():
        purchases, _ = estimate(example, history, SIGNUP_FEATURES, target)
        prediction = f"{purchases:.1f} purchases" if purchases is not None else "no estimate"
        print(f"   {channel}: {prediction}")
    print("   These counts refer to the purchase-history period in the data.")
    print("   The CSV does not specify its length, so weekly or monthly rates are unknown.")


if __name__ == "__main__":
    main()
