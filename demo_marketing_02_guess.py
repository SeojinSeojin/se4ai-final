"""Estimate campaign response and purchases from similar customers."""

from heapq import nsmallest
from pathlib import Path
from random import Random
from statistics import mean

import ezr


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
NEIGHBORS = 25
PROFILE = (
    "AGE", "INCOME", "KIDHOME", "TEENHOME",
    "MARITAL_DIVORCED", "MARITAL_MARRIED", "MARITAL_SINGLE",
    "MARITAL_TOGETHER", "MARITAL_WIDOW", "EDUCATION_2N CYCLE",
    "EDUCATION_BASIC", "EDUCATION_GRADUATION", "EDUCATION_MASTER",
    "EDUCATION_PHD",
)
CAMPAIGN_HISTORY = (
    "RECENCY", "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3",
    "ACCEPTEDCMP4", "ACCEPTEDCMP5",
)
CHANNELS = (
    ("in store", "NUMSTOREPURCHASES+"),
    ("online", "NUMWEBPURCHASES+"),
    ("by catalog", "NUMCATALOGPURCHASES+"),
)


def estimate(training, customer):
    """Return the mean known outcome for each target among nearby customers."""
    nearby = nsmallest(
        NEIGHBORS, training.rows,
        key=lambda row: ezr.xdist(training, customer, row),
    )
    predictions = []
    for target in training.y:
        known = [row[target.at] for row in nearby if row[target.at] != "?"]
        predictions.append(mean(known) if known else ezr.mid(target))
    return predictions


def score_examples(header, train, test, features, targets):
    names = features + targets
    positions = [header.index(name) for name in names]

    def project(row):
        return [row[i] for i in positions]

    training = ezr.Tbl([names, *(project(row) for row in train)])
    examples = []
    for row in test:
        projected = project(row)
        actual = projected[len(features):]
        if any(value != "?" for value in actual):
            customer = projected[:len(features)] + ["?"] * len(targets)
            examples.append((estimate(training, customer), actual))
    return training, examples


def main():
    rows = ezr.csv(DATA)
    header = next(rows)
    customers = list(rows)
    Random(42).shuffle(customers)
    split = len(customers) // 5
    test, train = customers[:split], customers[split:]

    campaign, examples = score_examples(
        header, train, test, PROFILE + CAMPAIGN_HISTORY, ("RESPONSE+",),
    )
    print("Will this customer say yes to the next campaign?")
    probability = examples[0][0][0]
    decision = "Yes" if probability >= 0.5 else "No"
    print(f"  Example customer: {decision} at a 50% cutoff. "
          f"{probability:.0%} of similar customers said yes.")
    print(f"  Across the training customers, {ezr.mid(campaign.y[0]):.0%} said yes.")
    predicted_yes = [actual[0] for guess, actual in examples if guess[0] >= 0.5]
    actual_yes = sum(actual[0] for _, actual in examples)
    hits = sum(predicted_yes)
    print(f"  On {len(examples)} customers held out for testing, "
          f"{hits} of {len(predicted_yes)} predicted yeses were right. "
          f"The model found {hits} of the {actual_yes} customers who said yes.")

    _, examples = score_examples(
        header, train, test, PROFILE, tuple(target for _, target in CHANNELS),
    )
    print("\nHow often will a new sign-up shop with us?")
    print("  Using profile details alone, here are the expected purchase counts")
    print("  for an example sign-up over the period covered by the dataset.")
    for i, (label, _) in enumerate(CHANNELS):
        error = mean(abs(guess[i] - actual[i]) for guess, actual in examples
                     if actual[i] != "?")
        print(f"  {label.capitalize()}: {examples[0][0][i]:.1f} purchases "
              f"(average test error: {error:.1f} purchases).")


if __name__ == "__main__":
    main()
