"""Estimate campaign response and purchase counts from similar customers."""

from itertools import islice
from pathlib import Path
from random import Random
from statistics import mean

import ezr


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
SIGNUP_FIELDS = ("AGE", "INCOME", "KIDHOME", "TEENHOME")
CAMPAIGN_FIELDS = SIGNUP_FIELDS + (
    "RECENCY", "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3",
    "ACCEPTEDCMP4", "ACCEPTEDCMP5",
)
CHANNELS = {
    "In store": "NUMSTOREPURCHASES+",
    "Online": "NUMWEBPURCHASES+",
    "By catalog": "NUMCATALOGPURCHASES+",
}
NEIGHBORS = 25


def estimates(header, training, examples, fields, targets):
    """Predict each outcome using the nearest customers with known outcomes."""
    positions = [header.index(name) for name in (*fields, *targets)]
    feature_count = len(fields)
    table = ezr.Tbl([
        [header[index] for index in positions],
        *([row[index] for index in positions] for row in training),
    ])
    predictions = []
    for example in examples:
        profile = [example[index] for index in positions[:feature_count]]
        ranked = sorted(table.rows, key=lambda row: ezr.xdist(table, profile, row))
        predictions.append([
            mean(
                row[col.at]
                for row in islice(
                    (row for row in ranked if row[col.at] != "?"), NEIGHBORS
                )
            )
            for col in table.y
        ])
    return predictions


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    customers = list(source)
    Random(42).shuffle(customers)
    examples, training = customers[:100], customers[100:]

    response = "RESPONSE+"
    campaign = estimates(header, training, examples, CAMPAIGN_FIELDS, (response,))
    response_index = header.index(response)
    correct = mean(
        (score >= 0.5) == actual
        for (score,), row in zip(campaign, examples)
        if (actual := row[response_index]) != "?"
    )
    no_rate = mean(
        row[response_index] == 0 for row in examples if row[response_index] != "?"
    )
    score = campaign[0][0]
    answer = "yes" if score >= 0.5 else "no"
    print("Will this customer say yes to the next campaign?")
    print(f"Example customer: I'd guess {answer}. "
          f"{score:.0%} of the {NEIGHBORS} most similar customers with a recorded response said yes.")
    print("With a limited calling budget, start with customers with the highest shares.")
    print(f"The yes/no guesses were {correct:.0%} correct on the evaluation sample.")
    print(f"Guessing no for everyone would be {no_rate:.0%} correct on that sample.")

    purchases = estimates(
        header, training, examples, SIGNUP_FIELDS, tuple(CHANNELS.values())
    )
    print("\nHow often will a new sign-up shop with us?")
    print("Example sign-up, using only age, income, and children and teens at home.")
    print("Estimated purchases over the same period as the historical records:")
    for offset, (channel, field) in enumerate(CHANNELS.items()):
        index = header.index(field)
        error = mean(
            abs(prediction[offset] - actual)
            for prediction, row in zip(purchases, examples)
            if (actual := row[index]) != "?"
        )
        print(f"  {channel}: {purchases[0][offset]:.1f} purchases "
              f"(average error on the evaluation sample: {error:.1f}).")

    print(f"Both checks used {len(examples)} customers held out from training.")


if __name__ == "__main__":
    main()
