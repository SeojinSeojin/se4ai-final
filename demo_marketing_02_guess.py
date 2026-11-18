"""Estimate campaign response and channel purchases from similar customers."""

from itertools import islice
from pathlib import Path
from random import Random
from statistics import mean

import ezr


SIGNUP_FIELDS = {"INCOME", "AGE", "KIDHOME", "TEENHOME"}
SIGNUP_PREFIXES = ("MARITAL_", "EDUCATION_")
CAMPAIGN_HISTORY = {
    "RECENCY", "CUSTOMER_DAYS+", "MNTTOTAL", "COMPLAIN-",
    "NUMSTOREPURCHASES+", "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+",
    "NUMDEALSPURCHASES+", "NUMWEBVISITSMONTH+", "ACCEPTEDCMPOVERALL",
}
RESPONSE = ("RESPONSE+",)
CHANNELS = ("NUMSTOREPURCHASES+", "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+")
NEIGHBORS = 25


def signup_field(name):
    return name in SIGNUP_FIELDS or name.startswith(SIGNUP_PREFIXES)


def fit(training, inputs, targets):
    # Project the table so ezr computes distances only from available inputs.
    header = training[0]
    positions = [header.index(name) for name in (*inputs, *targets)]
    names = [name.rstrip("+-") for name in inputs] + list(targets)
    rows = [[row[index] for index in positions] for row in training[1:]]
    table = ezr.Tbl([names, *rows])

    def predict(row):
        query = [row[index] for index in positions[:len(inputs)]]
        ranked = sorted(table.rows, key=lambda other: ezr.xdist(table, query, other))
        return [
            mean(islice((other[col.at] for other in ranked if other[col.at] != "?"),
                        NEIGHBORS))
            for col in table.y
        ]

    return predict


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    source = ezr.csv(str(path))
    header, rows = next(source), list(source)
    Random(42).shuffle(rows)
    test, train = rows[:100], [header, *rows[100:]]
    signup = [name for name in header if signup_field(name) and not name.endswith("X")]
    campaign = [*signup, *(name for name in header if name in CAMPAIGN_HISTORY)]

    predict_response = fit(train, campaign, RESPONSE)
    predict_channels = fit(train, signup, CHANNELS)
    response_index = header.index(RESPONSE[0])
    channel_indices = [header.index(name) for name in CHANNELS]

    example = test[0]
    (probability,) = predict_response(example)
    counts = predict_channels(example)
    guess = "yes" if probability > 0.5 else "no"

    print("Example customer from the records, held out during training")
    print(f"Age {example[header.index('AGE')]}, reported income "
          f"{ezr.say(example[header.index('INCOME')])}")
    print()
    print("Would they say yes to the next campaign?")
    print(f"  Best guess is {guess}. About {probability:.0%} of up to {NEIGHBORS} similar "
          "customers accepted the campaign recorded in the data.")
    print("  For a limited call budget, rank customers by estimated chance of saying yes.")
    print()
    print("How often would they shop if they were a new sign-up?")
    print("  Using profile details available at sign-up, the estimated averages are")
    for label, count in zip(("In store", "Online", "By catalog"), counts):
        print(f"    {label:<10} {count:.1f} purchases")
    print("  These counts use the period covered by the data, whose length is unspecified.")

    channel_errors = [[], [], []]
    response_errors = []
    for row in test:
        if row[response_index] != "?":
            (estimate,) = predict_response(row)
            response_errors.append((estimate - row[response_index]) ** 2)
        for errors, index, estimate in zip(channel_errors, channel_indices,
                                           predict_channels(row)):
            if row[index] != "?":
                errors.append(abs(estimate - row[index]))
    print()
    print(f"Checked on {len(test)} customers held out during training.")
    print(f"  Campaign probability score (Brier, lower is better) "
          f"{mean(response_errors):.3f}")
    print("  Average purchase-count error")
    for label, errors in zip(("In store", "Online", "By catalog"), channel_errors):
        print(f"    {label:<10} {mean(errors):.1f} purchases")


if __name__ == "__main__":
    main()
