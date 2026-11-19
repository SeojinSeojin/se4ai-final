"""Estimate campaign response and channel purchases from similar customers."""

from heapq import nsmallest
from pathlib import Path
from random import Random
from statistics import mean

import ezr


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
PROFILE = {
    "INCOME", "AGE", "KIDHOME", "TEENHOME",
    "MARITAL_DIVORCED", "MARITAL_MARRIED", "MARITAL_SINGLE",
    "MARITAL_TOGETHER", "MARITAL_WIDOW", "EDUCATION_2N CYCLE",
    "EDUCATION_BASIC", "EDUCATION_GRADUATION", "EDUCATION_MASTER",
    "EDUCATION_PHD",
}
CAMPAIGN = PROFILE | {
    "RECENCY", "CUSTOMER_DAYS+", "MNTTOTAL",
    "NUMSTOREPURCHASES+", "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+",
    "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4",
    "ACCEPTEDCMP5",
}
CHANNELS = {
    "in store": "NUMSTOREPURCHASES+",
    "online": "NUMWEBPURCHASES+",
    "by catalog": "NUMCATALOGPURCHASES+",
}
NEIGHBORS = 25


def predict(header, training, queries, features, targets):
    """Average known outcomes among the nearest customers for each target."""
    feature_indices = [i for i, name in enumerate(header)
                       if not name.endswith("X") and name in features]
    target_indices = [header.index(name) for name in targets]
    # This table defines predictors explicitly, including historical counts
    # for the campaign model, and keeps all target values separate.
    names = [header[i].rstrip("+-") for i in feature_indices]
    inputs = [[row[i] for i in feature_indices] for row in training]
    table = ezr.Tbl([names, *inputs])
    candidates = [
        [(inputs[j], row[i]) for j, row in enumerate(training) if row[i] != "?"]
        for i in target_indices
    ]
    for row in queries:
        query = [row[i] for i in feature_indices]
        # Ranking once lets each outcome use the same distances.
        distances = {id(values): ezr.xdist(table, query, values) for values in inputs}
        yield [
            mean(outcome for _, outcome in nsmallest(
                NEIGHBORS, known, key=lambda pair: distances[id(pair[0])]
            ))
            for known in candidates
        ]


def main():
    header, *rows = ezr.csv(str(DATA))
    Random(42).shuffle(rows)
    cutoff = len(rows) // 5
    examples, training = rows[:cutoff], rows[cutoff:]

    response = "RESPONSE+"
    response_at = header.index(response)
    scores = [p for (p,) in predict(header, training, examples, CAMPAIGN, [response])]
    observed = [(p, row[response_at]) for p, row in zip(scores, examples)
                if row[response_at] != "?"]
    base_rate = mean(row[response_at] for row in training if row[response_at] != "?")
    # Use a high-scoring held-out customer to demonstrate budget prioritization.
    example_at = max(range(len(scores)), key=scores.__getitem__)
    score = scores[example_at]
    answer = "yes" if score >= 0.5 else "no"
    print("Will this customer say yes to the next campaign?")
    print(f"  Example customer {example_at + 1}: {answer} is more likely "
          f"(estimated yes chance {score:.0%}).")
    print(f"  Across our historical training customers, {base_rate:.0%} said yes.")
    print("  For a limited call budget, start with the highest estimated chances.")
    error = mean((p - actual) ** 2 for p, actual in observed)
    baseline = mean((base_rate - actual) ** 2 for _, actual in observed)
    print(f"  On {len(observed)} customers set aside for checking, the average "
          f"squared probability error was {error:.3f}, versus {baseline:.3f} "
          "using the historical rate for everyone (lower is better).")

    forecasts = list(predict(header, training, examples, PROFILE, CHANNELS.values()))
    print("\nHow often will a new sign-up shop with us?")
    print(f"  Treating example customer {example_at + 1} as a new sign-up, "
          "we use only household and demographic details.")
    print("  These are purchase counts over the dataset's reporting period.")
    for j, (channel, target) in enumerate(CHANNELS.items()):
        at = header.index(target)
        error = mean(abs(guess[j] - row[at]) for guess, row in zip(forecasts, examples)
                     if row[at] != "?")
        print(f"  {channel.capitalize()}: about {forecasts[example_at][j]:.1f} "
              f"purchases. In our check, estimates were off by {error:.1f} "
              "purchases on average.")


if __name__ == "__main__":
    main()
