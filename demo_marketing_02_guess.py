"""Predict campaign response and channel purchases from similar customers."""

from heapq import nsmallest
from pathlib import Path
from random import Random
from statistics import mean

import ezr


SIGNUP_FIELDS = ("AGE", "INCOME", "KIDHOME", "TEENHOME")
CAMPAIGN_FIELDS = SIGNUP_FIELDS + (
    "RECENCY", "CUSTOMER_DAYS+", "MNTTOTAL",
    "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+",
    "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4",
    "ACCEPTEDCMP5",
)
CHANNELS = {
    "In store": "NUMSTOREPURCHASES+",
    "Online": "NUMWEBPURCHASES+",
    "By catalog": "NUMCATALOGPURCHASES+",
}
NEIGHBORS = 25


def predict(names, training, queries, features, targets):
    """Use ezr's mixed-type distance and average each known target nearby."""
    feature_indices = [names.index(name) for name in features]
    target_indices = [names.index(name) for name in targets]

    def profile(row):
        return [row[index] for index in feature_indices]

    # Some MOOT goals are useful inputs for a different prediction task.
    # Strip goal suffixes only on the explicitly selected input columns.
    profiles = ezr.Tbl([
        [name.rstrip("+-") for name in features],
        *(profile(row) for row in training),
    ])
    labeled = list(zip(profiles.rows, training))
    for query in queries:
        observed = profile(query)
        neighbors = nsmallest(
            NEIGHBORS, labeled,
            key=lambda pair: ezr.xdist(profiles, observed, pair[0]),
        )
        estimates = []
        for index in target_indices:
            values = [row[index] for _, row in neighbors if row[index] != "?"]
            if not values:
                values = [row[index] for row in training if row[index] != "?"]
            estimates.append(mean(values))
        yield estimates


def main():
    source = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    records = ezr.csv(str(source))
    names = next(records)
    rows = list(records)
    Random(42).shuffle(rows)
    split = len(rows) // 5
    test, training = rows[:split], rows[split:]

    response_index = names.index("RESPONSE+")
    campaign_test = [row for row in test if row[response_index] in (0, 1)]
    scores = predict(names, training, campaign_test, CAMPAIGN_FIELDS, ("RESPONSE+",))
    # Break score ties in the reproducibly shuffled order.
    ranked = sorted(
        ((estimate[0], row[response_index])
         for estimate, row in zip(scores, campaign_test)),
        key=lambda result: result[0],
        reverse=True,
    )
    budget = max(1, len(ranked) // 5)
    chance, _ = ranked[0]
    guess = "yes" if chance >= 0.5 else "no"
    print("Will this customer say yes to the next campaign?")
    print(f"Example customer, ranked first for a call: {guess} "
          f"(estimated {chance:.0%} chance of saying yes).")
    print("If the budget covers one in five customers, call the highest scores first.")
    print(f"In the test group, {mean(actual for _, actual in ranked[:budget]):.0%} "
          f"of those {budget} customers said yes, versus "
          f"{mean(actual for _, actual in ranked):.0%} of all {len(ranked)} customers.")
    print("This measures who tends to say yes. The effect of making a call is unknown.")

    targets = tuple(CHANNELS.values())
    signup_predictions = list(predict(names, training, test, SIGNUP_FIELDS, targets))
    example = test[0]
    age, income, kids, teens = (example[names.index(name)] for name in SIGNUP_FIELDS)
    print("\nHow often will a new sign-up shop with us?")
    print(f"Example sign-up: age {age}, income {income}, "
          f"children at home {kids}, teens at home {teens}.")
    for offset, (channel, name) in enumerate(CHANNELS.items()):
        estimate = signup_predictions[0][offset]
        index = names.index(name)
        error = mean(
            abs(prediction[offset] - row[index])
            for row, prediction in zip(test, signup_predictions)
            if row[index] != "?"
        )
        print(f"  {channel}: about {estimate:.1f} purchases "
              f"(average test error: {error:.1f} purchases).")
    print("Estimates use age, income and household size at sign-up.")
    print("Counts are for the same period as the purchase history in the file. "
          "The file does not specify the length of that period.")


if __name__ == "__main__":
    main()
