"""Estimate campaign response and shopping frequency from similar customers."""

from itertools import chain, islice
from pathlib import Path
from random import Random
from statistics import mean

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PROFILE = ("AGE", "INCOME", "KIDHOME", "TEENHOME")
CAMPAIGN_INPUTS = PROFILE + (
    "RECENCY", "CUSTOMER_DAYS+", "MNTTOTAL", "ACCEPTEDCMPOVERALL",
)
RESPONSE = ("RESPONSE+",)
SHOPPING = ("NUMSTOREPURCHASES+", "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+")
NEIGHBORS = 35


def predict(header, training, examples, inputs, outcomes):
    """Average the recorded outcomes of the closest training customers."""
    positions = [header.index(name) for name in inputs + outcomes]
    # Tenure is marked as a goal in the CSV. Here it is an input for
    # existing customers, so remove its goal suffix in the model table.
    names = [name.rstrip("+-") for name in inputs] + list(outcomes)
    rows = ([row[i] for i in positions] for row in training)
    table = ezr.Tbl(chain([names], rows))

    def scaled(row):
        return tuple(
            ezr.norm(col, row[col.at]) if row[col.at] != "?" else "?"
            for col in table.x
        )

    def distance(left, right):
        return sum(
            1 if a == "?" or b == "?" else (a - b) ** 2
            for a, b in zip(left, right)
        )

    # Both models use only numeric inputs. Squared distance preserves the
    # neighbor ordering of ezr's root-mean-square distance.
    profiles = [(scaled(row), row[len(inputs):]) for row in table.rows]
    predictions = []
    for example in examples:
        profile = scaled([example[i] for i in positions[:len(inputs)]])
        ranked = sorted(profiles, key=lambda pair: distance(profile, pair[0]))
        estimates = []
        for at in range(len(outcomes)):
            nearest = islice(
                (values[at] for _, values in ranked if values[at] != "?"),
                NEIGHBORS,
            )
            estimates.append(mean(nearest))
        predictions.append(estimates)
    return predictions


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    customers = list(source)
    Random(42).shuffle(customers)
    split = len(customers) // 5
    test, training = customers[:split], customers[split:]
    scores = predict(header, training, test, CAMPAIGN_INPUTS, RESPONSE)
    counts = predict(header, training, test, PROFILE, SHOPPING)

    response_at = header.index(RESPONSE[0])
    observed = [
        (score, row[response_at])
        for (score,), row in zip(scores, test)
        if row[response_at] != "?"
    ]
    campaign_example = max(range(len(test)), key=lambda i: scores[i][0])
    chance = scores[campaign_example][0]
    decision = "Yes" if chance >= 0.5 else "No"
    flagged = [actual for score, actual in observed if score >= 0.5]

    print("Will this customer say yes to the next campaign?")
    print(f"  Example call candidate (highest estimated chance in the test group) — {decision}.")
    candidate = test[campaign_example]
    recency = candidate[header.index("RECENCY")]
    accepted = candidate[header.index("ACCEPTEDCMPOVERALL")]
    print(f"  Days since last purchase {recency}. Past campaigns accepted {accepted}.")
    print(f"  {chance:.0%} of their {NEIGHBORS} most similar past customers said yes.")
    print("  For a limited call list, start with the highest estimated chances.")
    print(f"  In the test group, {mean(actual for _, actual in observed):.0%} said yes overall.")
    if flagged:
        print(f"  Of the {len(flagged)} customers guessed to say yes, {mean(flagged):.0%} did.")
    print("  The yes/no guess uses a 50% cutoff.")

    print("\nHow often might a new sign-up shop with us?")
    example = test[0]
    age, income, kids, teens = (example[header.index(name)] for name in PROFILE)
    income = "unknown" if income == "?" else f"{income:,}"
    print(f"  Example sign-up — age {age}, income {income}, children at home {kids}, teens at home {teens}.")
    print("  Expected purchases over the period covered by the historical records.")
    for i, (channel, outcome) in enumerate(zip(("In store", "Online", "By catalog"), SHOPPING)):
        at = header.index(outcome)
        error = mean(
            abs(prediction[i] - row[at])
            for row, prediction in zip(test, counts)
            if row[at] != "?"
        )
        print(f"  {channel:10}  {counts[0][i]:.1f} purchases (average test error {error:.1f}).")
    print("  The data gives no time unit for these purchase counts.")


if __name__ == "__main__":
    main()
