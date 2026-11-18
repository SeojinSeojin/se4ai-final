"""Estimate campaign response and purchases from similar customers."""

from heapq import nsmallest
from pathlib import Path

import ezr


NEIGHBORS = 30
SIGNUP_FIELDS = {"INCOME", "AGE", "KIDHOME", "TEENHOME"}
CAMPAIGN_FIELDS = SIGNUP_FIELDS | {
    "RECENCY", "CUSTOMER_DAYS+", "NUMSTOREPURCHASES+",
    "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+",
    "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4",
    "ACCEPTEDCMP5",
}


def closest_customers(names, history, customer, inputs, targets):
    # Give ezr the roles for this particular prediction.
    header = [
        name.rstrip("+-") if name in inputs else name if name in targets else name + "X"
        for name in names
    ]
    target_indices = [names.index(name) for name in targets]
    training = ezr.Tbl([
        header,
        *(row for row in history if all(row[i] != "?" for i in target_indices)),
    ])
    if not training.rows:
        raise ValueError("No historical customers have the required outcomes.")
    return training, target_indices, nsmallest(
        NEIGHBORS, training.rows, key=lambda row: ezr.xdist(training, customer, row)
    )


def predict(names, history, customer, inputs, targets):
    training, target_indices, neighbors = closest_customers(
        names, history, customer, inputs, targets
    )
    profile = ezr.mids(ezr.clone(training, neighbors))
    return [profile[i] for i in target_indices], len(neighbors)


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    customer, *history = source.rows
    demographics = {
        name for name in source.names
        if name.startswith(("MARITAL_", "EDUCATION_"))
    }

    (chance,), count = predict(
        source.names, history, customer, CAMPAIGN_FIELDS | demographics, ("RESPONSE+",)
    )
    answer = "Yes" if chance > 0.5 else "No"
    print("Will this customer say yes to the next campaign?")
    print(f"  Best guess for customer record 1: {answer}.")
    print(f"  {chance:.0%} of the {count} most similar customers accepted the recorded offer.")
    print("  The comparison uses customer details, shopping history and earlier offers.")

    purchases, count = predict(
        source.names, history, customer, SIGNUP_FIELDS | demographics,
        ("NUMSTOREPURCHASES+", "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+"),
    )
    print("\nHow often might a new sign-up shop with us?")
    print("  Using only the sign-up details from the same example customer:")
    for channel, estimate in zip(("In store", "Online", "By catalog"), purchases):
        print(f"  {channel}: about {estimate:.1f} purchases.")
    print(f"  These are averages for {count} similar customers over the dataset's")
    print("  purchase-count period. The CSV does not specify its length.")
    print("\nBoth guesses exclude customer record 1 from the comparison group.")


if __name__ == "__main__":
    main()
