"""Predict campaign acceptance and channel purchases from similar customers."""

from heapq import nsmallest
from pathlib import Path

import ezr
from demo_marketing_01_remember import CHANNELS, FEATURES


SIGNUP_FIELDS = (
    "INCOME", "AGE", "KIDHOME", "TEENHOME",
)
CAMPAIGN_FIELDS = (
    *SIGNUP_FIELDS, "RECENCY", "CUSTOMER_DAYS+", *FEATURES,
    "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4", "ACCEPTEDCMP5",
)
NEIGHBORS = 25


def guess(names, history, customer, inputs, outcomes):
    # Rename selected columns so ezr measures distance only on the inputs.
    positions = [names.index(name) for name in (*inputs, *outcomes)]
    header = [name.rstrip("+-") for name in inputs]
    header.extend(name.rstrip("+-") + "+" for name in outcomes)
    table = ezr.Tbl([header])
    for row in history:
        values = [row[at] for at in positions]
        if all(value != "?" for value in values[len(inputs):]):
            ezr.addRow(table, values)

    query = [customer[at] for at in positions[:len(inputs)]]
    peers = nsmallest(NEIGHBORS, table.rows, key=lambda row: ezr.xdist(table, query, row))
    return ezr.mids(ezr.clone(table, peers)), len(peers)


def main():
    source = ezr.csv(str(Path(__file__).with_name("data") / "Marketing_Analytics.csv"))
    names = next(source)
    example = next(source)
    history = list(source)
    response, count = guess(names, history, example, CAMPAIGN_FIELDS, ("RESPONSE+",))
    rate = response[len(CAMPAIGN_FIELDS)]
    answer = "Yes" if rate > 0.5 else "No"
    print("Will this customer say yes to the next campaign?")
    print(f"  For the customer on CSV line 2, my guess is {answer.lower()}. "
          f"{rate:.0%} of the {count} most similar customers accepted the recorded campaign.")

    signup_fields = (*SIGNUP_FIELDS, *(name for name in names
                                      if name.startswith(("MARITAL_", "EDUCATION_"))))
    channels = tuple(reversed(CHANNELS))
    purchases, count = guess(names, history, example, signup_fields, channels)
    print("\nHow often will a new sign-up shop with us?")
    print("  Using only the sign-up profile from CSV line 2, I expect roughly:")
    labels = dict(zip(CHANNELS, ("online", "by catalog", "in store")))
    for at, channel in enumerate(channels, start=len(signup_fields)):
        print(f"    {purchases[at]:.1f} purchases {labels[channel]}")
    print(f"  These are average purchase counts for {count} similar customers over "
          "the period covered by the purchase records.")


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
