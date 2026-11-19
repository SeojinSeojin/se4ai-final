"""Estimate campaign response and channel purchases from comparable customers."""

from heapq import nsmallest
from itertools import chain

import ezr
from demo_marketing_01_remember import CHANNELS, DATA


NEIGHBORS = 25
SIGNUP = ("AGE", "INCOME", "KIDHOME", "TEENHOME")
CAMPAIGN = (*SIGNUP, "RECENCY", "MNTTOTAL", "MNTWINES", "CUSTOMER_DAYS",
            "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4",
            "ACCEPTEDCMP5")


def nearest(names, history, customer, features, outcomes):
    """Return the fitted table and nearest rows with their history positions."""
    columns = {name.rstrip("+-"): at for at, name in enumerate(names)}
    inputs = [columns[name] for name in features if customer[columns[name]] != "?"]
    targets = [names.index(name) for name in outcomes]
    indices = inputs + targets

    # Customer days is a goal in the source, but known before a campaign call.
    header = [names[at].rstrip("+-") for at in inputs] + list(outcomes) + ["PositionX"]
    training = ezr.Tbl(chain([header], (
        [*(row[at] for at in indices), position]
        for position, row in enumerate(history)
        if all(row[at] != "?" for at in targets)
    )))
    query = [customer[at] for at in inputs] + ["?"] * len(targets)
    nearby = nsmallest(NEIGHBORS, training.rows,
                       key=lambda row: ezr.xdist(training, query, row))
    return training, nearby


def estimate(names, history, customer, features, outcomes):
    """Average known outcomes from the nearest customers on the given features."""
    training, nearby = nearest(names, history, customer, features, outcomes)
    averages = ezr.mids(ezr.clone(training, nearby))
    return [averages[col.at] for col in training.y], len(nearby)


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    customer = next(source)
    history = list(source)

    (rate,), count = estimate(names, history, customer, CAMPAIGN, ("RESPONSE+",))
    answer = "Yes" if rate >= 0.5 else "No"
    print("Will this customer say yes to the next campaign?")
    print(f"  CSV line 2: {answer} is more likely" if rate != 0.5
          else "  CSV line 2: Yes and no are equally likely")
    print(f"  {rate:.0%} of {count} similar customers said yes to the recorded campaign.")
    print("  This is a rough estimate for the next campaign.")

    (online, catalog, store), count = estimate(names, history, customer, SIGNUP, CHANNELS)
    print("\nHow often will a new sign-up shop with us?")
    print("  Example: a new sign-up with the age, income and household profile on CSV line 2.")
    print(f"  Average purchases for {count} similar customers over the period covered by the data:")
    print(f"    In store: {store:.1f}   Online: {online:.1f}   By catalog: {catalog:.1f}")
    print("  The file does not specify the purchase counting period.")


if __name__ == "__main__":
    main()
