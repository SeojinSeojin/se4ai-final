"""Estimate campaign response and channel purchases from similar customers."""

from heapq import nsmallest
from itertools import chain
from pathlib import Path
from random import Random
from statistics import mean

import ezr


SIGNUP = ("INCOME", "KIDHOME", "TEENHOME", "AGE")
HISTORY = ("RECENCY", "MNTTOTAL", "CUSTOMER_DAYS+",
           "NUMSTOREPURCHASES+", "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+")
CHANNELS = ("in store", "online", "by catalog")
NEIGHBORS = 25


def neighbor_matches(names, train, test, features, target):
    """Yield each test record and its closest reference records with known outcomes."""
    feature_indices = [names.index(name) for name in features]
    target_index = names.index(target)
    reference = [(tuple(row[i] for i in feature_indices), record, row)
                 for record, row in train if row[target_index] != "?"]
    # Use the selected fields as inputs, even if MOOT marks them as goals.
    table = ezr.Tbl(chain(
        [[name.rstrip("+-") for name in features]],
        (inputs for inputs, _, _ in reference),
    ))
    for record, row in test:
        inputs = tuple(row[i] for i in feature_indices)
        neighbors = nsmallest(
            NEIGHBORS, reference,
            key=lambda match: ezr.xdist(table, inputs, match[0]),
        )
        yield record, row, [(number, past) for _, number, past in neighbors]


def predictions(names, train, test, features, target):
    """Yield record number, observed outcome, and average neighbor outcome."""
    target_index = names.index(target)
    for record, row, neighbors in neighbor_matches(names, train, test, features, target):
        yield record, row[target_index], mean(past[target_index] for _, past in neighbors)


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.csv(str(path))
    names = next(source)
    records = list(enumerate(source, start=1))
    Random(42).shuffle(records)
    split = len(records) // 5
    test, train = records[:split], records[split:]
    print(f"These estimates use up to {NEIGHBORS} similar past customers. "
          f"We checked them on {len(test):,} separate customer records.")

    response = list(predictions(names, train, test, SIGNUP + HISTORY, "RESPONSE+"))
    record, _, score = response[0]
    print("\nWill this customer say yes to the next campaign?")
    print(f"Example customer (data record {record}) has an estimated "
          f"{score:.0%} chance of saying yes, based on the last recorded campaign.")
    print(f"Our guess is {'yes' if score >= .5 else 'no'} using a 50% cutoff. "
          "For a limited call budget, start with the highest estimates.")
    known = [(actual, estimate) for _, actual, estimate in response if actual != "?"]
    priority = nsmallest(max(1, len(known) // 5), known, key=lambda pair: -pair[1])
    print(f"In the check, {mean(actual for actual, _ in priority):.0%} of the "
          f"{len(priority)} highest-scoring customers said yes, compared with "
          f"{mean(actual for actual, _ in known):.0%} overall.")

    print("\nHow often will a new sign-up shop with us?")
    print(f"Treating data record {record} as a new sign-up, we used only age, "
          "income, and the number of children and teens at home.")
    print("These are purchase counts over the period covered by the historical "
          "counts. The file does not specify its length.")
    for channel, target in zip(CHANNELS, HISTORY[3:]):
        results = list(predictions(names, train, test, SIGNUP, target))
        error = mean(abs(actual - estimate) for _, actual, estimate in results
                     if actual != "?")
        print(f"- {results[0][2]:.1f} purchases {channel}. "
              f"In the check, estimates were off by {error:.1f} purchases on average.")


if __name__ == "__main__":
    main()
