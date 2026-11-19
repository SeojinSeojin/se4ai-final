"""Estimate campaign response and purchase counts from similar customers."""

from heapq import nsmallest
from itertools import chain
from random import Random
from statistics import mean

import ezr
from demo_marketing_01_remember import CHANNELS, DATA


SIGNUP = ("AGE", "INCOME", "KIDHOME", "TEENHOME")
CAMPAIGN = (*SIGNUP, "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3",
            "ACCEPTEDCMP4", "ACCEPTEDCMP5")
CHANNEL_NAMES = dict(zip(CHANNELS, ("Online", "Catalog", "In store")))
NEIGHBORS = 30


def model(header, rows, features, goals):
    positions = [header.index(name) for name in (*features, *goals)]
    table = ezr.Tbl(chain([list((*features, *goals))], (
        [row[i] for i in positions] for row in rows
    )))

    def predict(customer):
        known = [col for col in table.x if customer[positions[col.at]] != "?"]
        neighbors = table.rows
        if known:
            profile = [customer[i] for i in positions]
            distance_table = ezr.o(x=known)
            # ezr.xdist uses the same training statistics for every customer.
            neighbors = nsmallest(
                NEIGHBORS, table.rows,
                key=lambda row: ezr.xdist(distance_table, profile, row),
            )
        summary = ezr.clone(table, neighbors)
        return [ezr.mid(summary.cols[col.at]) if summary.cols[col.at].n else None
                for col in table.y]

    return predict


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    customers = list(enumerate(source, start=2))
    Random(42).shuffle(customers)
    examples, training = customers[:120], customers[120:]
    rows = [row for _, row in training]

    response = model(header, rows, CAMPAIGN, ("RESPONSE+",))
    response_at = header.index("RESPONSE+")
    results = [(response(row)[0], row[response_at], line)
               for line, row in examples if row[response_at] in (0, 1)]
    results = [result for result in results if result[0] is not None]
    print("Will this customer say yes to the next campaign?")
    print("The estimate uses customer details and responses to earlier campaigns.")
    if results:
        chance, _, line = results[0]
        reply = "Yes" if chance >= 0.5 else "No"
        print(f"  Example customer (CSV row {line}) — {reply}, "
              f"with an estimated {chance:.0%} chance of saying yes.")
        priority = sorted(results, key=lambda result: result[0], reverse=True)
        top = priority[:max(1, len(priority) // 5)]
        print("  For a limited call list, start with the highest estimated chances.")
        print(f"  In the {len(results)} customers held back for testing, "
              f"{mean(actual for _, actual, _ in top):.0%} of the top {len(top)} "
              f"said yes, compared with {mean(actual for _, actual, _ in results):.0%} overall.")
    else:
        print("  There are too few recorded replies to show a test prediction.")

    print("\nHow often will a new sign-up buy from us?")
    print("The estimate uses age, income and the numbers of children and teens at home.")
    print("The counts cover the purchase history recorded in the data.")
    purchases = model(header, rows, SIGNUP, CHANNELS)
    line, signup = examples[0]
    tests = [(purchases(row), row) for _, row in examples]
    print(f"  Example using only sign-up details from CSV row {line}")
    estimates = tests[0][0]
    for index, (channel, estimate) in enumerate(zip(CHANNELS, estimates)):
        at = header.index(channel)
        errors = [abs(guesses[index] - row[at]) for guesses, row in tests
                  if guesses[index] is not None and row[at] != "?"]
        label = CHANNEL_NAMES[channel]
        if estimate is None:
            print(f"  {label}: too few recorded purchases to estimate.")
        else:
            error = f" (off by {mean(errors):.1f} on average in testing)" if errors else ""
            print(f"  {label}: about {estimate:.1f} purchases{error}.")


if __name__ == "__main__":
    main()
