"""Estimate campaign response and channel purchases from similar customers."""

from heapq import nsmallest
from itertools import chain

import ezr


DATA = "data/Marketing_Analytics.csv"
PROFILE = ("INCOME", "AGE", "KIDHOME", "TEENHOME")
CHANNELS = (
    ("In store", "NUMSTOREPURCHASES+"),
    ("Online", "NUMWEBPURCHASES+"),
    ("By catalog", "NUMCATALOGPURCHASES+"),
)
NEIGHBORS = 50


def nearest(table, query):
    """Find similar rows using the available comparison fields."""
    fields = [col for col in table.x if query[col.at] != "?" and col.n]
    if not fields:
        return []
    comparison = ezr.o(x=fields)
    return nsmallest(NEIGHBORS, table.rows, key=lambda row: ezr.xdist(comparison, query, row))


def estimate(header, history, customer, inputs, targets):
    positions = [header.index(name) for name in (*inputs, *targets)]
    names = [name.rstrip("+-") for name in inputs]
    names.extend(name.rstrip("+-") + "+" for name in targets)

    def project(row):
        return [row[i] for i in positions]

    table = ezr.Tbl(chain([names], map(project, history)))
    neighbors = nearest(table, project(customer)) or table.rows
    return [
        ezr.mid(col) if col.n else None
        for col in ezr.clone(table, neighbors).y
    ]


def main():
    source = ezr.csv(DATA)
    header = next(source)
    customer = next(source)
    history = list(source)
    channels = tuple(column for _, column in CHANNELS)
    response, = estimate(
        header, history, customer, (*PROFILE, "RECENCY", *channels), ("RESPONSE+",)
    )
    counts = estimate(header, history, customer, PROFILE, channels)

    print("Should we call this customer about the next campaign?")
    print("Example customer from CSV line 2, held out of the comparison group.")
    if response is None:
        print("No estimate is available because similar customers have no recorded outcomes.")
    else:
        verdict = "Likely to say yes" if response > 0.5 else "Unlikely to say yes"
        print(f"{verdict}. {response:.0%} of similar customers responded in the historical data.")
        print("If calls are limited, start with customers who have the highest estimated response rates.")
    print("This estimate assumes the recorded shopping history was available before the campaign.")

    print("\nHow often might a new sign-up shop with us?")
    print("This example uses only the same customer's age, income and children at home.")
    print("Estimated purchases over the period covered by the recorded purchase counts")
    for (label, _), count in zip(CHANNELS, counts):
        result = "No estimate available" if count is None else f"{count:.1f} purchases"
        print(f"  {label}: {result}")
    print("Both estimates use up to 50 similar customers when profile or shopping details are available.")


if __name__ == "__main__":
    main()
