"""Compare customer groups with their nearest observed customer profiles."""

from itertools import chain
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
PROFILE = ("INCOME", "AGE", "KIDHOME", "TEENHOME", "CUSTOMER_DAYS+")
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")


def category(row, columns, prefix):
    flags = [(name.removeprefix(prefix), row[at])
             for name, at in columns.items() if name.startswith(prefix)]
    if any(value == "?" for _, value in flags):
        return "?"
    return next((name for name, value in flags if value == 1), "OTHER")


def discount_share(row, columns):
    deals = row[columns["NUMDEALSPURCHASES+"]]
    purchases = [row[columns[name]] for name in CHANNELS]
    if deals == "?" or "?" in purchases:
        return None
    total = sum(purchases)
    if total > 0 and 0 <= deals <= total:
        return deals / total
    return None


def closest_pairs(table, targets, comparisons):
    pairs = []
    for target in targets:
        distance, match = min(
            ((ezr.xdist(table, table.rows[target], table.rows[other]), other)
             for other in comparisons),
            key=lambda candidate: candidate[0],
        )
        pairs.append((distance, target, match))
    return pairs


def report(table, rows, targets, comparisons, describe, outcome_gap, unit):
    print(f"Matched {len(targets):,} customers against {len(comparisons):,} possible peers.")
    if not targets or not comparisons:
        print("There are too few eligible customers to make this comparison.")
        return
    pairs = closest_pairs(table, targets, comparisons)
    distance, target, match = min(pairs)
    print(f"Closest profile difference scores {100 * distance:.1f} out of 100. "
          "Lower scores mean more similar customers.")
    print(f"  Customer: {describe(rows[target])}")
    print(f"  Peer:     {describe(rows[match])}")
    gaps = [outcome_gap(i, j) for _, i, j in pairs]
    print(f"Across nearest-peer pairs, the smallest gap was {min(gaps):.3g} {unit} "
          f"and the typical gap was {median(gaps):.3g} {unit}.")


def main():
    source = ezr.csv(str(DATA))
    columns = {name: at for at, name in enumerate(next(source))}
    rows = list(source)

    # Use profile fields only so the match is independent of what defines the groups.
    profiles = ezr.Tbl(chain(
        [[name.rstrip("+") for name in PROFILE] + ["marital status", "education"]],
        ([row[columns[name]] for name in PROFILE] + [
            category(row, columns, "MARITAL_"),
            category(row, columns, "EDUCATION_"),
        ] for row in rows),
    ))
    recency = columns["RECENCY"]
    response = columns["RESPONSE+"]
    print("Peers are the closest customers by income, age, children and teens at home, "
          "time as a customer, marital status, and education. A peer can be reused.")

    print("\n1. Customers who haven't bought in over two months")
    print("Over two months means more than 60 days. Peers bought within 60 days "
          "and responded to the recorded campaign.")
    lapsed = [i for i, row in enumerate(rows)
              if row[recency] != "?" and row[recency] > 60]
    responders = [i for i, row in enumerate(rows)
                  if row[recency] != "?" and row[recency] <= 60 and row[response] == 1]

    def describe_recency(row):
        status = {0: "did not respond", 1: "responded"}.get(row[response], "response unknown")
        return f"last bought {row[recency]} days ago, {status}."

    report(
        profiles, rows, lapsed, responders, describe_recency,
        lambda i, j: rows[i][recency] - rows[j][recency],
        "days since the last purchase",
    )

    print("\n2. Customers who buy mostly on discount")
    print("Discount share is deal purchases divided by all web, catalog, and store purchases. "
          "Peers made more than half of their purchases without a recorded deal. "
          "Even splits and missing or inconsistent counts are excluded.")
    shares = [discount_share(row, columns) for row in rows]
    mostly_deals = [i for i, share in enumerate(shares) if share is not None and share > 0.5]
    mostly_full = [i for i, share in enumerate(shares) if share is not None and share < 0.5]

    # Use the same row indices for profiles and the outcome being described.
    report(
        profiles, shares, mostly_deals, mostly_full,
        lambda share: f"{share:.1%} of purchases were on a recorded deal.",
        lambda i, j: 100 * (shares[i] - shares[j]),
        "percentage points in the share of purchases on a deal",
    )


if __name__ == "__main__":
    main()
