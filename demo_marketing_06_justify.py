"""Show how purchase history can support a limited contact list."""

from itertools import chain
from pathlib import Path
from random import Random
from statistics import mean

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PROFILE = {
    "RECENCY": "days since last purchase",
    "MNTWINES": "past wine spending",
    "OTHER_SPENDING": "past spending on fruit, meat, fish and sweets",
}
OTHER_PRODUCTS = ("MNTFRUITS", "MNTMEATPRODUCTS", "MNTFISHPRODUCTS",
                  "MNTSWEETPRODUCTS")
PURCHASES = (
    "NUMDEALSPURCHASES+", "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+",
    "NUMSTOREPURCHASES+",
)
NEIGHBORS = 15


def load_customers():
    source = ezr.csv(str(DATA))
    header = next(source)
    columns = {name: at for at, name in enumerate(header)}
    names = [*PROFILE, *PURCHASES, "RESPONSE+", "CUSTOMER_DAYS+", "COMPLAIN-"]
    customers = []
    for record, row in enumerate(source, start=1):
        other = [row[columns[name]] for name in OTHER_PRODUCTS]
        spending = "?" if "?" in other else sum(other)
        values = [spending if name == "OTHER_SPENDING" else row[columns[name]]
                  for name in names]
        customers.append((record, values))
    return names, customers


def average_known(neighbors, column):
    values = [row[column.at] for _, row in neighbors if row[column.at] != "?"]
    return mean(values) if values else None


def profile(row):
    return ", ".join(
        f"{label} {'unknown' if value == '?' else format(value, ',g')}"
        for label, value in zip(PROFILE.values(), row)
    )


def main():
    names, customers = load_customers()
    Random(42).shuffle(customers)
    split = len(customers) * 3 // 4
    history, candidates = customers[:split], customers[split:]
    tbl = ezr.Tbl(chain([names], (row for _, row in history)))
    columns = {col.txt: col for col in tbl.y}
    response = columns["RESPONSE+"]
    tenure = columns["CUSTOMER_DAYS+"]
    complaints = columns["COMPLAIN-"]
    purchases = [columns[name] for name in PURCHASES]
    baseline = average_known(history, response)

    def score(customer):
        record, row = customer
        neighbors = sorted(history, key=lambda other: ezr.xdist(tbl, row, other[1]))[:NEIGHBORS]
        rate = average_known(neighbors, response)
        days = average_known(neighbors, tenure)
        complaint_rate = average_known(neighbors, complaints)
        counts = [average_known(neighbors, col) for col in purchases]
        # Deal purchases may overlap channel counts. Average the four scaled
        # indicators instead of presenting their sum as a transaction count.
        buying = mean(ezr.norm(col, col.mu if count is None else count)
                      for col, count in zip(purchases, counts))
        staying = ezr.norm(tenure, tenure.mu if days is None else days)
        points = (50 * (baseline if rate is None else rate) + 30 * buying
                  + 15 * staying + 5 * (1 - (complaints.mu if complaint_rate is None
                                             else complaint_rate)))
        return points, record, neighbors, rate, days, counts

    ranked = sorted(map(score, candidates), key=lambda item: (-item[0], item[1]))
    budget = max(1, len(ranked) // 10)
    cutoff = ranked[budget - 1][0]
    rows = dict(candidates)
    print("Sam's mail and phone shortlist")
    print(f"Example budget: contact {budget} of {len(candidates)} customers (about 10%).")
    print(f"Overall, {baseline:.0%} of the {len(history):,} comparison customers responded.")
    print("We match customers on days since last purchase, wine spending and")
    print("spending on fruit, meat, fish and sweets. We look at the 15 closest matches.")
    print("The score gives up to 50 points for response, 30 for purchasing,")
    print("15 for time as a customer and 5 for few complaints.")
    print("Time as a customer stands in for retention. These historical records")
    print("do not establish future retention or the effect of contacting someone.")
    print("Record numbers count data rows from 1, after the header.")

    print("\nWho to skip, and why")
    for points, record, neighbors, rate, days, counts in ranked[budget:][-3:][::-1]:
        known = [row[response.at] for _, row in neighbors if row[response.at] != "?"]
        print(f"  Record {record} — {points:.1f} points vs. {cutoff:.1f} needed for the shortlist.")
        if rate is None:
            print("    Response was unknown for all 15 matches.")
        else:
            print(f"    {sum(known):g} of {len(known)} similar customers responded ({rate:.0%}).")
        shopping = ", ".join(
            f"{count:.1f} {channel}" for count, channel in
            zip(counts[1:], ("online", "catalog", "in-store")) if count is not None
        )
        if shopping:
            print(f"    Similar customers averaged {shopping} purchases.")
        if days is not None:
            print(f"    They had been customers for {days:,.0f} days on average.")

    print("\nWho to contact, and how similar customers responded")
    for points, record, neighbors, rate, _, _ in ranked[:min(3, budget)]:
        print(f"  Record {record} — {points:.1f} points")
        print(f"    {profile(rows[record])}")
        known = [row[response.at] for _, row in neighbors if row[response.at] != "?"]
        if rate is not None:
            print(f"    {sum(known):g} of {len(known)} matches with known outcomes responded ({rate:.0%}).")
        for similar, row in neighbors[:3]:
            outcome = {0: "did not respond", 1: "responded", "?": "response unknown"}
            print(f"    Match {similar} — {outcome[row[response.at]]}. {profile(row)}")


if __name__ == "__main__":
    main()
