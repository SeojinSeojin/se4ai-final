"""Rank and segment grocery and wine customers using their recorded behavior."""

from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")


def main():
    customers = ezr.csv(str(DATA))
    positions = {name: i for i, name in enumerate(next(customers))}
    header = ["CsvRowX", "Tenure+", "Purchases+", "Complaint-", "Response+",
              "Spend", "Recency"]

    def records():
        yield header
        for line, row in enumerate(customers, start=2):
            tenure, complaint, response, spend, recency, *channels = (
                row[positions[name]] for name in
                ("CUSTOMER_DAYS+", "COMPLAIN-", "RESPONSE+", "MNTTOTAL",
                 "RECENCY", *CHANNELS)
            )
            # Deal purchases can overlap with the three purchase channels.
            purchases = "?" if "?" in channels else sum(channels)
            yield [line, tenure, purchases, complaint, response, spend, recency]

    table = ezr.Tbl(records())
    line, tenure, purchases, complaint, response, spend, recency = range(7)
    eligible = [
        row for row in table.rows
        if row[complaint] == 0 and "?" not in (row[tenure], row[purchases])
    ]
    print("Who are our best customers?")
    print("Start with customers who have no recorded complaints. Give tenure and")
    print("total purchases equal weight, using past campaign response to break ties.")
    if eligible:
        ranking = ezr.Tbl([["Tenure+", "Purchases+"], *(
            [row[tenure], row[purchases]] for row in eligible
        )])
        top = sorted(
            eligible,
            key=lambda row: (
                ezr.ydist(ranking, [row[tenure], row[purchases]]),
                row[response] != 1,
                row[line],
            ),
        )[:10]
        print(f"First {len(top)} of {len(eligible):,} eligible customers. CSV row 1 is the header.")
        print(f"{'CSV row':>8} {'Days as customer':>17} {'Purchases':>10} {'Responded':>10}")
        for row in top:
            replied = {0: "No", 1: "Yes"}.get(row[response], "Unknown")
            print(f"{row[line]:8} {row[tenure]:17} {row[purchases]:10} {replied:>10}")
    else:
        print("No customers have the complaint, tenure and purchase history needed to rank them.")
    print("Tenure measures time since enrollment. Future retention is unknown.")

    print("\nWhat customer types should we plan for?")
    known = [row for row in table.rows if "?" not in (row[spend], row[recency])]
    if not known:
        print("No customers have both recorded spend and time since last purchase.")
        return
    spend_cut = median(row[spend] for row in known)
    recency_cut = median(row[recency] for row in known)
    print(f"Above-median spend means over {spend_cut:,g} in recorded spend.")
    print(f"A recent shopper last bought within {recency_cut:g} days.")
    groups = {
        (True, True): ("Active high spenders", "Try a premium wine or seasonal offer."),
        (True, False): ("High spenders due back", "Test a win-back postcard or call."),
        (False, True): ("Active value shoppers", "Try a grocery offer with a clear saving."),
        (False, False): ("Less active, lower spend", "Save paid outreach for a small test."),
    }
    for (high, recent), (name, plan) in groups.items():
        rows = [
            row for row in known
            if (row[spend] > spend_cut, row[recency] <= recency_cut) == (high, recent)
        ]
        print(f"\n{name} | {len(rows):,} customers ({len(rows) / len(table.rows):.0%})")
        if rows:
            cols = ezr.clone(table, rows).cols
            replied = cols[response]
            rate = f"{ezr.mid(replied):.0%}" if replied.n else "unknown"
            print(f"  Average spend {ezr.mid(cols[spend]):,.0f}, "
                  f"last purchase {ezr.mid(cols[recency]):.0f} days ago, "
                  f"past campaign response {rate}.")
            print(f"  {plan}")
    if len(known) < len(table.rows):
        print(f"\n{len(table.rows) - len(known):,} customers lack spend or recency data.")


if __name__ == "__main__":
    main()
