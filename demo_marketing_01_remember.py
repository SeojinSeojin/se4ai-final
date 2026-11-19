"""Print a customer shortlist and four behavior-based marketing segments."""

from itertools import chain
from pathlib import Path
from statistics import median

import ezr


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    customers = ezr.Tbl(ezr.csv(str(path)))
    columns = {col.txt: col.at for col in customers.cols.values()}
    channels = [
        columns[f"NUM{channel}PURCHASES+"]
        for channel in ("WEB", "CATALOG", "STORE")
    ]
    tenure = columns["CUSTOMER_DAYS+"]
    complaint = columns["COMPLAIN-"]
    response = columns["RESPONSE+"]
    recency = columns["RECENCY"]
    spend = columns["MNTTOTAL"]

    def eligible_customers():
        for record, row in enumerate(customers.rows, start=1):
            counts = [row[at] for at in channels]
            if row[complaint] == 0 and row[tenure] != "?" and "?" not in counts:
                yield [sum(counts), row[tenure], row[response], record]

    shortlist = ezr.Tbl(chain(
        [["Purchases+", "Tenure+", "Response", "RecordX"]],
        eligible_customers(),
    ))
    ranked = sorted(shortlist.rows, key=lambda row: (
        ezr.ydist(shortlist, row), row[2] != 1, row[3],
    ))

    print("Who are our best customers?")
    print(f"{len(ranked):,} of {len(customers.rows):,} customers have no recorded "
          "complaint and enough purchase and tenure data to rank.")
    print("Here are the first 10 to consider for outreach. Purchase count and "
          "time as a customer get equal weight after scaling. A prior yes "
          "breaks score ties.")
    print("Purchases combine web, catalog and store orders.")
    print("Record | Purchases | Customer for | Last campaign response")
    for purchases, days, replied, record in ranked[:10]:
        reply = {1: "Yes", 0: "No"}.get(replied, "Unknown")
        print(f"{record:>6} | {purchases:>9} | {days:>7,} days | {reply}")
    print("Record numbers start at 1 on the first data row. Match them to your "
          "customer records before contacting anyone.")

    print("\nWhat customer types can we plan for?")
    recent_cut, spend_cut = (
        median(row[at] for row in customers.rows if row[at] != "?")
        for at in (recency, spend)
    )
    print(f"A recent purchase was within {recent_cut:g} days. Higher spend "
          f"means recorded total spending above {spend_cut:,.1f}, the customer median.")

    segments = {
        (True, True): ("Active big spenders", "Try a premium wine or grocery offer."),
        (True, False): ("Active lighter spenders", "Try a basket-building offer."),
        (False, True): ("Lapsed big spenders", "Test a win-back call or mailing."),
        (False, False): ("Lapsed lighter spenders", "Use a low-cost reactivation offer."),
    }
    groups = {key: [] for key in segments}
    unassigned = 0
    for row in customers.rows:
        if "?" in (row[recency], row[spend]):
            unassigned += 1
        else:
            groups[row[recency] <= recent_cut, row[spend] > spend_cut].append(row)

    for key, (name, action) in segments.items():
        rows = groups[key]
        replies = [row[response] for row in rows if row[response] != "?"]
        rate = f"{sum(replies) / len(replies):.1%}" if replies else "unknown"
        print(f"- {name} ({len(rows):,} customers, last campaign response {rate}). {action}")
    if unassigned:
        print(f"{unassigned:,} customers lack spending or recency data.")
    print("Use the response rates to plan a small test before committing the budget.")


if __name__ == "__main__":
    main()
