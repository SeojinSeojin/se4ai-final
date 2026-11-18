"""Rank retailer customers and describe four groups for campaign planning."""

from pathlib import Path
from statistics import median

import ezr


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    fields = (
        "CUSTOMER_DAYS+", "RECENCY", "COMPLAIN-", "RESPONSE+",
        "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+",
    )
    columns = [source.names.index(name) for name in fields]

    customers = []
    for record, row in enumerate(source.rows, start=1):
        values = [row[column] for column in columns]
        if "?" in values:
            continue
        days, recency, complaint, response, *channels = values
        # Deal purchases can overlap with purchases counted by channel.
        customers.append([record, days, sum(channels), recency, complaint,
                          response])

    if not customers:
        print("No customer records have all the information needed for ranking or grouping.")
        return

    table = ezr.Tbl([
        ["RecordX", "Tenure+", "Purchases+", "Recency-", "Complaint",
         "Response+"],
        *customers,
    ])
    print("Who are our best customers?")
    print("Start with these 10 records for limited mail or phone outreach.")
    print("Each has no recorded complaint. The ranking gives equal weight to longer")
    print("tenure, more purchases, a more recent purchase, and past offer response.")
    print("Record numbers count customer rows from 1, excluding the CSV header.")
    print(f"{'Record':>6} {'Tenure (days)':>14} {'Purchases':>10} "
          f"{'Days since buy':>15} {'Past response':>14}")
    eligible = [row for row in customers if row[4] == 0]
    for record, days, purchases, recency, _, response in sorted(
        eligible, key=lambda row: ezr.ydist(table, row)
    )[:10]:
        print(f"{record:>6} {days:>14} {purchases:>10} {recency:>15} "
              f"{'Yes' if response else 'No':>14}")

    order_cutoff = median(row[2] for row in customers)
    recency_cutoff = median(row[3] for row in customers)
    print("\nFour customer groups Sam can plan for")
    print(f"Frequent buyers made more than {order_cutoff:g} purchases. Recent buyers")
    print(f"last bought within {recency_cutoff:g} days. Both cutoffs are dataset medians.")
    groups = {
        (True, True): ("Active regulars", "Send a loyalty offer or a wine preview."),
        (True, False): ("Lapsed regulars", "Test a win-back call with a tailored offer."),
        (False, True): ("Occasional shoppers", "Test a grocery offer for their next visit."),
        (False, False): ("Quiet shoppers", "Use a low-cost mailing before spending on calls."),
    }
    members = {key: [] for key in groups}
    for row in customers:
        members[row[2] > order_cutoff, row[3] <= recency_cutoff].append(row)
    for key, (name, action) in groups.items():
        rows = members[key]
        if not rows:
            print(f"\n{name} (0 customers)")
            continue
        profile = ezr.mids(ezr.clone(table, rows))
        print(f"\n{name} ({len(rows):,} customers, {len(rows) / len(customers):.0%})")
        print(f"  Averaged {profile[2]:.1f} purchases and {profile[3]:.0f} days since "
              f"last purchase. {profile[5]:.1%} responded to the past offer.")
        print(f"  {action}")

    skipped = len(source.rows) - len(customers)
    if skipped:
        print(f"\nSkipped {skipped:,} records with missing information.")


if __name__ == "__main__":
    main()
