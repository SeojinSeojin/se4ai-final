"""Print a customer shortlist and four campaign groups for Sam."""

from pathlib import Path
from statistics import median

import ezr


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.csv(str(path))
    columns = {name: index for index, name in enumerate(next(source))}
    channels = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
    customers = []
    for record, row in enumerate(source, start=1):
        web, catalog, store = (row[columns[name]] for name in channels)
        purchases = "?" if "?" in (web, catalog, store) else web + catalog + store
        customers.append([
            record, row[columns["CUSTOMER_DAYS+"]], purchases,
            row[columns["COMPLAIN-"]], row[columns["RECENCY"]],
            row[columns["RESPONSE+"]],
        ])

    print("Who are our best customers?")
    print("These customers have no recorded complaint. The ranking gives equal")
    print("weight to time as a customer and number of web, catalog and store purchases.")
    eligible = [row for row in customers if row[3] == 0 and "?" not in row[1:3]]
    goals = ezr.Tbl([["RecordX", "Tenure+", "Purchases+", "Complaint-",
                      "RecencyX", "ResponseX"], *eligible])
    shortlist = sorted(goals.rows, key=lambda row: ezr.ydist(goals, row))[:10]
    print("Record   Customer days   Purchases   Days since last buy   Campaign response")
    response_label = {0: "No", 1: "Yes", "?": "Unknown"}
    for record, days, purchases, _, recency, response in shortlist:
        print(f"{record:>6} {days:>15} {purchases:>11} {recency:>21}"
              f"   {response_label[response]}")
    print("Record numbers count data records from 1, after the CSV header.")
    print(f"Showing {len(shortlist)} of {len(eligible):,} eligible customers.")

    print("\nFour customer types for campaign planning")
    purchase_cut = median(row[2] for row in customers if row[2] != "?")
    recency_cut = median(row[4] for row in customers if row[4] != "?")
    print(f"Frequent means more than {purchase_cut:g} purchases. Recent means a")
    print(f"purchase within {recency_cut:g} days. Both cutoffs are customer medians.")
    profiles = {
        (True, True): ("Active regulars", "Test a frequent-shopper offer."),
        (True, False): ("Lapsed regulars", "Test a win-back call with a small sample."),
        (False, True): ("Recent light shoppers", "Test a second-purchase offer."),
        (False, False): ("Quiet light shoppers", "Give this group low priority for paid outreach."),
    }
    groups = {key: [] for key in profiles}
    unknown = 0
    for row in customers:
        purchases, recency = row[2], row[4]
        if "?" in (purchases, recency):
            unknown += 1
        else:
            groups[purchases > purchase_cut, recency <= recency_cut].append(row)

    for key, (name, action) in profiles.items():
        group = groups[key]
        responses = [row[5] for row in group if row[5] != "?"]
        rate = f"{sum(responses) / len(responses):.1%}" if responses else "unavailable"
        print(f"- {name} ({len(group):,}, {len(group) / len(customers):.1%} of customers). "
              f"Past campaign response was {rate}. {action}")
    if unknown:
        print(f"{unknown:,} customers lack purchase or recency data and remain unclassified.")
    print("The response rates describe the recorded campaign. Use a small test before")
    print("committing the mail and phone budget.")


if __name__ == "__main__":
    main()
