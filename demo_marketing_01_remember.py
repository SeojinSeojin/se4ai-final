"""Print a customer shortlist and four segments for Sam's campaigns."""

from statistics import median

import ezr


def purchases(*counts):
    return "?" if "?" in counts else sum(counts)


def profile(rows):
    group = ezr.Tbl([HEADER, *rows])
    count, tenure, complaints, recency, response = (
        ezr.mid(group.cols[i]) if group.cols[i].n else float("nan")
        for i in range(5)
    )
    return (
        f"{len(rows):,} customers | {count:.1f} purchases on average | "
        f"{recency:.0f} days since last purchase on average | "
        f"{tenure:.0f} days as customers on average | "
        f"{complaints:.1%} with a recorded complaint | "
        f"{response:.1%} responded to the last campaign"
    )


HEADER = ["Purchases+", "Tenure+", "Complaint-", "Recency", "Response", "RecordX"]


def main():
    source = ezr.csv("data/Marketing_Analytics.csv")
    columns = {name: i for i, name in enumerate(next(source))}
    channels = [columns[f"NUM{channel}PURCHASES+"] for channel in ("WEB", "CATALOG", "STORE")]
    table = ezr.Tbl([HEADER])
    for record, row in enumerate(source, start=2):
        ezr.addRow(table, [
            purchases(*(row[i] for i in channels)),
            row[columns["CUSTOMER_DAYS+"]],
            row[columns["COMPLAIN-"]],
            row[columns["RECENCY"]],
            row[columns["RESPONSE+"]],
            record,
        ])

    eligible = [row for row in table.rows if row[2] == 0 and "?" not in row[:2]]
    best = sorted(eligible, key=lambda row: ezr.ydist(table, row))[:10]

    print("1. Who are our best customers?")
    print("Start with these 10 customers. Each has zero recorded complaints. "
          "The ranking balances purchase count and days as a customer equally.")
    print("Purchase count adds web, catalog and store purchases. "
          "Use the CSV line to look up each record because the file has no customer ID.")
    print(f"{'CSV line':>8}  {'Purchases':>9}  {'Days as customer':>16}  Last campaign")
    for count, tenure, _, _, response, record in best:
        outcome = {0: "No response", 1: "Responded"}.get(response, "Unknown")
        print(f"{record:>8}  {count:>9}  {tenure:>16}  {outcome}")

    frequent = median(row[0] for row in table.rows if row[0] != "?")
    recent = median(row[3] for row in table.rows if row[3] != "?")
    segments = {
        (True, True): ("Active regulars", "Mail a seasonal offer. Give the top-ranked customers first priority."),
        (True, False): ("Lapsed regulars", "Try a small win-back mailing and reserve calls for your best past buyers."),
        (False, True): ("Recent occasional shoppers", "Mail a next-purchase offer to a small test group."),
        (False, False): ("Lapsed occasional shoppers", "Save the phone budget and test only a small mailing."),
    }
    groups = {key: [] for key in segments}
    unknown = []
    for row in table.rows:
        if "?" in (row[0], row[3]):
            unknown.append(row)
        else:
            groups[row[0] >= frequent, row[3] <= recent].append(row)

    print("\n2. Four customer types to plan for")
    print(f"Regulars made at least {frequent:g} purchases. Recent shoppers last bought "
          f"within {recent:g} days. Both cutoffs are customer medians.")
    for key, (name, plan) in segments.items():
        print(f"\n{name}")
        print(f"  {profile(groups[key])}" if groups[key] else "  No customers")
        print(f"  {plan}")
    if unknown:
        print(f"\n{len(unknown):,} customers lack a purchase count or last purchase date.")
    print("\nCampaign response rates describe the last campaign. "
          "Use a small test to measure response to a new offer.")


if __name__ == "__main__":
    main()
