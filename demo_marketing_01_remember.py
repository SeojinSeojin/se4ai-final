"""Customer shortlist and shopping segments for the marketing team."""

from collections import Counter
from itertools import chain
from pathlib import Path
from statistics import median

import ezr


CHANNELS = ("Web", "Catalog", "Store")
CHANNEL_COLUMNS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
PLAYBOOK = {
    "Frequent web shoppers": "Feature online ordering in any mailed offer.",
    "Frequent catalog shoppers": "Test a printed wine or grocery selection.",
    "Frequent store shoppers": "Test an in-store offer with a clear reason to visit.",
    "Frequent multichannel shoppers": "Use an offer redeemable online or in store.",
    "Recent light shoppers": "Test a second-shop incentive.",
    "Less-recent light shoppers": "Try a small win-back test before spending more.",
    "Unclassified": "Check the missing purchase or recency records before targeting.",
}


def mean_text(values):
    known = [value for value in values if value != "?"]
    return f"{sum(known) / len(known):,.1f}" if known else "n/a"


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    source = ezr.csv(str(path))
    header = next(source)
    table = ezr.Tbl(chain([header], source))
    columns = {col.txt: col.at for col in table.cols.values()}
    number = len(table.rows)
    records = list(enumerate(table.rows, start=1))

    def value(row, name):
        return row[columns[name]]

    def channels(row):
        return tuple(value(row, name) for name in CHANNEL_COLUMNS)

    def purchases(row):
        counts = channels(row)
        return None if "?" in counts else sum(counts)

    # Use the three channel counts. Deal purchases may overlap those counts.
    purchase_col = ezr.Num("Purchases+")
    for _, row in records:
        total = purchases(row)
        ezr.add(purchase_col, "?" if total is None else total)

    loyalty = table.cols[columns["CUSTOMER_DAYS+"]]

    def priority(record):
        _, row = record
        response = value(row, "RESPONSE+")
        score = ezr.dist(
            [1 - ezr.norm(loyalty, value(row, "CUSTOMER_DAYS+")),
             1 - ezr.norm(purchase_col, purchases(row))],
            2,
        )
        return score, response != 1

    eligible = [
        record for record in records
        if value(record[1], "COMPLAIN-") == 0
        and value(record[1], "CUSTOMER_DAYS+") != "?"
        and purchases(record[1]) is not None
    ]
    unique_profiles = {}
    for record in eligible:
        unique_profiles.setdefault(tuple(record[1]), record)
    shortlist = sorted(unique_profiles.values(), key=priority)[:10]
    complaints = Counter(value(row, "COMPLAIN-") for _, row in records)
    print(f"BEST CUSTOMERS | {number:,} customer records")
    print(f"{complaints[0]:,} had no recorded complaint, {complaints[1]:,} had one flagged, "
          f"and {complaints['?']:,} had unknown complaint status.")
    print("The first 10 to review for outreach balance longer tenure and more purchases")
    print("equally on comparable scales. A recorded campaign response breaks score ties.")
    print("Purchases add web, catalog and store counts. Tenure is a proxy for loyalty.")
    print("Record numbers start at 1 after the CSV header. The file has no customer IDs.")
    print("The shortlist shows each identical profile once. Match records to your")
    print("customer list before contacting anyone. Segment counts include all records.")
    print(f"{'Rank':>4} {'Record':>7} {'Tenure days':>12} {'Purchases':>10} "
          f"{'Total spend':>12} {'Responded':>10}")
    for rank, (record_id, row) in enumerate(shortlist, start=1):
        spend = value(row, "MNTTOTAL")
        spend_text = "n/a" if spend == "?" else f"{spend:,}"
        response = {0: "No", 1: "Yes"}.get(value(row, "RESPONSE+"), "Unknown")
        print(f"{rank:>4} {record_id:>7} {value(row, 'CUSTOMER_DAYS+'):>12,} "
              f"{purchases(row):>10,} {spend_text:>12} {response:>10}")

    purchase_cutoff = median(
        total for _, row in records if (total := purchases(row)) is not None
    )
    recency_cutoff = median(
        days for _, row in records if (days := value(row, "RECENCY")) != "?"
    )

    def segment(row):
        total = purchases(row)
        if total is None:
            return "Unclassified"
        if total <= purchase_cutoff:
            days = value(row, "RECENCY")
            if days == "?":
                return "Unclassified"
            return ("Recent light shoppers" if days <= recency_cutoff
                    else "Less-recent light shoppers")
        counts = channels(row)
        leaders = [
            channel for channel, count in zip(CHANNELS, counts) if count == max(counts)
        ]
        if len(leaders) == 1:
            return f"Frequent {leaders[0].lower()} shoppers"
        return "Frequent multichannel shoppers"

    groups = {name: [] for name in PLAYBOOK}
    for _, row in records:
        groups[segment(row)].append(row)

    print("\nCUSTOMER TYPES")
    print(f"Light shoppers made {purchase_cutoff:g} purchases or fewer. Recent means "
          f"within {recency_cutoff:g} days of the last purchase at the time of the data.")
    print("Frequent shoppers are grouped by their most-used purchase channel,")
    print("with ties grouped as multichannel.")
    response_rates = {}
    for name, rows in groups.items():
        if not rows:
            continue
        responses = Counter(value(row, "RESPONSE+") for row in rows)
        known = responses[0] + responses[1]
        rate = "n/a"
        if known:
            response_rates[name] = responses[1] / known
            rate = f"{response_rates[name]:.1%} ({responses[1]:,}/{known:,})"
        spend = mean_text(value(row, "MNTTOTAL") for row in rows)
        orders = mean_text(total for row in rows if (total := purchases(row)) is not None)
        print(f"\n{name} | {len(rows):,} customers ({len(rows) / number:.1%})")
        print(f"  Average purchases {orders} | Average spend {spend} | Past response {rate}")
        print(f"  {PLAYBOOK[name]}")

    best_response = max(response_rates, key=response_rates.get, default=None)
    if best_response:
        print(f"\nStart a small campaign test with {best_response.lower()}, who had the")
        print("highest past response rate. Use the shortlist for loyalty-focused outreach.")
    print("Purchase channels describe where people shop.")
    print("The data does not measure mail versus phone results or future retention.")


if __name__ == "__main__":
    main()
