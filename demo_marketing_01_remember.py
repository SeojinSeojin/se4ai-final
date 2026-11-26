"""Print a customer shortlist and actionable segments from the marketing data."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PURCHASES = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
TENURE = "CUSTOMER_DAYS+"
COMPLAINT = "COMPLAIN-"
RESPONSE = "RESPONSE+"
RECENCY = "RECENCY"


def read_moot(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        for record, row in enumerate(csv.DictReader(source), start=1):
            yield record, {
                name: None if value == "?" else float(value) if name[0].isupper() else value
                for name, value in row.items()
                if not name.endswith("X")
            }


def read_customers():
    for record, values in read_moot(DATA):
        channels = [values[name] for name in PURCHASES]
        values["purchases"] = sum(channels) if None not in channels else None
        yield record, values


def percentile_ranks(values):
    ordered = sorted(values)
    return {value: index / max(1, len(ordered) - 1)
            for index, value in enumerate(ordered)}


def print_shortlist(customers):
    eligible = [
        (record, row) for record, row in customers
        if row[COMPLAINT] == 0 and row[TENURE] is not None and row["purchases"] is not None
    ]
    print("Who are our best customers?")
    print("For paid outreach, start with shortlist customers who responded last time.")
    print("They have no recorded complaints. Purchase count and time as a customer")
    print("get equal weight in the ranking, with campaign response breaking ties.")
    print("Purchase counts combine web, catalog and store purchases.")
    print("Record numbers start at 1 for the first customer after the CSV header.")
    if not eligible:
        print("No customers have all the records needed to qualify.")
        return

    tenure_rank = percentile_ranks(row[TENURE] for _, row in eligible)
    purchase_rank = percentile_ranks(row["purchases"] for _, row in eligible)

    def priority(customer):
        record, row = customer
        score = tenure_rank[row[TENURE]] + purchase_rank[row["purchases"]]
        return -score, -(row[RESPONSE] == 1), record

    for record, row in sorted(eligible, key=priority)[:10]:
        response = {1: "yes", 0: "no"}.get(row[RESPONSE], "unknown")
        print(f"  Record {record:>4} | {row['purchases']:>2.0f} purchases | "
              f"{row[TENURE]:.0f} customer days | responded to last campaign? {response}")


ACTIONS = {
    "Frequent and recent": "Prioritize personal outreach and relevant grocery or wine offers.",
    "Frequent but overdue": "Try a targeted win-back offer and measure the response.",
    "Occasional and recent": "Use a low-cost offer to encourage the next purchase.",
    "Occasional and overdue": "Keep paid outreach small and test it before expanding.",
    "Needs service follow-up": "Resolve the complaint before making a sales offer.",
    "Limited purchase history data": "Check customer records before committing paid outreach.",
}


def print_segments(customers):
    purchase_cutoff = median(row["purchases"] for _, row in customers
                             if row["purchases"] is not None)
    recency_cutoff = median(row[RECENCY] for _, row in customers if row[RECENCY] is not None)
    groups = defaultdict(list)
    for _, row in customers:
        if row[COMPLAINT] is not None and row[COMPLAINT] > 0:
            group = "Needs service follow-up"
        elif row["purchases"] is None or row[RECENCY] is None:
            group = "Limited purchase history data"
        else:
            frequency = "Frequent" if row["purchases"] >= purchase_cutoff else "Occasional"
            recency = "and recent" if row[RECENCY] <= recency_cutoff else "but overdue"
            if frequency == "Occasional" and recency == "but overdue":
                recency = "and overdue"
            group = f"{frequency} {recency}"
        groups[group].append(row)

    print("\nWhat types of customers do we have?")
    print(f"Frequent means at least {purchase_cutoff:g} web, catalog and store purchases combined.")
    print(f"Recent means a purchase within {recency_cutoff:g} days at the time of the data.")
    print("Both cutoffs are based on the customer medians. Recorded complaints take priority.")
    for group, action in ACTIONS.items():
        rows = groups[group]
        if not rows:
            continue
        responses = [row[RESPONSE] for row in rows if row[RESPONSE] is not None]
        rate = f"{sum(responses) / len(responses):.0%}" if responses else "unknown"
        print(f"  {group} | {len(rows):,} customers ({len(rows) / len(customers):.1%})"
              f" | last campaign response {rate} ({len(responses):,} known)")
        print(f"    {action}")


def main():
    customers = list(read_customers())
    print_shortlist(customers)
    print_segments(customers)


if __name__ == "__main__":
    main()
