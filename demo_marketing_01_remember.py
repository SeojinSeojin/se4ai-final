"""Print a customer contact shortlist and four marketing segments."""

import csv
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, quantiles


DATA = Path(__file__).parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")


def read_moot(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        for raw in csv.DictReader(source):
            yield {
                name: None if value == "?" else float(value) if name[0].isupper() else value
                for name, value in raw.items()
                if not name.endswith("X")
            }


def read_customers():
    for record, row in enumerate(read_moot(DATA), start=1):
        counts = [row[channel] for channel in CHANNELS]
        row["purchases"] = sum(counts) if None not in counts else None
        row["record"] = record
        yield row


def print_shortlist(customers):
    print("Who are our best customers?")
    goals = ("purchases", "CUSTOMER_DAYS+", "RECENCY")
    eligible = [
        row for row in customers
        if row["COMPLAIN-"] == 0 and all(row[key] is not None for key in goals)
    ]
    if not eligible:
        print("No customers have zero recorded complaints and all three ranking measures.")
        return

    reference = {key: sorted(row[key] for row in eligible) for key in goals}

    def score(row):
        ranks = {}
        for key, values in reference.items():
            value = row[key]
            ranks[key] = (bisect_left(values, value) + bisect_right(values, value)) / 2
        return ranks["purchases"] + ranks["CUSTOMER_DAYS+"] - ranks["RECENCY"]

    print("Start with these customers. Each has zero recorded complaints.")
    print("The ranking gives equal weight to buying often, longer tenure, and buying recently.")
    print("Record is the 1-based data row, excluding the header. The file has no customer ID.")
    print(f"{'Record':>6}  {'Purchases':>9}  {'Tenure (days)':>13}  {'Days since buy':>14}")
    for row in sorted(eligible, key=score, reverse=True)[:10]:
        print(f"{row['record']:>6}  {row['purchases']:>9.0f}  "
              f"{row['CUSTOMER_DAYS+']:>13.0f}  {row['RECENCY']:>14.0f}")


def print_segments(customers):
    print("\nWhat customer types should we plan for?")
    complete = [
        row for row in customers
        if row["purchases"] is not None and row["RECENCY"] is not None
    ]
    if len(complete) < 2:
        print("There are too few records with purchase counts and recency to form segments.")
        return

    recent_cutoff = median(row["RECENCY"] for row in complete)
    frequent_cutoff = quantiles([row["purchases"] for row in complete], method="inclusive")[2]
    print(f"Recent means {recent_cutoff:g} days or less since the last purchase (the median).")
    print(f"Frequent means {frequent_cutoff:g} or more recorded purchases (the upper quartile).")

    segments = defaultdict(list)
    for row in complete:
        key = (row["RECENCY"] <= recent_cutoff, row["purchases"] >= frequent_cutoff)
        segments[key].append(row)

    plans = {
        (True, True): ("Active regulars", "Prioritize for loyalty mail and personal offers."),
        (False, True): ("Lapsed regulars", "Test a targeted win-back call."),
        (True, False): ("Occasional shoppers", "Test a low-cost offer for their next shop."),
        (False, False): ("Quiet shoppers", "Reserve paid outreach for a small test."),
    }
    for key, (name, plan) in plans.items():
        group = segments[key]
        if not group:
            continue
        responses = [row["RESPONSE+"] for row in group if row["RESPONSE+"] is not None]
        response = f"{mean(responses):.1%} responded to the recorded campaign" if responses else (
            "campaign response unavailable"
        )
        print(f"- {name} ({len(group):,} customers, {response}). {plan}")

    unassigned = len(customers) - len(complete)
    if unassigned:
        print(f"{unassigned:,} customers lack purchase counts or recency and are unassigned.")


if __name__ == "__main__":
    customers = list(read_customers())
    print_shortlist(customers)
    print_segments(customers)
