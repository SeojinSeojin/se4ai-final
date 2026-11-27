"""Print a customer shortlist and practical segments for Sam."""

import csv
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from statistics import mean, median


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
CHANNELS = ("Web", "Catalog", "Store")
PLAYBOOK = {
    "Occasional shoppers": "Reserve paid outreach for proven responders.",
    "Web regulars": "Lead with online offers and save the phone budget.",
    "Catalog regulars": "Test a small targeted mailing.",
    "Store regulars": "Lead with an offer they can redeem in store.",
    "Multi-channel regulars": "Offer the same deal online and in store.",
    "Incomplete purchase records": "Check purchase history before choosing a channel.",
}


def read_moot(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            yield {
                name.rstrip("+-"): (
                    None if value in ("?", "", None) else
                    float(value) if name[0].isupper() else value
                )
                for name, value in row.items()
                if not name.endswith("X")
            }


def read_customers():
    for record, values in enumerate(read_moot(DATA), start=1):
        channels = [values[f"NUM{channel.upper()}PURCHASES"] for channel in CHANNELS]
        values.update(
            record=record,
            channels=channels,
            purchases=sum(channels) if None not in channels else None,
        )
        yield values


def percentile(value, ordered):
    """Use the midpoint of tied ranks."""
    return (bisect_left(ordered, value) + bisect_right(ordered, value)) / (2 * len(ordered))


def print_shortlist(customers):
    goals = ("CUSTOMER_DAYS", "purchases")
    eligible = [
        row for row in customers
        if row["COMPLAIN"] == 0 and all(row[goal] is not None for goal in goals)
    ]
    print("Who are our best customers?")
    print("Start with these 10 customers for a small outreach test.")
    print("All have zero recorded complaints. Tenure and purchase count count equally")
    print("in the ranking. A past campaign response breaks ties.")
    print("Record numbers count data rows from 1, excluding the CSV header.")
    counts = [sorted(row[goal] for row in eligible) for goal in goals]

    def rank(row):
        score = mean(percentile(row[goal], ordered) for goal, ordered in zip(goals, counts))
        return score, row["RESPONSE"] == 1

    for row in sorted(eligible, key=rank, reverse=True)[:10]:
        response = {1: "yes", 0: "no"}.get(row["RESPONSE"], "unknown")
        print(f"  Record {row['record']:>4} | {row['CUSTOMER_DAYS']:.0f} days as a customer"
              f" | {row['purchases']:.0f} purchases | past campaign response: {response}")


def print_segments(customers):
    cutoff = median(row["purchases"] for row in customers if row["purchases"] is not None)
    segments = defaultdict(list)
    for row in customers:
        if row["purchases"] is None:
            segment = "Incomplete purchase records"
        elif row["purchases"] <= cutoff:
            segment = "Occasional shoppers"
        else:
            leaders = [channel for channel, count in zip(CHANNELS, row["channels"])
                       if count == max(row["channels"])]
            segment = f"{leaders[0]} regulars" if len(leaders) == 1 else "Multi-channel regulars"
        segments[segment].append(row)

    print(f"\nWhat customer types should we plan for? ({len(customers):,} customers)")
    print(f"Occasional shoppers made {cutoff:g} purchases or fewer, the customer median.")
    print("The remaining shoppers are grouped by where they bought most often.")
    for segment, action in PLAYBOOK.items():
        rows = segments[segment]
        if not rows:
            continue
        responses = [row["RESPONSE"] for row in rows if row["RESPONSE"] is not None]
        rate = f"{mean(responses):.1%}" if responses else "unknown"
        print(f"  {segment} | {len(rows):,} customers | past response rate: {rate}")
        print(f"    {action}")


if __name__ == "__main__":
    customers = list(read_customers())
    print_shortlist(customers)
    print_segments(customers)
