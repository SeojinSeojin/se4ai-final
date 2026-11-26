"""Rank and segment the customers in the retailer's MOOT CSV."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PURCHASE_CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for record, row in enumerate(csv.DictReader(source), start=1):
            values = {
                name: None if value.strip() in ("", "?") else
                float(value) if name[0].isupper() and not name.endswith("X") else value
                for name, value in row.items()
                if not name.endswith("X")
            }
            channel_counts = [values[name] for name in PURCHASE_CHANNELS]
            yield {
                "record": record,
                "purchases": sum(channel_counts) if None not in channel_counts else None,
                "tenure": values["CUSTOMER_DAYS+"],
                "complaints": values["COMPLAIN-"],
                "recency": values["RECENCY"],
                "spend": values["MNTTOTAL"],
                "response": values["RESPONSE+"],
            }


def percentiles(customers, field):
    """Give tied values their shared midpoint in the ranked distribution."""
    counts = defaultdict(int)
    for customer in customers:
        counts[customer[field]] += 1
    result = {}
    below = 0
    for value, count in sorted(counts.items()):
        result[value] = (below + count / 2) / len(customers)
        below += count
    return result


def print_best(customers):
    eligible = [
        customer for customer in customers
        if customer["complaints"] == 0
        and customer["tenure"] is not None
        and customer["purchases"] is not None
    ]
    tenure = percentiles(eligible, "tenure")
    purchases = percentiles(eligible, "purchases")
    ranked = sorted(
        eligible,
        key=lambda customer: (
            -(tenure[customer["tenure"]] + purchases[customer["purchases"]]),
            -customer["purchases"],
            customer["record"],
        ),
    )

    print("\n1. Who are our best customers?")
    print(f"Top {min(10, len(ranked))} of {len(ranked):,} customers with no recorded complaint "
          "and known tenure and purchase counts.")
    print("Rank gives equal weight to how long they've been customers and how often "
          "they've bought. Purchase count breaks ties.")
    print("Purchases combine web, catalog and store orders. Deal purchases are tracked "
          "separately and may overlap.")
    print("Use these records as a retention shortlist. The last response is shown for "
          "context and does not affect the ranking.")
    print("Record numbers count data rows from 1, just below the header. The file has no customer IDs.")
    print(f"\n{'Record':>6}  {'Customer days':>13}  {'Purchases':>9}  {'Last offer response':>19}")
    for customer in ranked[:10]:
        response = {1: "Yes", 0: "No"}.get(customer["response"], "Unknown")
        print(f"{customer['record']:>6}  {customer['tenure']:>13,.0f}  "
              f"{customer['purchases']:>9,.0f}  {response:>19}")


def print_segments(customers):
    print("\n2. What customer types can we plan for?")
    complete = [
        customer for customer in customers
        if all(customer[field] is not None for field in ("purchases", "recency", "spend"))
    ]
    if len(complete) < 2:
        print("Too few records have the purchase, recency and spending data needed for grouping.")
        return

    recent_days = median(customer["recency"] for customer in complete)
    frequent_count = median(customer["purchases"] for customer in complete)
    high_spend = quantiles([customer["spend"] for customer in complete],
                           n=4, method="inclusive")[2]
    actions = {
        "Active big spenders": "Try a small premium wine or grocery mailer.",
        "Active regulars": "Test a replenishment or mix-and-match offer.",
        "Active light shoppers": "Try a low-cost offer to encourage a second or larger shop.",
        "Quiet frequent buyers": "Test a small win-back mailing before committing phone time.",
        "Quiet light shoppers": "Save the phone budget and use low-cost outreach if available.",
    }
    groups = {name: [] for name in actions}
    for customer in complete:
        frequent = customer["purchases"] >= frequent_count
        if customer["recency"] > recent_days:
            name = "Quiet frequent buyers" if frequent else "Quiet light shoppers"
        elif customer["spend"] >= high_spend:
            name = "Active big spenders"
        else:
            name = "Active regulars" if frequent else "Active light shoppers"
        groups[name].append(customer)

    print(f"Active means the last purchase was within {recent_days:g} days. "
          f"Frequent means at least {frequent_count:g} purchases. "
          f"Big spenders are active customers with recorded spend of {high_spend:,.0f} or more "
          "(the overall top-quartile cutoff).")
    print(f"Grouped {len(complete):,} of {len(customers):,} customers using shopping history.")
    for name, group in groups.items():
        if not group:
            continue
        responses = [customer["response"] for customer in group if customer["response"] in (0, 1)]
        response_summary = (
            f"{sum(responses):.0f}/{len(responses):,} ({sum(responses) / len(responses):.1%}) "
            "accepted the last offer"
            if responses else "last-offer response unknown"
        )
        print(f"\n{name} ({len(group):,} customers)")
        print(f"  Median purchases {median(c['purchases'] for c in group):g}, "
              f"median recorded spend {median(c['spend'] for c in group):,.0f}, "
              f"median days since last purchase {median(c['recency'] for c in group):g}.")
        print(f"  {response_summary}. {actions[name]}")
    print("\nUse the past offer results to choose where to test first. "
          "The file does not measure future retention or whether mail or phone caused a purchase.")


def main():
    customers = list(load_customers())
    print(f"Customer marketing review ({len(customers):,} records)")
    print_best(customers)
    print_segments(customers)


if __name__ == "__main__":
    main()
