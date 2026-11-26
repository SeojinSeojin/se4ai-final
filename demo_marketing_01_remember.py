"""Summarize customer purchase activity and historical campaign response."""

import csv
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ("web", "catalog", "store")


@dataclass
class Customer:
    record: int
    tenure: float | None
    recency: float | None
    complaints: float | None
    response: float | None
    channel_counts: tuple[float | None, ...]

    @property
    def purchases(self):
        if None in self.channel_counts:
            return None
        return sum(self.channel_counts)


def read_customers(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        columns = [
            (index, name.rstrip("+-"), name[0].isupper())
            for index, name in enumerate(next(reader))
            if name and not name.endswith("X")
        ]
        for record, row in enumerate(reader, start=1):
            if not row:
                continue
            values = {}
            for index, name, numeric in columns:
                value = row[index].strip()
                values[name] = None if value == "?" else float(value) if numeric else value
            yield Customer(
                record,
                values["CUSTOMER_DAYS"],
                values["RECENCY"],
                values["COMPLAIN"],
                values["RESPONSE"],
                tuple(values[f"NUM{channel.upper()}PURCHASES"] for channel in CHANNELS),
            )


def percentile(value, ordered):
    # Give identical values the same percentile, halfway through their tied ranks.
    return (bisect_left(ordered, value) + bisect_right(ordered, value)) / (2 * len(ordered))


def print_shortlist(customers):
    eligible = [
        customer for customer in customers
        if customer.complaints == 0 and customer.tenure is not None
        and customer.purchases is not None
    ]
    print("1. Who are our best customers?")
    print("Among customers with zero recorded complaints, tenure and purchase count")
    print("carry equal weight in the ranking. A more recent purchase breaks ties.")
    print("Record numbers count data rows from 1, excluding the header. The file has no customer IDs.")
    if not eligible:
        print("No customers have enough data to qualify.")
        return

    tenures = sorted(customer.tenure for customer in eligible)
    counts = sorted(customer.purchases for customer in eligible)

    def ranking(customer):
        score = (percentile(customer.tenure, tenures) + percentile(customer.purchases, counts)) / 2
        days_ago = customer.recency if customer.recency is not None else float("inf")
        return -score, days_ago, customer.record

    print(f"Top {min(10, len(eligible))} of {len(eligible):,} qualifying customers")
    print(f'{"Record":>6} {"Tenure (days)":>14} {"Purchases":>10} {"Days since buy":>15} {"Responded":>10}')
    for customer in sorted(eligible, key=ranking)[:10]:
        recency = "unknown" if customer.recency is None else f"{customer.recency:g}"
        response = {0: "no", 1: "yes"}.get(customer.response, "unknown")
        print(f"{customer.record:>6} {customer.tenure:>14g} {customer.purchases:>10g} "
              f"{recency:>15} {response:>10}")


def print_segments(customers):
    print("\n2. What customer types can we plan for?")
    complete = [
        customer for customer in customers
        if customer.recency is not None and customer.purchases is not None
    ]
    if not complete:
        print("No customers have both purchase count and days since last purchase.")
        return

    purchase_cutoff = median(customer.purchases for customer in complete)
    recency_cutoff = median(customer.recency for customer in complete)
    print(f"Frequent means {purchase_cutoff:g}+ recorded purchases. Recent means a purchase")
    print(f"within {recency_cutoff:g} days. Both cutoffs are based on the customer medians.")
    print("Purchases total web, catalog and store transactions.")
    plans = {
        (True, True): ("Active regulars", "Test a limited mail offer for a repeat purchase."),
        (True, False): ("Lapsed regulars", "Test a small win-back campaign."),
        (False, True): ("Occasional active shoppers", "Try a low-cost offer for their next shop."),
        (False, False): ("Quiet occasional shoppers", "Give this group lowest priority for paid outreach."),
    }
    groups = {key: [] for key in plans}
    for customer in complete:
        key = customer.purchases >= purchase_cutoff, customer.recency <= recency_cutoff
        groups[key].append(customer)

    for key, (name, plan) in plans.items():
        group = groups[key]
        print(f"\n{name} — {len(group):,} customers ({len(group) / len(customers):.1%} of all customers)")
        if not group:
            continue
        responses = [customer.response for customer in group if customer.response in (0, 1)]
        response_label = f"{sum(responses) / len(responses):.1%} of {len(responses):,} known" if responses else "unknown"
        totals = tuple(map(sum, zip(*(customer.channel_counts for customer in group))))
        leading_channels = ", ".join(channel for channel, total in zip(CHANNELS, totals)
                                     if total == max(totals)) if any(totals) else "none"
        print(f"  Median purchases {median(customer.purchases for customer in group):g} | "
              f"Median days since last buy {median(customer.recency for customer in group):g}")
        print(f"  Most-used purchase channel — {leading_channels} | Past campaign response — {response_label}")
        print(f"  {plan}")

    missing = len(customers) - len(complete)
    if missing:
        print(f"\n{missing:,} customers are unclassified because purchase count or recency is missing.")
    print("\nPast response reflects the recorded campaign. Compare a small mail or phone test")
    print("with a no-contact group before committing the budget.")


if __name__ == "__main__":
    customers = list(read_customers(DATA))
    print(f"Customer marketing review — {len(customers):,} records\n")
    print_shortlist(customers)
    print_segments(customers)
