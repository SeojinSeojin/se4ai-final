"""Summarize customer priorities and segments for a retailer's contact budget."""

import csv
from pathlib import Path
from statistics import mean, median

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PURCHASE_CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")


def load_moot(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        for record, row in enumerate(csv.DictReader(source), start=1):
            values = {
                name: float(value) if name[0].isupper() else value
                for name, value in row.items()
                if not name.endswith("X") and value not in ("?", "", None)
            }
            yield record, values


def load_customers():
    for record, values in load_moot(DATA):
        if all(channel in values for channel in PURCHASE_CHANNELS):
            # Deal purchases can overlap with channel purchases.
            values["orders"] = sum(values[channel] for channel in PURCHASE_CHANNELS)
        yield record, values


def print_shortlist(customers):
    eligible = [
        (record, row) for record, row in customers
        if row.get("COMPLAIN-") == 0 and "orders" in row and "CUSTOMER_DAYS+" in row
    ]
    print("Who are our best customers?")
    if not eligible:
        print("No customers have recorded tenure, purchase counts and zero complaints.")
        return

    def scale(column):
        numbers = [row[column] for _, row in eligible]
        low, high = min(numbers), max(numbers)
        return low, high - low or 1

    tenure_min, tenure_span = scale("CUSTOMER_DAYS+")
    orders_min, orders_span = scale("orders")

    def priority(customer):
        _, row = customer
        tenure = (row["CUSTOMER_DAYS+"] - tenure_min) / tenure_span
        orders = (row["orders"] - orders_min) / orders_span
        return tenure + orders, row.get("RESPONSE+", -1), -row.get("RECENCY", float("inf"))

    print(f"{len(eligible):,} of {len(customers):,} records qualify with zero recorded complaints")
    print("and known tenure and purchase counts. The top 10 are a starting list for outreach.")
    print("Tenure and purchase count carry equal weight after scaling to the same range.")
    print("Past campaign response and then a more recent purchase break ties.")
    print("Record numbers count customer rows from 1, below the CSV header.")
    print(f"{'Record':>6}  {'Tenure (days)':>13}  {'Purchases':>9}  {'Past response':>13}")
    for record, row in sorted(eligible, key=priority, reverse=True)[:10]:
        response = {0: "No", 1: "Yes"}.get(row.get("RESPONSE+"), "Unknown")
        print(f"{record:>6}  {row['CUSTOMER_DAYS+']:>13.0f}  {row['orders']:>9.0f}  {response:>13}")


def print_segments(customers):
    print("\nWhat customer types should we plan for?")
    known = [row for _, row in customers if "MNTTOTAL" in row and "RECENCY" in row]
    if not known:
        print("No customers have both spending and last-purchase data.")
        return

    spend_cutoff = median(row["MNTTOTAL"] for row in known)
    recency_cutoff = median(row["RECENCY"] for row in known)
    segments = {
        (True, True): ("Active big spenders", "Test a premium wine or grocery offer by mail."),
        (True, False): ("Lapsed big spenders", "Test win-back calls with past responders first."),
        (False, True): ("Active lower spenders", "Test a low-cost basket-building offer."),
        (False, False): ("Quiet lower spenders", "Give paid mail and calls lowest priority."),
    }
    print(f"Customers split at {spend_cutoff:,.0f} in recorded spending (at or above counts")
    print(f"as higher) and {recency_cutoff:g} days since last purchase (at or below counts as active).")
    for (higher_spend, active), (name, plan) in segments.items():
        group = [
            row for row in known
            if (row["MNTTOTAL"] >= spend_cutoff) == higher_spend
            and (row["RECENCY"] <= recency_cutoff) == active
        ]
        responses = [row["RESPONSE+"] for row in group if "RESPONSE+" in row]
        response = f"{mean(responses):.0%} past campaign response" if responses else "response unknown"
        print(f"- {name} ({len(group):,} customers, {response}). {plan}")
    if len(known) < len(customers):
        print(f"{len(customers) - len(known):,} customers lack spending or recency data.")

    print("Compare a small outreach test with customers you leave uncontacted to measure")
    print("whether mail or calls lead to extra purchases and repeat shopping.")


def main():
    customers = list(load_customers())
    print_shortlist(customers)
    print_segments(customers)


if __name__ == "__main__":
    main()
