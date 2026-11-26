"""Summarize customer priorities and segments for a mail and phone campaign."""

import csv
from pathlib import Path
from statistics import mean, median


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")


def number(row, column):
    value = row[column].strip()
    return None if value in {"", "?"} else int(value)


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        for row in reader:
            counts = [number(row, column) for column in CHANNELS]
            purchases = None if None in counts else sum(counts)
            yield (
                reader.line_num,
                number(row, "CUSTOMER_DAYS+"),
                purchases,
                number(row, "COMPLAIN-"),
                number(row, "RESPONSE+"),
            )


def main():
    customers = list(load_customers())
    tenure_cutoff = median(days for _, days, _, _, _ in customers if days is not None)
    purchase_cutoff = median(count for _, _, count, _, _ in customers if count is not None)

    names = [
        ("Established regulars", "Give these shoppers first consideration for mail and calls."),
        ("Newer regulars", "Try a thank-you offer to build the relationship."),
        ("Established light shoppers", "Test a small win-back mailing before committing more budget."),
        ("Newer light shoppers", "Use low-cost outreach while you learn what they buy."),
        ("Shoppers with complaints", "Follow up on service before sending a sales offer."),
        ("Incomplete records", "Review the missing information before prioritizing outreach."),
    ]
    groups = [[] for _ in names]
    for customer in customers:
        _, days, purchases, complaints, _ = customer
        if complaints is not None and complaints > 0:
            group = 4
        elif None in (days, purchases, complaints):
            group = 5
        else:
            group = 2 * (days < tenure_cutoff) + (purchases < purchase_cutoff)
        groups[group].append(customer)

    regulars = groups[0]
    print("Who are our best customers?")
    print(
        f"Start with the {len(regulars):,} established regulars. They have been customers "
        f"for at least {tenure_cutoff:,g} days, made at least {purchase_cutoff:g} "
        "purchases across web, catalog and stores, and have no recorded complaint."
    )
    print("Tenure is our sign of loyalty. We add web, catalog and store purchase counts.")
    if regulars:
        print("First 10 records to review, giving tenure and purchase count equal weight")
        print("CSV line   Tenure (days)   Purchases   Recorded campaign response")

        tenure_span = max(1, max(row[1] for row in regulars) - tenure_cutoff)
        purchase_span = max(1, max(row[2] for row in regulars) - purchase_cutoff)

        def priority(customer):
            line, days, purchases, _, _ = customer
            score = (days - tenure_cutoff) / tenure_span
            score += (purchases - purchase_cutoff) / purchase_span
            return -score, line

        for line, days, purchases, _, response in sorted(regulars, key=priority)[:10]:
            response_label = {None: "Unknown", 0: "No", 1: "Yes"}[response]
            print(f"{line:>8}   {days:>13,}   {purchases:>9}   {response_label}")
        print("Use the CSV line to find each record. This export has no customer IDs.")

    print(f"\nCustomer types for planning outreach ({len(customers):,} records)")
    print("The dividing lines for tenure and purchase count are the customer medians.")
    for (name, action), group in zip(names, groups):
        if not group:
            continue
        responses = [response for *_, response in group if response is not None]
        rate = f"{mean(responses):.1%} responded ({sum(responses):,}/{len(responses):,})" if responses else "Response unknown"
        print(f"- {name} ({len(group):,}) | {rate}. {action}")
    print("Response rates describe the recorded campaign. Use them to plan a test.")


if __name__ == "__main__":
    main()
