"""Identify outreach candidates and practical customer groups for Sam."""

import csv
from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
TENURE = "CUSTOMER_DAYS+"
RESPONSE = "RESPONSE+"
COMPLAINT = "COMPLAIN-"


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row_number, raw in enumerate(csv.DictReader(source), start=2):
            customer = {
                name: None if value == "?" else float(value) if name[0].isupper() else value
                for name, value in raw.items()
                if not name.endswith("X")
            }
            counts = [customer[name] for name in CHANNELS]
            customer["purchases"] = None if None in counts else sum(counts)
            yield row_number, customer


def show_best(customers):
    eligible = [
        (row, c) for row, c in customers
        if c[COMPLAINT] == 0 and c[TENURE] is not None and c["purchases"] is not None
    ]
    print("Who are our best customers?")
    print("Start with customers who have no recorded complaint. Give equal weight to")
    print("how long they've been customers and how often they've bought, using their")
    print("rank on each measure. A recorded campaign response breaks ties.")
    if not eligible:
        print("No customers have the information needed to qualify.")
        return

    tenure = sorted(c[TENURE] for _, c in eligible)
    purchases = sorted(c["purchases"] for _, c in eligible)

    def rank(values, value):
        return bisect_left(values, value) + bisect_right(values, value)

    def priority(item):
        row, c = item
        score = rank(tenure, c[TENURE]) + rank(purchases, c["purchases"])
        return score, c[RESPONSE] == 1, -row

    print(f"Top {min(10, len(eligible))} of {len(eligible):,} qualifying customers")
    print("Use the CSV row number to look up each record (header is row 1).")
    print(f"{'CSV row':>8} {'Days as customer':>17} {'Purchases':>10} {'Responded':>10}")
    for row, c in sorted(eligible, key=priority, reverse=True)[:10]:
        response = {0: "No", 1: "Yes"}.get(c[RESPONSE], "Unknown")
        print(f"{row:>8} {c[TENURE]:>17.0f} {c['purchases']:>10.0f} {response:>10}")
    print("Purchase counts combine web, catalog and store. Deals may overlap those channels.")
    print("Tenure and campaign response describe past behavior. Future retention is unknown.")


def show_groups(customers):
    groups = defaultdict(list)
    recent_cutoff = 30
    lapsed_cutoff = 70
    frequent_cutoff = 18
    plans = {
        "Active regulars": "Send loyalty offers and encourage repeat orders.",
        "Recent light shoppers": "Send a low-cost offer for their next shop.",
        "Occasional shoppers": "Include them in targeted seasonal mailings.",
        "At-risk regulars": "Test win-back calls with a small sample.",
        "Quiet light shoppers": "Hold back paid outreach while the budget is tight.",
        "Purchase history incomplete": "Check the customer record before paying to contact them.",
    }
    for _, c in customers:
        days, count = c["RECENCY"], c["purchases"]
        if days is None or count is None:
            group = "Purchase history incomplete"
        elif days >= lapsed_cutoff:
            group = "At-risk regulars" if count >= frequent_cutoff else "Quiet light shoppers"
        elif count >= frequent_cutoff:
            group = "Active regulars"
        elif days <= recent_cutoff:
            group = "Recent light shoppers"
        else:
            group = "Occasional shoppers"
        groups[group].append(c)

    print("\nWhat types of customers do we have?")
    print(f"Regulars have {frequent_cutoff}+ purchases, around the top quarter by purchase count.")
    print(f"Recent means {recent_cutoff} days or fewer since the last purchase.")
    print(f"Quiet or at-risk means {lapsed_cutoff} days or more since the last purchase.")
    for name, plan in plans.items():
        members = groups[name]
        if not members:
            continue
        known_responses = [c[RESPONSE] for c in members if c[RESPONSE] is not None]
        response = (
            f"{sum(known_responses):.0f}/{len(known_responses):,} responded"
            if known_responses else "response unknown"
        )
        spending = [c["MNTTOTAL"] for c in members if c["MNTTOTAL"] is not None]
        spend = f"median recorded spend {median(spending):,.0f}" if spending else "spend unknown"
        print(f"- {name} ({len(members):,} customers, {spend}, {response}). {plan}")


if __name__ == "__main__":
    customers = list(read_customers())
    show_best(customers)
    show_groups(customers)
