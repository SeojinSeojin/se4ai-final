"""Summarize customer priorities and shopping groups from the marketing export."""

import csv
from collections import Counter
from pathlib import Path
from statistics import mean, median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ("NUMSTOREPURCHASES+", "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+")
GROUPS = {
    "Overdue shoppers": "Test a small win-back offer before committing more budget.",
    "Occasional shoppers": "Start with a low-cost offer for everyday groceries.",
    "Store regulars": "Mail an in-store offer they can redeem on their next visit.",
    "Online regulars": "Lead with an online reorder offer and save the phone budget.",
    "Catalog regulars": "Test a mailed selection featuring their strongest product category.",
}
PRODUCTS = {
    "MNTWINES": "wine",
    "MNTFRUITS": "fruit",
    "MNTMEATPRODUCTS": "meat",
    "MNTFISHPRODUCTS": "fish",
    "MNTSWEETPRODUCTS": "sweets",
    "MNTGOLDPRODS": "gold products",
}


def read_customers(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        for record, raw in enumerate(reader, start=1):
            customer = {"record": record, "line": reader.line_num}
            for name, value in raw.items():
                if name.endswith("X"):
                    continue
                value = value.strip()
                customer[name] = (
                    None if value in ("?", "") else
                    float(value) if name[0].isupper() else value
                )
            counts = [customer[channel] for channel in CHANNELS]
            # Deal purchases can overlap with the channel counts.
            customer["purchases"] = None if None in counts else sum(counts)
            yield customer


def percentile_ranks(values):
    """Give tied observations the same midpoint percentile."""
    counts = Counter(values)
    ranks = {}
    preceding = 0
    for value in sorted(counts):
        ranks[value] = (preceding + counts[value] / 2) / sum(counts.values())
        preceding += counts[value]
    return ranks


def response_summary(customers):
    responses = [row["RESPONSE+"] for row in customers if row["RESPONSE+"] is not None]
    if not responses:
        return "no recorded campaign responses"
    return f"{sum(responses):.0f}/{len(responses)} responded ({mean(responses):.1%})"


def show_priorities(customers):
    print("1. Who should get first call on the mail and phone budget?")
    eligible = [
        row for row in customers
        if row["COMPLAIN-"] == 0
        and row["purchases"] is not None
        and row["CUSTOMER_DAYS+"] is not None
    ]
    print(f"   {len(eligible):,} of {len(customers):,} records qualify for ranking.")
    print("   We require zero recorded complaints and known tenure and purchase counts.")
    print("   Tenure and purchase-count percentiles carry equal weight.")
    print("   More recent purchases break score ties, followed by file order.")
    if not eligible:
        return

    tenure_rank = percentile_ranks(row["CUSTOMER_DAYS+"] for row in eligible)
    purchase_rank = percentile_ranks(row["purchases"] for row in eligible)

    def priority(row):
        score = (tenure_rank[row["CUSTOMER_DAYS+"]] + purchase_rank[row["purchases"]]) / 2
        recency = row["RECENCY"] if row["RECENCY"] is not None else float("inf")
        return -score, recency, row["record"]

    shortlist = sorted(eligible, key=priority)[:10]
    print("   Top records for a first outreach test (the export has no customer IDs).")
    print("   Record   CSV line   Tenure (days)   Purchases   Days since purchase")
    for row in shortlist:
        recency = "unknown" if row["RECENCY"] is None else f"{row['RECENCY']:.0f}"
        print(f"   {row['record']:>6}   {row['line']:>8}   {row['CUSTOMER_DAYS+']:>13.0f}"
              f"   {row['purchases']:>9.0f}   {recency:>19}")
    print(f"   Recorded campaign response, shortlist: {response_summary(shortlist)}.")
    print(f"   Recorded campaign response, all customers: {response_summary(customers)}.")
    print("   Tenure measures past loyalty. Future retention and response are unverified.")


def show_groups(customers):
    print("\n2. Five customer types to plan around")
    complete = [
        row for row in customers
        if row["purchases"] is not None and row["RECENCY"] is not None
    ]
    if len(complete) < 2:
        print("   Too few records have known purchase counts and recency to set cutoffs.")
        return

    overdue_days = quantiles([row["RECENCY"] for row in complete], method="inclusive")[2]
    typical_purchases = median(row["purchases"] for row in complete)
    groups = {name: [] for name in GROUPS}
    regular_names = ("Store regulars", "Online regulars", "Catalog regulars")
    for row in complete:
        if row["RECENCY"] >= overdue_days:
            name = "Overdue shoppers"
        elif row["purchases"] <= typical_purchases:
            name = "Occasional shoppers"
        else:
            # Equal channel counts go to store, then web, then catalog.
            primary = max(range(len(CHANNELS)), key=lambda index: row[CHANNELS[index]])
            name = regular_names[primary]
        groups[name].append(row)

    print(f"   Start with shoppers whose last purchase was {overdue_days:g}+ days ago")
    print(f"   (the upper quarter cutoff). Of the rest, those with {typical_purchases:g} or")
    print("   fewer purchases (the median cutoff) are occasional. Group the remaining")
    print("   shoppers by their most-used channel, favoring store, web, then catalog on ties.")
    for name, rows in groups.items():
        print(f"\n   {name} | {len(rows):,} customers ({len(rows) / len(customers):.1%})")
        if rows:
            print(f"   Median {median(row['purchases'] for row in rows):g} purchases and "
                  f"{median(row['RECENCY'] for row in rows):g} days since last purchase.")
            print(f"   Recorded campaign response: {response_summary(rows)}.")
            # Compare the same records across all product categories.
            with_spend = [row for row in rows if all(row[key] is not None for key in PRODUCTS)]
            if with_spend:
                top_product = max(PRODUCTS, key=lambda key: sum(row[key] for row in with_spend))
                print(f"   Highest recorded spend by category: {PRODUCTS[top_product]}.")
            print(f"   {GROUPS[name]}")
    if len(complete) < len(customers):
        print(f"\n   {len(customers) - len(complete):,} customers are ungrouped "
              "because purchase counts or recency are missing.")


if __name__ == "__main__":
    customers = list(read_customers(DATA))
    show_priorities(customers)
    show_groups(customers)
