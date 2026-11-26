"""Describe campaign response and shopping patterns in the marketing data."""

import csv
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
VISITS = "NUMWEBVISITSMONTH+"
WEB_ORDERS = "NUMWEBPURCHASES+"
MIN_VISITS = 7
MAX_LOW_WEB_ORDERS = 2
PAST_CAMPAIGNS = tuple(f"ACCEPTEDCMP{i}" for i in range(1, 6))


def load_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        return [
            {
                name: (
                    None if value == "?" else
                    float(value) if name[0].isupper() else value
                )
                for name, value in row.items()
                if not name.endswith("X")
            }
            for row in csv.DictReader(source)
        ]


def prior_acceptance(customer):
    results = [customer[column] for column in PAST_CAMPAIGNS]
    if 1 in results:
        return True
    if None in results:
        return None
    return False


def rate(values):
    known = [value for value in values if value is not None]
    return f"{sum(known) / len(known):.1%}" if known else "unavailable"


def compare_medians(first, second, measures):
    for label, column in measures:
        formatted = []
        for group in (first, second):
            values = [row[column] for row in group if row[column] is not None]
            formatted.append(f"{median(values):,.1f}".removesuffix(".0")
                             if values else "unavailable")
        print(f"  {label:37} {formatted[0]:>11} {formatted[1]:>13}")


def campaign_summary(customers):
    ignored = [row for row in customers if row["RESPONSE+"] == 0]
    responded = [row for row in customers if row["RESPONSE+"] == 1]
    recorded = ignored + responded

    print("1. What do customers who ignored the last campaign have in common?")
    print(f"{len(ignored):,} of {len(recorded):,} customers with a recorded "
          f"response did not accept the last campaign ({rate(row['RESPONSE+'] == 0 for row in recorded)}).")
    print("They tended to have gone longer since their last purchase, spent less,")
    print("and were less likely to have accepted an earlier campaign.")
    print(f"  {'Customer history':37} {'Ignored':>11} {'Responded':>13}")
    compare_medians(ignored, responded, [
        ("Days since last purchase (median)", "RECENCY"),
        ("Total recorded spend (median)", "MNTTOTAL"),
    ])
    prior_ignored = rate(prior_acceptance(row) for row in ignored)
    prior_responded = rate(prior_acceptance(row) for row in responded)
    print(f"  {'Accepted an earlier campaign':37} {prior_ignored:>11} {prior_responded:>13}")

    accepted_rate = rate(row["RESPONSE+"] for row in recorded
                         if prior_acceptance(row) is True)
    no_acceptance_rate = rate(row["RESPONSE+"] for row in recorded
                              if prior_acceptance(row) is False)
    print(f"With a limited mail and phone budget, start with past responders. "
          f"{accepted_rate} accepted the last campaign, compared with "
          f"{no_acceptance_rate} of customers who had accepted none of the five earlier offers.")
    print("These are historical response rates. The data do not show how many")
    print("extra sales or repeat customers a mail or phone contact would generate.")


def website_summary(customers):
    frequent = [row for row in customers
                if row[VISITS] is not None and row[VISITS] >= MIN_VISITS
                and row[WEB_ORDERS] is not None]
    few = [row for row in frequent if row[WEB_ORDERS] <= MAX_LOW_WEB_ORDERS]
    more = [row for row in frequent if row[WEB_ORDERS] > MAX_LOW_WEB_ORDERS]

    print("\n2. Why do some customers visit the website often but rarely buy?")
    print(f"Among {len(frequent):,} customers with at least {MIN_VISITS} website visits "
          f"in a month and a known online purchase count, {len(few):,} had "
          f"{MAX_LOW_WEB_ORDERS} or fewer recorded online purchases "
          f"({rate(row[WEB_ORDERS] <= MAX_LOW_WEB_ORDERS for row in frequent)}).")
    print(f"  {'Typical customer (median)':37} {'0–2 online':>11} {'3+ online':>13}")
    compare_medians(few, more, [
        ("Store purchases", "NUMSTOREPURCHASES+"),
        ("Catalog purchases", "NUMCATALOGPURCHASES+"),
        ("Total recorded spend", "MNTTOTAL"),
        ("Reported income", "INCOME"),
    ])
    print("Some do shop in stores, but the group also buys less through stores and")
    print("catalogs than other frequent visitors. Lower income makes price a")
    print("plausible factor. The records cannot tell us why customers browsed or")
    print("whether they ran into checkout problems. Visit counts alone are a poor")
    print("basis for spending the mail and phone budget on this group.")


def main():
    customers = load_customers()
    campaign_summary(customers)
    website_summary(customers)
    print("\nEach comparison uses customers with the relevant data recorded.")


if __name__ == "__main__":
    main()
