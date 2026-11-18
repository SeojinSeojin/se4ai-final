"""Print a customer shortlist and campaign segments for Sam."""

from pathlib import Path
from statistics import median, quantiles

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PURCHASE_COLUMNS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
SEGMENT_PLANS = {
    "Lapsed shoppers": "Try one low-cost win-back offer and measure who returns.",
    "Frequent wine shoppers": "Send a wine release or case offer. Save calls for the strongest prospects.",
    "Frequent grocery shoppers": "Mail a grocery bundle or a cross-category offer.",
    "Regular shoppers": "Test a repeat-purchase coupon by mail.",
    "Occasional shoppers": "Use a low-cost offer and keep phone capacity for higher priorities.",
    "Incomplete shopping history": "Check the missing fields before spending campaign budget.",
}


def customer_rows(table):
    columns = {col.txt: col.at for col in table.cols.values()}
    for record, row in enumerate(table.rows, start=1):
        channel_counts = [row[columns[name]] for name in PURCHASE_COLUMNS]
        purchases = "?" if "?" in channel_counts else sum(channel_counts)
        yield [
            record,
            purchases,
            row[columns["CUSTOMER_DAYS+"]],
            row[columns["COMPLAIN-"]],
            row[columns["RESPONSE+"]],
            row[columns["RECENCY"]],
            row[columns["MNTWINES"]],
            row[columns["MNTTOTAL"]],
        ]


def print_shortlist(customers):
    eligible = [
        row for row in customers if row[3] == 0 and "?" not in row[1:3]
    ]
    print("\nWHO ARE OUR BEST CUSTOMERS?")
    print("Loyalty means longer recorded tenure. Buying often means more recorded")
    print("purchases across web, catalog and store. A recorded complaint count of zero is required.")
    if not eligible:
        print("No customers meet the shortlist requirements.")
        return

    ranking = ezr.Tbl([
        ["RecordX", "Purchases+", "Tenure+"],
        *(row[:3] for row in eligible),
    ])
    eligible.sort(key=lambda row: (ezr.ydist(ranking, row), row[4] != 1, row[0]))
    print(f"Showing up to 10 of {len(eligible):,} eligible customers, ranked with equal")
    print("weight on tenure and purchases. A past campaign response breaks ties.")
    print("Record numbers are 1-based CSV data rows, excluding the header.")
    print(f"{'Record':>8} {'Purchases':>10} {'Tenure (days)':>14} {'Past response':>14}")
    for record, purchases, tenure, _, response, *_ in eligible[:10]:
        response_label = {1: "Yes", 0: "No"}.get(response, "Unknown")
        print(f"{record:>8} {purchases:>10} {tenure:>14} {response_label:>14}")


def segment(row, lapsed_days, regular_purchases, frequent_purchases):
    _, purchases, _, _, _, recency, wine, spend = row
    if recency != "?" and recency >= lapsed_days:
        return "Lapsed shoppers"
    if "?" in (recency, purchases):
        return "Incomplete shopping history"
    if purchases >= frequent_purchases:
        if "?" in (wine, spend) or spend <= 0:
            return "Incomplete shopping history"
        return "Frequent wine shoppers" if wine >= spend / 2 else "Frequent grocery shoppers"
    if purchases >= regular_purchases:
        return "Regular shoppers"
    return "Occasional shoppers"


def print_segments(customers):
    purchase_counts = [row[1] for row in customers if row[1] != "?"]
    recencies = [row[5] for row in customers if row[5] != "?"]
    print("\nWHAT CUSTOMER TYPES CAN WE PLAN FOR?")
    if len(purchase_counts) < 2 or len(recencies) < 2:
        print("There is too little purchase or recency data to set segment thresholds.")
        return

    _, regular_purchases, frequent_purchases = quantiles(purchase_counts, n=4)
    lapsed_days = quantiles(recencies, n=4)[2]
    print(f"Start with shoppers whose last purchase was {lapsed_days:g}+ days ago.")
    print(f"Among the rest, frequent shoppers have {frequent_purchases:g}+ purchases.")
    print("Frequent wine shoppers spent at least half of their recorded total on wine.")
    print(f"Regular shoppers have {regular_purchases:g}+ purchases below the frequent cutoff.")
    print("Occasional shoppers fall below the regular cutoff.")
    print("Response rates describe the recorded campaign.")

    groups = {name: [] for name in SEGMENT_PLANS}
    for row in customers:
        groups[segment(row, lapsed_days, regular_purchases, frequent_purchases)].append(row)

    for name, group in groups.items():
        if not group:
            continue
        responses = [row[4] for row in group if row[4] != "?"]
        purchases = [row[1] for row in group if row[1] != "?"]
        response_rate = f"{sum(responses) / len(responses):.1%}" if responses else "unknown"
        typical_purchases = f"{median(purchases):g}" if purchases else "unknown"
        print(f"\n{name} ({len(group):,} customers)")
        print(f"  Median purchases {typical_purchases} | Past response rate {response_rate}")
        print(f"  {SEGMENT_PLANS[name]}")


def main():
    customers = list(customer_rows(ezr.Tbl(ezr.csv(str(DATA)))))
    print(f"Customer campaign planning | {len(customers):,} customer records")
    print_shortlist(customers)
    print_segments(customers)


if __name__ == "__main__":
    main()
