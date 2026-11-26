"""Identify priority customers and build five groups for campaign planning."""

import csv
from collections import Counter
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES")
GROUP_PLANS = {
    "Frequent regulars": "Test a loyalty offer or early access to a wine release.",
    "Big baskets, fewer trips": "Mail a curated bundle or a reason to make the next trip.",
    "Frequent small-basket shoppers": "Test a basket-building offer tied to a minimum spend.",
    "Quiet lately": "Test a win-back offer on a small sample before paying for a wider mailing.",
    "Occasional shoppers": "Start with a low-cost offer tied to their next shop.",
}


def read_customers():
    customers = []
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        rows = csv.reader(source)
        columns = [
            (index, name.rstrip("+-"), name[0].isupper())
            for index, name in enumerate(next(rows))
            if not name.endswith("X")
        ]
        for row in rows:
            if not row:
                continue
            customer = {
                name: None if row[index] in ("?", "") else
                float(row[index]) if numeric else row[index]
                for index, name, numeric in columns
            }
            customer["line"] = rows.line_num
            counts = [customer[channel] for channel in CHANNELS]
            customer["purchases"] = sum(counts) if None not in counts else None
            customers.append(customer)
    return customers


def percentiles(values):
    """Give tied values the same percentile using their average rank."""
    counts = Counter(values)
    ranks = {}
    below = 0
    total = sum(counts.values())
    for value, count in sorted(counts.items()):
        ranks[value] = (below + count / 2) / total
        below += count
    return ranks


def show_priority(customers):
    eligible = [
        c for c in customers
        if c["COMPLAIN"] == 0 and c["CUSTOMER_DAYS"] is not None
        and c["purchases"] is not None
    ]
    tenure = percentiles(c["CUSTOMER_DAYS"] for c in eligible)
    frequency = percentiles(c["purchases"] for c in eligible)
    ranked = sorted(
        eligible,
        key=lambda c: (
            -(tenure[c["CUSTOMER_DAYS"]] + frequency[c["purchases"]]),
            c["RESPONSE"] != 1,
            c["RECENCY"] if c["RECENCY"] is not None else float("inf"),
            c["line"],
        ),
    )

    print("1. Who are our best customers?")
    print("Start with these 10 customers. All have zero recorded complaints.")
    print("The ranking gives equal weight to time as a customer and recorded purchase count.")
    print("Past campaign response and a more recent purchase break ties.")
    print("Purchases count web, catalog and store transactions once. Deal purchases")
    print("are tracked separately and may overlap with those channels.")
    print("The file has no customer IDs. CSV line numbers include the header as line 1.")
    print(f"{len(ranked):,} of {len(customers):,} customers qualified for ranking.\n")
    print(f"{'CSV line':>8} {'Customer days':>14} {'Purchases':>10} {'Last campaign response':>23}")
    for c in ranked[:10]:
        response = {0: "No", 1: "Yes"}.get(c["RESPONSE"], "Unknown")
        print(f"{c['line']:8d} {c['CUSTOMER_DAYS']:14,.0f} "
              f"{c['purchases']:10,.0f} {response:>23}")


def show_groups(customers):
    features = ("purchases", "MNTTOTAL", "RECENCY")
    complete = [c for c in customers if all(c[key] is not None for key in features)]
    print("\n2. What customer types should we plan for?")
    if not complete:
        print("No customers have all three fields needed for grouping.")
        return

    frequent = median(c["purchases"] for c in complete)
    for c in complete:
        c["basket"] = c["MNTTOTAL"] / c["purchases"] if c["purchases"] else 0
    big_basket = median(c["basket"] for c in complete)
    quiet = sorted(c["RECENCY"] for c in complete)[3 * len(complete) // 4]
    groups = {name: [] for name in GROUP_PLANS}
    for c in complete:
        if c["RECENCY"] >= quiet:
            name = "Quiet lately"
        elif c["purchases"] >= frequent:
            name = ("Frequent regulars" if c["basket"] >= big_basket
                    else "Frequent small-basket shoppers")
        elif c["basket"] >= big_basket:
            name = "Big baskets, fewer trips"
        else:
            name = "Occasional shoppers"
        groups[name].append(c)

    print(f"Customers who last bought {quiet:.0f} or more days ago go into Quiet lately first.")
    print(f"Everyone else is grouped by the dataset medians of {frequent:g} purchases")
    print(f"and {big_basket:,.0f} in recorded spend per purchase.")
    if len(complete) < len(customers):
        print(f"{len(customers) - len(complete):,} customers lack a field needed for grouping.")

    for name, members in groups.items():
        print(f"\n{name} | {len(members):,} customers ({len(members) / len(customers):.1%})")
        if not members:
            continue
        purchases, basket, days = (
            median(c[key] for c in members) for key in ("purchases", "basket", "RECENCY")
        )
        responses = [c["RESPONSE"] for c in members if c["RESPONSE"] in (0, 1)]
        response = f"{sum(responses) / len(responses):.1%}" if responses else "unknown"
        print(f"  Median customer had {purchases:g} purchases, spent {basket:,.0f} per purchase,")
        print(f"  and last bought {days:g} days ago. Last campaign response was {response}.")
        print(f"  {GROUP_PLANS[name]}")
    print("\nResponse rates are historical. Use a small test to measure response to a new offer.")


if __name__ == "__main__":
    customers = read_customers()
    show_priority(customers)
    show_groups(customers)
