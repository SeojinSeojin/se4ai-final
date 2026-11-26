"""Summarize customer priorities and shopping segments from the marketing CSV."""

import csv
from collections import Counter
from pathlib import Path
from statistics import mean, median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
FIELDS = CHANNELS + (
    "RECENCY", "MNTWINES", "MNTTOTAL", "COMPLAIN-", "RESPONSE+", "CUSTOMER_DAYS+",
)


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for line, row in enumerate(csv.DictReader(source), start=2):
            values = {
                field: None if row[field].strip() in ("?", "") else float(row[field])
                for field in FIELDS
            }
            purchases = [values[field] for field in CHANNELS]
            values["purchases"] = None if None in purchases else sum(purchases)
            values["line"] = line
            yield values


def percentile_ranks(values):
    """Give tied values the midpoint of their positions in the distribution."""
    counts = Counter(values)
    ranks = {}
    below = 0
    for value in sorted(counts):
        ranks[value] = (below + counts[value] / 2) / len(values)
        below += counts[value]
    return ranks


def print_shortlist(customers):
    tenure = "CUSTOMER_DAYS+"
    eligible = [
        c for c in customers
        if c["COMPLAIN-"] == 0 and c["purchases"] is not None and c[tenure] is not None
    ]
    print("\n1. Who should get the first calls and mailings?")
    print("Start with frequent buyers who have been customers a long time and have no")
    print("recorded complaint. Purchase count and tenure carry equal weight in the ranking.")
    print("Ties favor customers who accepted the last offer, then those who bought more recently.")
    print("Tenure is a sign of past loyalty. The file cannot tell us who will stay.")
    print("There are no customer IDs in this file. Line numbers count the header as line 1.")
    print(f"{len(eligible):,} of {len(customers):,} customers qualify for ranking.")
    if not eligible:
        return

    purchase_rank = percentile_ranks([c["purchases"] for c in eligible])
    tenure_rank = percentile_ranks([c[tenure] for c in eligible])

    def priority(c):
        response_order = {1: 0, 0: 1, None: 2}
        recency = c["RECENCY"] if c["RECENCY"] is not None else float("inf")
        return (
            -(purchase_rank[c["purchases"]] + tenure_rank[c[tenure]]),
            response_order[c["RESPONSE+"]], recency, c["line"],
        )

    print()
    print(f"{'CSV line':>8}  {'Purchases':>9}  {'Days as customer':>16}  "
          f"{'Days since purchase':>19}  Last offer accepted")
    for c in sorted(eligible, key=priority)[:10]:
        response = {0: "No", 1: "Yes", None: "Unknown"}[c["RESPONSE+"]]
        recency = "Unknown" if c["RECENCY"] is None else f'{c["RECENCY"]:.0f}'
        print(f'{c["line"]:>8}  {c["purchases"]:>9.0f}  {c[tenure]:>16.0f}  '
              f'{recency:>19}  {response}')


SEGMENTS = (
    ("Wine regulars", "Lead with a wine selection or a wine-and-dinner pairing."),
    ("Store regulars", "Mail an offer they can redeem on their next store trip."),
    ("Online and catalog regulars", "Send a curated selection they can order from home."),
    ("Recent occasional shoppers", "Try a simple offer that gives them a reason to return."),
    ("Less recent occasional shoppers", "Try a small win-back mailing before spending on calls."),
    ("Incomplete shopping history", "Check the missing records before using this group for outreach."),
)


def segment(c, frequent_cutoff, recent_cutoff):
    purchases = c["purchases"]
    if purchases is None:
        return 5
    if purchases >= frequent_cutoff:
        if c["MNTWINES"] is None or c["MNTTOTAL"] is None:
            return 5
        if c["MNTTOTAL"] > 0 and 2 * c["MNTWINES"] >= c["MNTTOTAL"]:
            return 0
        if 2 * c["NUMSTOREPURCHASES+"] >= purchases:
            return 1
        return 2
    if c["RECENCY"] is None:
        return 5
    return 3 if c["RECENCY"] <= recent_cutoff else 4


def print_segments(customers):
    print("\n2. What customer types should we plan for?")
    purchase_counts = [c["purchases"] for c in customers if c["purchases"] is not None]
    recencies = [c["RECENCY"] for c in customers if c["RECENCY"] is not None]
    frequent_cutoff = median(purchase_counts) if purchase_counts else float("inf")
    recent_cutoff = median(recencies) if recencies else None
    if purchase_counts:
        print(f"Frequent shoppers have at least {frequent_cutoff:g} purchases, the customer median.")
    if recencies:
        print(f"Recent shoppers last bought within {recent_cutoff:g} days, the customer median.")
    print("Among frequent shoppers, wine regulars spend at least half their total on wine.")
    print("Of the remaining frequent shoppers, store regulars buy in store at least half the time.")
    groups = [[] for _ in SEGMENTS]
    for customer in customers:
        groups[segment(customer, frequent_cutoff, recent_cutoff)].append(customer)

    for (name, action), group in zip(SEGMENTS, groups):
        if not group:
            continue
        responses = [c["RESPONSE+"] for c in group if c["RESPONSE+"] is not None]
        rate = f"{mean(responses):.1%} ({int(sum(responses))}/{len(responses)})" if responses else "unknown"
        print(f"\n{name} — {len(group):,} customers ({len(group) / len(customers):.1%})")
        print(f"  Accepted the last offer: {rate}")
        print(f"  {action}")
    print("\nOffer acceptance describes past results. Test offers before committing the full budget.")


def main():
    customers = list(load_customers())
    print(f"Customer outreach priorities for Sam — {len(customers):,} customer records")
    print("Purchase counts combine store, web and catalog orders.")
    print_shortlist(customers)
    print_segments(customers)


if __name__ == "__main__":
    main()
