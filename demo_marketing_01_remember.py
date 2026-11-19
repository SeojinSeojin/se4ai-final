"""Summarize customer priorities and shopping patterns for Sam."""
from pathlib import Path
from statistics import median

import ezr


PURCHASE_CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
FIELDS = (*PURCHASE_CHANNELS, "CUSTOMER_DAYS+", "COMPLAIN-", "RESPONSE+", "RECENCY")

SEGMENTS = {
    (True, True): ("Active regulars", "Lead with a favorite or a premium offer."),
    (True, False): ("Lapsed regulars", "Try a win-back offer built around past purchases."),
    (False, True): ("Occasional shoppers", "Test an offer that gives them a reason to buy again."),
    (False, False): ("Quiet shoppers", "Save phone budget and test a small mailing first."),
}


def load_customers():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    source = ezr.csv(str(path))
    header = next(source)
    columns = [header.index(field) for field in FIELDS]
    for line, row in enumerate(source, start=2):
        web, catalog, store, tenure, complaint, response, recency = (
            row[index] for index in columns
        )
        channels = (web, catalog, store)
        purchases = "?" if "?" in channels else sum(channels)
        yield line, purchases, tenure, complaint, response, recency


def print_shortlist(customers):
    # Use the full population to scale tenure and purchase count.
    goals = ezr.Tbl([["Purchases+", "Tenure+"]] + [
        [purchases, tenure] for _, purchases, tenure, _, _, _ in customers
    ])
    eligible = [
        (ezr.ydist(goals, [purchases, tenure]), response != 1, line,
         purchases, tenure, response)
        for line, purchases, tenure, complaint, response, _ in customers
        if complaint == 0 and "?" not in (purchases, tenure)
    ]

    print("Who are our best customers?")
    print("Start with customers with no recorded complaint. Give purchase count and")
    print("time as a customer equal weight after scaling, and favor past responders")
    print("when scores tie. Purchase count adds web, catalog and store purchases.")
    print(f"{len(eligible):,} of {len(customers):,} customers qualify for ranking.")
    if eligible:
        print(f"Top {min(10, len(eligible))} for a first contact list "
              "(CSV line numbers count the header as line 1).")
    for _, _, line, purchases, tenure, response in sorted(eligible)[:10]:
        answered = {0: "no", 1: "yes"}.get(response, "unknown")
        print(f"  Line {line:>4}  |  {purchases:>2} purchases  |  "
              f"{tenure:,} days as a customer  |  responded to last campaign: {answered}")


def print_segments(customers):
    print("\nWhat types of customers do we have?")
    known = [row for row in customers if "?" not in (row[1], row[5])]
    if not known:
        print("Purchase counts and days since last purchase are needed to group customers.")
        return

    purchase_cutoff = median(row[1] for row in known)
    recency_cutoff = median(row[5] for row in known)
    print(f"Regulars made at least {purchase_cutoff:g} purchases. Recent shoppers")
    print(f"last bought within {recency_cutoff:g} days. Both cutoffs are dataset medians.")

    groups = {key: [] for key in SEGMENTS}
    for _, purchases, _, _, response, recency in known:
        groups[purchases >= purchase_cutoff, recency <= recency_cutoff].append(response)

    for key, (name, action) in SEGMENTS.items():
        responses = groups[key]
        reported = [response for response in responses if response in (0, 1)]
        rate = (f"{sum(reported) / len(reported):.0%} responded "
                f"({sum(reported):,}/{len(reported):,} with known response)"
                if reported else "no campaign response data")
        print(f"  {name} | {len(responses):,} customers | {rate}")
        print(f"    {action}")

    if len(known) < len(customers):
        print(f"  {len(customers) - len(known):,} ungrouped due to missing purchase history.")
    print("Response rates describe the last campaign.")


def main():
    customers = list(load_customers())
    print_shortlist(customers)
    print_segments(customers)


if __name__ == "__main__":
    main()
