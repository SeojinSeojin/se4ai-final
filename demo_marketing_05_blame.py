"""Describe campaign nonresponse and low purchasing among frequent web visitors."""

import csv
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
FREQUENT_VISITS = 7
LOW_WEB_PURCHASES = 2
PAST_CAMPAIGNS = tuple(f"ACCEPTEDCMP{number}" for number in range(1, 6))


def read_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        columns = [
            (index, header.rstrip("+-"), header[0].isupper())
            for index, header in enumerate(next(reader))
            if not header.endswith("X")
        ]
        for row in reader:
            if row:
                yield {
                    name: float(row[index]) if numeric else row[index]
                    for index, name, numeric in columns
                    if row[index] != "?"
                }


def median_value(customers, field):
    values = [customer[field] for customer in customers if field in customer]
    return f"{median(values):,.0f}" if values else "unavailable"


def share_with_prior_acceptance(customers):
    known = [tuple(customer.get(field) for field in PAST_CAMPAIGNS)
             for customer in customers]
    # A positive flag settles the question even if another flag is missing.
    accepted = sum(1 in flags for flags in known)
    answered = sum(1 in flags or None not in flags for flags in known)
    return f"{accepted / answered:.0%}" if answered else "unavailable"


def show_medians(group, comparison, measures):
    for label, field in measures:
        print(f"  {label} — {median_value(group, field)} vs "
              f"{median_value(comparison, field)}")


def main():
    customers = list(read_customers())
    ignored = [customer for customer in customers if customer.get("RESPONSE") == 0]
    responded = [customer for customer in customers if customer.get("RESPONSE") == 1]

    print("1. What do customers who ignored the last campaign have in common?")
    print(f"   {len(ignored):,} of {len(ignored) + len(responded):,} customers with a "
          f"recorded response did not respond. Compared with the {len(responded):,} "
          "who responded, they were less active shoppers and had accepted earlier "
          "offers much less often.")
    print("   Nonresponders compared with responders")
    show_medians(ignored, responded, [
        ("Median recorded total spending", "MNTTOTAL"),
        ("Median days since last purchase", "RECENCY"),
        ("Median reported income", "INCOME"),
    ])
    print(f"  Accepted at least one of five earlier campaigns — "
          f"{share_with_prior_acceptance(ignored)} vs "
          f"{share_with_prior_acceptance(responded)}")
    print("   For a limited mail and phone budget, recent buyers and customers who "
          "accepted earlier offers are reasonable groups to test first.")

    frequent = [
        customer for customer in customers
        if "NUMWEBPURCHASES" in customer
        and customer.get("NUMWEBVISITSMONTH", 0) >= FREQUENT_VISITS
    ]
    low = [customer for customer in frequent
           if customer["NUMWEBPURCHASES"] <= LOW_WEB_PURCHASES]
    higher = [customer for customer in frequent
              if customer["NUMWEBPURCHASES"] > LOW_WEB_PURCHASES]

    print("\n2. Why do some customers visit the website a lot but hardly ever buy?")
    print(f"   Of {len(frequent):,} customers with at least {FREQUENT_VISITS} web "
          f"visits in a month and a recorded web purchase count, {len(low):,} "
          f"made {LOW_WEB_PURCHASES} or fewer recorded web purchases.")
    print("   Frequent visitors with few web purchases compared with other frequent visitors")
    show_medians(low, higher, [
        ("Median web visits in a month", "NUMWEBVISITSMONTH"),
        ("Median recorded web purchases", "NUMWEBPURCHASES"),
        ("Median recorded store purchases", "NUMSTOREPURCHASES"),
        ("Median recorded catalog purchases", "NUMCATALOGPURCHASES"),
        ("Median recorded total spending", "MNTTOTAL"),
        ("Median reported income", "INCOME"),
    ])
    print("   They also bought less in stores and by catalog, which suggests lighter "
          "shopping overall. Their lower reported income makes price one possible "
          "factor. The data cannot tell us what brought them to the site or what "
          "kept them from buying.")
    print("\nMedians use available values. Monthly visits and recorded purchases "
          "have no confirmed shared time window, so these counts do not measure "
          "the share of visits that led to a purchase.")


if __name__ == "__main__":
    main()
