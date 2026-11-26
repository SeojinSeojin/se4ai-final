"""Compare customer groups in the retailer's marketing data."""

import csv
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE"
VISITS = "NUMWEBVISITSMONTH"
CHANNELS = ("NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES")
FREQUENT_VISITS = 7
FEW_PURCHASES = 5


def load_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        customers = []
        for raw in csv.DictReader(source):
            customer = {}
            for name, value in raw.items():
                if name.endswith("X"):
                    continue
                value = value.strip()
                customer[name.rstrip("+-")] = (
                    None if value in {"", "?"}
                    else float(value) if name[0].isupper()
                    else value
                )
            customers.append(customer)
    return customers


def typical(group, field):
    values = [customer[field] for customer in group if customer[field] is not None]
    return f"{median(values):,.1f}".removesuffix(".0") if values else "unavailable"


def share(group, field, condition):
    values = [customer[field] for customer in group if customer[field] is not None]
    if not values:
        return "unavailable"
    return f"{sum(condition(value) for value in values) / len(values):.1%}"


def compare(label, first, second, field, formatter=typical):
    print(f"  {label}: {formatter(first, field)} vs {formatter(second, field)}.")


def accepted_earlier_offer(group, field):
    return share(group, field, lambda value: value > 0)


def campaign_profile(customers):
    ignored = [customer for customer in customers if customer[RESPONSE] == 0]
    responded = [customer for customer in customers if customer[RESPONSE] == 1]
    print("1. What do customers who ignored the last campaign have in common?")
    print(f"{len(ignored):,} of {len(ignored) + len(responded):,} customers with a "
          f"known response did not respond. Compared with the {len(responded):,} "
          "who responded, they had these characteristics:")
    compare("Accepted any earlier offer", ignored, responded,
            "ACCEPTEDCMPOVERALL", accepted_earlier_offer)
    compare("Days since last purchase (median)", ignored, responded, "RECENCY")
    compare("Total spending recorded (median)", ignored, responded, "MNTTOTAL")
    print("For a small mail or phone test, start with more recent buyers and "
          "customers who have accepted past offers. Keep a randomly selected "
          "group uncontacted to measure how many extra purchases the outreach generates.")


def website_profile(customers):
    light_buyers, other_buyers = [], []
    for customer in customers:
        visits = customer[VISITS]
        purchases = [customer[channel] for channel in CHANNELS]
        if visits is None or visits < FREQUENT_VISITS or None in purchases:
            continue
        group = light_buyers if sum(purchases) <= FEW_PURCHASES else other_buyers
        group.append(customer)

    print("\n2. Why do some customers visit the website a lot but hardly ever buy?")
    print(f"Among {len(light_buyers) + len(other_buyers):,} customers with at least "
          f"{FREQUENT_VISITS} site visits in a month and known purchase counts, "
          f"{len(light_buyers):,} recorded {FEW_PURCHASES} purchases or fewer across "
          "web, catalog and store. Deal purchases are already counted by channel.")
    print("Compared with the other frequent visitors:")
    compare("Monthly website visits (median)", light_buyers, other_buyers, VISITS)
    for label, channel in zip(("Web", "Catalog", "Store"), CHANNELS):
        compare(f"{label} purchases (median)", light_buyers, other_buyers, channel)
    compare("Household income (median)", light_buyers, other_buyers, "INCOME")
    compare("Purchases made with a deal (median)", light_buyers, other_buyers,
            "NUMDEALSPURCHASES")
    print("Store and catalog purchases are low too. Lower income makes price "
          "sensitivity worth testing, but the data cannot tell us why any customer "
          "browsed or whether they abandoned a checkout. Monthly visits and recorded "
          "purchases have no confirmed shared time window, so they cannot give us a "
          "checkout conversion rate.")
    print("Before spending mail or phone budget on this group, check where visitors "
          "drop off online and test whether an offer generates enough extra sales "
          "to cover its cost.")


def main():
    customers = load_customers()
    campaign_profile(customers)
    website_profile(customers)


if __name__ == "__main__":
    main()
