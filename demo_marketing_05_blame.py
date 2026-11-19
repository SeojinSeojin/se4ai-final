"""Describe campaign nonresponse and frequent browsers with few purchases."""

from statistics import median

from demo_marketing_01_remember import CHANNELS, RESPONSE, read_customers
from demo_marketing_03_certify import split

VISITS = "NUMWEBVISITSMONTH+"


def profile(groups, field, label, *, share=False):
    """Print typical values or the share with a positive value in group order."""
    values = []
    for group in groups:
        known = [customer[field] for customer in group if customer[field] is not None]
        if not known:
            values.append("unknown")
        elif share:
            values.append(f"{sum(value > 0 for value in known) / len(known):.0%}")
        else:
            values.append(f"{median(known):,.0f}")
    print(f"  {label}: {values[0]} vs {values[1]}")


def main():
    customers = [customer for _, customer in read_customers()]
    replied, ignored = split(customers, RESPONSE, 1)

    print("What do customers who ignored the last campaign have in common?")
    print("Compared with responders, they bought less, spent less, and had gone")
    print("longer since their last purchase. They also were less likely to have accepted a past offer.")
    print(f"Customers with no recorded response ({len(ignored):,}) vs responders ({len(replied):,}):")
    groups = ignored, replied
    profile(groups, "purchases", "Median purchases across web, catalog and store")
    profile(groups, "MNTTOTAL", "Median recorded spend")
    profile(groups, "RECENCY", "Median days since last purchase")
    profile(groups, "ACCEPTEDCMPOVERALL", "Accepted an earlier campaign", share=True)

    frequent, _ = split(customers, VISITS, 7)
    bought_more, bought_little = split(frequent, "purchases", 6)
    groups = bought_little, bought_more
    print("\nWhy do some people visit the website a lot but hardly ever buy?")
    print("Among customers with 7 or more website visits per month, those with")
    print("few purchases had lower incomes and more often had young children at home.")
    print("Their purchase counts were lower in stores and by catalog too.")
    print(f"Up to 5 total purchases ({len(bought_little):,}) vs 6 or more ({len(bought_more):,}):")
    profile(groups, "INCOME", "Median recorded income")
    profile(groups, "KIDHOME", "Have young children at home", share=True)
    for field, channel in zip(CHANNELS, ("online", "catalog", "in-store")):
        profile(groups, field, f"Median {channel} purchases")
    print("Budget constraints are one possible explanation. The records show")
    print("shopping patterns, and customers' reasons for browsing are unknown.")
    print("For paid mail and phone outreach, weigh purchase and response history")
    print("more heavily than website visits alone.")


if __name__ == "__main__":
    main()
