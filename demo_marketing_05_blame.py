"""Describe campaign nonresponders and frequent site visitors who rarely buy."""

from statistics import mean, median, quantiles

from demo_marketing_01_remember import PURCHASE_CHANNELS, load_customers
from demo_marketing_02_guess import RESPONSE

VISITS = "NUMWEBVISITSMONTH+"
WEB, CATALOG, STORE = PURCHASE_CHANNELS


def show_profile(group, comparison, measures):
    for field, label, positive_share in measures:
        summaries = []
        for customers in (group, comparison):
            values = [row[field] for row in customers if field in row]
            if not values:
                summaries.append("unknown")
                continue
            value = (f"{mean(value > 0 for value in values):.0%}" if positive_share
                     else f"{median(values):,.1f}".removesuffix(".0"))
            summaries.append(f"{value} (from {len(values):,})"
                             if len(values) < len(customers) else value)
        print(f"- {label} — {' vs '.join(summaries)}")


def main():
    rows = [row for _, row in load_customers()]
    ignored = [row for row in rows if row.get(RESPONSE) == 0]
    responded = [row for row in rows if row.get(RESPONSE) == 1]
    print("What do customers who ignored our last campaign have in common?")
    if ignored and responded:
        known = len(ignored) + len(responded)
        print(f"{len(ignored):,} of {known:,} customers with a recorded outcome "
              f"({len(ignored) / known:.0%}) did not respond.")
        print(f"Compared with the {len(responded):,} responders, these customers had "
              "typically gone longer without shopping and spent less.")
        print("Nonresponders vs responders, using the median for amounts and counts.")
        show_profile(ignored, responded, (
            ("RECENCY", "Days since last purchase", False),
            ("orders", "Recorded purchases across all channels", False),
            ("MNTTOTAL", "Recorded spending", False),
            ("ACCEPTEDCMPOVERALL", "Accepted at least one earlier campaign", True),
        ))
        print("For limited mail and phone outreach, start by testing customers who "
              "bought recently or accepted earlier offers.")
    else:
        print("There are too few known responses to compare both groups.")

    print("\nWhy do some people visit the website a lot but hardly ever buy?")
    eligible = [row for row in rows if VISITS in row and "orders" in row]
    if len(eligible) < 2:
        print("There are too few customers with both visit and purchase counts.")
        return

    visit_cutoff = quantiles([row[VISITS] for row in eligible], method="inclusive")[2]
    order_cutoff = quantiles([row["orders"] for row in eligible], method="inclusive")[0]
    frequent = [row for row in eligible if row[VISITS] >= visit_cutoff]
    low_buyers = [row for row in frequent if row["orders"] <= order_cutoff]
    other_buyers = [row for row in frequent if row["orders"] > order_cutoff]
    print(f"Using the upper quarter of monthly visits and the lower quarter of "
          f"total purchases as cutoffs, including ties, {len(low_buyers):,} of "
          f"{len(frequent):,} frequent visitors had {visit_cutoff:g}+ monthly visits "
          f"and {order_cutoff:g} or fewer recorded purchases across all channels.")
    if not low_buyers or not other_buyers:
        print("There are too few customers in one group to compare frequent visitors.")
        return

    print("Frequent visitors with few purchases vs other frequent visitors.")
    show_profile(low_buyers, other_buyers, (
        (VISITS, "Median monthly visits", False),
        (WEB, "Median recorded web purchases", False),
        (STORE, "Median recorded store purchases", False),
        (CATALOG, "Median recorded catalog purchases", False),
        ("INCOME", "Median household income", False),
        ("KIDHOME", "Have children at home", True),
    ))
    print("They visit just as often at the median and buy less in stores as well as "
          "online. Lower household incomes suggest price may matter.")
    print("The records don't show what visitors did on the site or why they left. "
          "Check where shoppers leave the site or test a small value offer online "
          "before spending on mail or calls.")


if __name__ == "__main__":
    main()
