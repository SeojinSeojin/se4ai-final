"""Explain campaign nonresponse and low buying among frequent site visitors."""

from statistics import mean

from demo_marketing_01_remember import (
    CHANNELS, RESPONSE, average, load_customers, purchases,
)


VISITS = "NUMWEBVISITSMONTH+"
WEB, CATALOG, STORE = CHANNELS
MIN_VISITS = 7
MAX_LOW_WEB_ORDERS = 2


def show_averages(first, second, measures):
    for field, label, fmt in measures:
        print(f"  {label} averaged {average(first, field):{fmt}} "
              f"vs {average(second, field):{fmt}}.")


def campaign_profile(customers):
    ignored = [customer for customer in customers if customer[RESPONSE] == 0]
    responded = [customer for customer in customers if customer[RESPONSE] == 1]
    print("1. What do customers who ignored our last campaign have in common?")
    print(f"{len(ignored):,} of {len(ignored) + len(responded):,} customers with a "
          "recorded outcome did not respond.")
    print("On average, they had gone longer without shopping, spent less, and had")
    print("accepted fewer previous offers. Website visits were nearly identical.")
    print("Nonresponders compared with responders")
    show_averages(ignored, responded, (
        ("RECENCY", "Days since last purchase", ".0f"),
        ("MNTTOTAL", "Recorded total spend", ",.0f"),
        ("ACCEPTEDCMPOVERALL", "Previous campaigns accepted", ".2f"),
        (VISITS, "Monthly website visits", ".1f"),
    ))


def browsing_profile(customers):
    frequent = [
        customer for customer in customers
        if customer[VISITS] is not None and customer[VISITS] >= MIN_VISITS
        and customer[WEB] is not None
    ]
    low = [customer for customer in frequent if customer[WEB] <= MAX_LOW_WEB_ORDERS]
    other = [customer for customer in frequent if customer[WEB] > MAX_LOW_WEB_ORDERS]

    print("\n2. Why do some people visit the website a lot but hardly ever buy?")
    print(f"Among {len(frequent):,} customers with at least {MIN_VISITS} monthly visits "
          f"and recorded online orders, {len(low):,} ({len(low) / len(frequent):.0%})")
    print(f"had {MAX_LOW_WEB_ORDERS} or fewer recorded online purchases.")
    print("These frequent visitors also bought less in stores and through the catalog.")
    print("Frequent visitors with few online purchases compared with other frequent visitors")
    show_averages(low, other, (
        (VISITS, "Monthly website visits", ".1f"),
        (WEB, "Recorded online purchases", ".1f"),
        (STORE, "Recorded store purchases", ".1f"),
        (CATALOG, "Recorded catalog purchases", ".1f"),
        ("INCOME", "Recorded income", ",.0f"),
    ))
    low_total, other_total = (
        mean(count for customer in group if (count := purchases(customer)) is not None)
        for group in (low, other)
    )
    print(f"  Across all three channels, recorded purchases averaged "
          f"{low_total:.1f} vs {other_total:.1f}.")
    print("The pattern points to lighter shoppers overall. Lower income may be a clue,")
    print("but the records leave the reason for individual visits or skipped purchases open.")
    print("Visit counts are monthly. Purchase totals are recorded separately, so these")
    print("figures describe groups of shoppers and cannot give a per-visit purchase rate.")


if __name__ == "__main__":
    customers = load_customers()
    campaign_profile(customers)
    browsing_profile(customers)
