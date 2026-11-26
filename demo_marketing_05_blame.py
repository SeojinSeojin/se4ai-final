"""Compare campaign response and buying behavior in the marketing data."""

import csv
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PAST_CAMPAIGNS = tuple(f"ACCEPTEDCMP{number}" for number in range(1, 6))
PURCHASE_CHANNELS = ("NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES")
FREQUENT_VISITS = 7
FEW_WEB_PURCHASES = 2


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        columns = [
            (index, name.rstrip("+-"), name[0].isupper())
            for index, name in enumerate(next(reader))
            if not name.endswith("X")
        ]
        for row in reader:
            if not row:
                continue
            customer = {}
            for index, name, numeric in columns:
                value = row[index].strip()
                if value in ("?", ""):
                    customer[name] = None
                else:
                    customer[name] = float(value) if numeric else value
            yield customer


def combined_value(customer, columns, combine):
    values = [customer[column] for column in columns]
    if all(value is not None for value in values):
        return combine(values)
    return None


def middle(values):
    known = [value for value in values if value is not None]
    return f"{median(known):,.2f}".rstrip("0").rstrip(".") if known else "unavailable"


def percentage(values):
    known = [value for value in values if value is not None]
    return f"{sum(known) / len(known):.1%}" if known else "unavailable"


def compare(label, first, second, measure, summarize=middle):
    left = summarize(measure(customer) for customer in first)
    right = summarize(measure(customer) for customer in second)
    print(f"  {label} — {left} vs. {right}")


def campaign_answer(customers):
    nonresponders = [customer for customer in customers if customer["RESPONSE"] == 0]
    responders = [customer for customer in customers if customer["RESPONSE"] == 1]
    print("1. What do customers who ignored the last campaign have in common?")
    print(f"   {len(nonresponders):,} of {len(nonresponders) + len(responders):,} "
          "customers with a recorded response did not accept the offer.")
    print(f"   Comparing nonresponders with the {len(responders):,} who accepted:")
    compare("Accepted at least one earlier offer", nonresponders, responders,
            lambda customer: combined_value(customer, PAST_CAMPAIGNS, any), percentage)
    compare("Typical days since last purchase", nonresponders, responders,
            lambda customer: customer["RECENCY"])
    compare("Typical purchases across web, catalog, and store", nonresponders, responders,
            lambda customer: combined_value(customer, PURCHASE_CHANNELS, sum))
    print("   Nonresponders had a weaker track record with earlier offers and "
          "had gone longer since their last purchase.")


def website_answer(customers):
    frequent = [
        customer for customer in customers
        if customer["NUMWEBVISITSMONTH"] is not None
        and customer["NUMWEBVISITSMONTH"] >= FREQUENT_VISITS
        and customer["NUMWEBPURCHASES"] is not None
    ]
    few = [customer for customer in frequent
           if customer["NUMWEBPURCHASES"] <= FEW_WEB_PURCHASES]
    more = [customer for customer in frequent
            if customer["NUMWEBPURCHASES"] > FEW_WEB_PURCHASES]
    print("\n2. Why do some frequent website visitors hardly ever buy?")
    print(f"   Among {len(frequent):,} customers with {FREQUENT_VISITS} or more monthly "
          f"visits and known web purchases, {len(few):,} recorded "
          f"{FEW_WEB_PURCHASES} or fewer web purchases.")
    print(f"   Comparing those customers with the {len(more):,} frequent visitors "
          "who bought online more often:")
    for label, column in (
        ("Typical monthly website visits", "NUMWEBVISITSMONTH"),
        ("Typical web purchases", "NUMWEBPURCHASES"),
        ("Typical store purchases", "NUMSTOREPURCHASES"),
        ("Typical catalog purchases", "NUMCATALOGPURCHASES"),
        ("Typical reported income", "INCOME"),
    ):
        compare(label, few, more, lambda customer: customer[column])
    print("   The light online buyers also made fewer store and catalog purchases "
          "and reported lower incomes. The group appears to buy less across channels.")
    print("   Visits and purchases are separate counts. The file cannot tell us "
          "what visitors came to do or what stopped them from buying.")


def main():
    customers = list(read_customers())
    campaign_answer(customers)
    website_answer(customers)


if __name__ == "__main__":
    main()
