"""Compare campaign response and shopping patterns in the marketing CSV."""

import csv
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
FREQUENT_VISITS = 7
FEW_WEB_PURCHASES = 2


def read_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        return [
            {
                name.rstrip("+-"): float(value) if name[0].isupper() else value
                for name, value in row.items()
                if not name.endswith("X") and value.strip() not in {"", "?"}
            }
            for row in csv.DictReader(source)
        ]


def values(customers, field):
    return [customer[field] for customer in customers if field in customer]


def typical(customers, field):
    observed = values(customers, field)
    return f"{median(observed):,.0f}" if observed else "unavailable"


def percent_positive(customers, field):
    observed = values(customers, field)
    if not observed:
        return "unavailable"
    return f"{sum(value > 0 for value in observed) / len(observed):.0%}"


def explain_campaign(customers):
    ignored = [customer for customer in customers if customer.get("RESPONSE") == 0]
    responded = [customer for customer in customers if customer.get("RESPONSE") == 1]
    print("What do customers who ignored the last campaign have in common?")
    if not ignored or not responded:
        print("Both campaign response groups are needed for a comparison.")
        return

    measured = len(ignored) + len(responded)
    print(f"  {len(ignored):,} of {measured:,} customers with a recorded result "
          f"({len(ignored) / measured:.0%}) did not respond.")
    print(f"  Their last purchase was typically {typical(ignored, 'RECENCY')} days "
          f"ago, compared with {typical(responded, 'RECENCY')} days for responders.")
    print(f"  Typical recorded spending was {typical(ignored, 'MNTTOTAL')} "
          f"compared with {typical(responded, 'MNTTOTAL')} for responders.")
    print(f"  {percent_positive(ignored, 'ACCEPTEDCMPOVERALL')} had accepted an "
          f"earlier offer, compared with "
          f"{percent_positive(responded, 'ACCEPTEDCMPOVERALL')} of responders.")
    print("  For the next mailing or call, test prioritizing recent shoppers "
          "and customers who accepted an earlier offer.")


def explain_web_shopping(customers):
    frequent = [
        customer for customer in customers
        if customer.get("NUMWEBVISITSMONTH", 0) >= FREQUENT_VISITS
        and "NUMWEBPURCHASES" in customer
    ]
    few = [customer for customer in frequent
           if customer["NUMWEBPURCHASES"] <= FEW_WEB_PURCHASES]
    more = [customer for customer in frequent
            if customer["NUMWEBPURCHASES"] > FEW_WEB_PURCHASES]

    print("Why do some customers visit the website often but rarely buy online?")
    if not few or not more:
        print("Both online purchase groups are needed for a comparison.")
        return

    print(f"  Among {len(frequent):,} customers with at least {FREQUENT_VISITS} "
          f"monthly visits and a recorded online purchase count, {len(few):,} "
          f"({len(few) / len(frequent):.0%}) had {FEW_WEB_PURCHASES} or fewer "
          "recorded online purchases.")
    print("  Compared with other frequent visitors, these customers typically made "
          f"{typical(few, 'NUMWEBPURCHASES')} vs {typical(more, 'NUMWEBPURCHASES')} "
          f"online purchases, {typical(few, 'NUMSTOREPURCHASES')} vs "
          f"{typical(more, 'NUMSTOREPURCHASES')} in-store purchases, and "
          f"{typical(few, 'NUMCATALOGPURCHASES')} vs "
          f"{typical(more, 'NUMCATALOGPURCHASES')} catalog purchases.")
    print(f"  Their typical income was {typical(few, 'INCOME')} compared with "
          f"{typical(more, 'INCOME')}.")
    print("  Some still shop in-store, but the group buys less across all three "
          "channels. Lower incomes make budget constraints one possible explanation. "
          "The data cannot tell us why individual visitors left without buying.")


def main():
    customers = read_customers()
    explain_campaign(customers)
    print()
    explain_web_shopping(customers)


if __name__ == "__main__":
    main()
