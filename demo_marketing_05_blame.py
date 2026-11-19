"""Describe campaign nonresponse and low web purchasing in the retailer data."""

import csv
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
VISITS = "NUMWEBVISITSMONTH"
WEB = "NUMWEBPURCHASES"
STORE = "NUMSTOREPURCHASES"
CATALOG = "NUMCATALOGPURCHASES"


def load_customers(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        headers = [name.strip() for name in next(reader)]
        columns = [
            (index, header.rstrip("+-"), header[0].isupper())
            for index, header in enumerate(headers)
            if not header.endswith("X")
        ]
        customers = []
        for row in reader:
            if not row or not any(cell.strip() for cell in row):
                continue
            customer = {}
            for index, name, numeric in columns:
                value = row[index].strip()
                if value in ("", "?"):
                    customer[name] = None
                else:
                    customer[name] = float(value) if numeric else value
            customers.append(customer)
        return customers


def typical(customers, field):
    values = [customer[field] for customer in customers if customer[field] is not None]
    return f"{median(values):,.1f}".removesuffix(".0") if values else "unavailable"


def share(count, total):
    return f"{count / total:.0%}" if total else "unavailable"


def prior_offer_share(customers):
    records = [
        customer["ACCEPTEDCMPOVERALL"]
        for customer in customers
        if customer["ACCEPTEDCMPOVERALL"] is not None
    ]
    return share(sum(count > 0 for count in records), len(records))


def describe_campaign(customers):
    ignored = [customer for customer in customers if customer["RESPONSE"] == 0]
    responded = [customer for customer in customers if customer["RESPONSE"] == 1]
    print("What do customers who ignored the last campaign have in common?")
    print(
        f"  {len(ignored):,} of {len(ignored) + len(responded):,} customers with a "
        f"recorded response did not accept the offer "
        f"({share(len(ignored), len(ignored) + len(responded))})."
    )
    print(
        f"  {prior_offer_share(ignored)} had accepted an earlier offer, compared "
        f"with {prior_offer_share(responded)} of last-campaign responders."
    )
    print(
        f"  Their median total spend was {typical(ignored, 'MNTTOTAL')}, compared "
        f"with {typical(responded, 'MNTTOTAL')} for responders. Their last purchase "
        f"was a median of {typical(ignored, 'RECENCY')} days ago, compared with "
        f"{typical(responded, 'RECENCY')} days for responders."
    )
    print(
        "  For a small mail or phone test, start with recent shoppers who have "
        "accepted an offer before. A holdout group can show whether contacting "
        "them generates extra sales."
    )


def describe_web(customers):
    frequent = [
        customer for customer in customers
        if customer[VISITS] is not None and customer[VISITS] >= 7
        and customer[WEB] is not None
    ]
    low = [customer for customer in frequent if customer[WEB] <= 2]
    other = [customer for customer in frequent if customer[WEB] > 2]
    print("\nWhy do some customers visit the website a lot but hardly ever buy?")
    print(
        f"  Among {len(frequent):,} customers with at least 7 visits in a month "
        f"and a recorded online purchase count, {len(low):,} "
        f"({share(len(low), len(frequent))}) had at most 2 recorded online purchases."
    )
    print("  Median recorded figures for these two groups of frequent visitors")
    print(f"    {'':22} {'0–2 online buys':>15} {'3+ online buys':>15}")
    for label, field in (
        ("Monthly web visits", VISITS),
        ("Online purchases", WEB),
        ("Store purchases", STORE),
        ("Catalog purchases", CATALOG),
        ("Total spend", "MNTTOTAL"),
    ):
        print(f"    {label:22} {typical(low, field):>15} {typical(other, field):>15}")
    print(
        "  Some low-online buyers still buy in stores. As a group, they also "
        "spend less and buy less through stores and catalogs than frequent "
        "visitors who buy online more often. Shopping around online is one "
        "possible explanation. The data record visits and purchases separately "
        "and cannot tell us what customers did on a visit or why they left."
    )


def main():
    customers = load_customers(DATA)
    describe_campaign(customers)
    describe_web(customers)
    print(
        "\nThe records show purchasing and campaign response. "
        "They do not show who stayed after the campaign."
    )


if __name__ == "__main__":
    main()
