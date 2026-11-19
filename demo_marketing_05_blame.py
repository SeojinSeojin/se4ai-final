"""Describe last-campaign nonresponders and frequent visitors who buy little online."""

import csv
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
MIN_VISITS = 7
MAX_WEB_PURCHASES = 2


def read_customers(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        headers = [header.strip() for header in next(reader)]
        columns = [
            (index, header.rstrip("+-"), header[0].isupper())
            for index, header in enumerate(headers)
            if not header.endswith("X")
        ]
        for row in reader:
            if not row:
                continue
            customer = {}
            for index, name, numeric in columns:
                value = row[index].strip()
                customer[name] = (
                    None if value == "?" else float(value) if numeric else value
                )
            yield customer


def observed(customers, column):
    return [row[column] for row in customers if row[column] is not None]


def typical(customers, column):
    values = observed(customers, column)
    if not values:
        return "unavailable"
    result = median(values)
    return f"{result:,.0f}" if result == int(result) else f"{result:,.1f}"


def share_with_any(customers, column):
    values = observed(customers, column)
    return f"{sum(value > 0 for value in values) / len(values):.0%}" if values else "unavailable"


def compare(groups, measures):
    for label, column, summarize in measures:
        first, second = (summarize(group, column) for group in groups)
        print(f"  {label}: {first} vs {second}")


def main():
    customers = list(read_customers(DATA))
    ignored = [row for row in customers if row["RESPONSE"] == 0]
    responded = [row for row in customers if row["RESPONSE"] == 1]

    print("1. What do customers who ignored the last campaign have in common?")
    print(
        f"Among customers with a recorded response, {len(ignored):,} did not "
        f"respond and {len(responded):,} responded."
    )
    print("Nonresponders had bought less recently, spent less and seldom accepted earlier offers.")
    print("Nonresponders vs responders:")
    compare((ignored, responded), [
        ("Accepted at least one earlier campaign", "ACCEPTEDCMPOVERALL", share_with_any),
        ("Median days since last purchase", "RECENCY", typical),
        ("Median recorded spending", "MNTTOTAL", typical),
    ])
    print(
        "For a limited mail and phone budget, consider testing a first wave "
        "with recent shoppers who have accepted offers before."
    )

    frequent_visitors = [
        row for row in customers
        if row["NUMWEBVISITSMONTH"] is not None
        and row["NUMWEBVISITSMONTH"] >= MIN_VISITS
        and row["NUMWEBPURCHASES"] is not None
    ]
    low_buyers = [row for row in frequent_visitors if row["NUMWEBPURCHASES"] <= MAX_WEB_PURCHASES]
    other_buyers = [row for row in frequent_visitors if row["NUMWEBPURCHASES"] > MAX_WEB_PURCHASES]

    print("\n2. Why do some people visit the website a lot but hardly ever buy?")
    print(
        f"Of {len(frequent_visitors):,} customers with {MIN_VISITS}+ monthly website "
        f"visits and a recorded web purchase count, {len(low_buyers):,} made "
        f"{MAX_WEB_PURCHASES} or fewer recorded web purchases."
    )
    print("Frequent visitors with fewer web purchases vs other frequent visitors:")
    compare((low_buyers, other_buyers), [
        ("Median monthly website visits", "NUMWEBVISITSMONTH", typical),
        ("Median web purchases", "NUMWEBPURCHASES", typical),
        ("Median store purchases", "NUMSTOREPURCHASES", typical),
        ("Median catalog purchases", "NUMCATALOGPURCHASES", typical),
        ("Median recorded spending", "MNTTOTAL", typical),
        ("Median reported income", "INCOME", typical),
    ])
    print(
        "They also buy less in stores and through the catalog. Lower income and "
        "lower spending across channels suggest budget may play a role. "
        "The data cannot tell us why individuals browse or whether they had "
        "trouble checking out."
    )


if __name__ == "__main__":
    main()
