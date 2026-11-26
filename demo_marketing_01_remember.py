"""Print customer priorities and planning groups from the marketing CSV."""

import csv
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
FIELDS = (*CHANNELS, "CUSTOMER_DAYS+", "COMPLAIN-", "RECENCY", "MNTTOTAL", "RESPONSE+")


@dataclass
class Customer:
    line: int
    values: dict

    @property
    def purchases(self):
        counts = [self.values[field] for field in CHANNELS]
        if None not in counts:
            return sum(counts)


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        return [
            Customer(reader.line_num, {
                name: None if row[name] == "?" else int(row[name])
                for name in FIELDS
            })
            for row in reader
        ]


def response_summary(customers):
    known = [c.values["RESPONSE+"] for c in customers if c.values["RESPONSE+"] is not None]
    if not known:
        return "no recorded campaign responses"
    positive = known.count(1)
    return f"{positive}/{len(known)} responded to the last campaign ({positive / len(known):.1%})"


def percentile(sorted_values, value):
    # Give customers with the same value the same rank.
    return (bisect_left(sorted_values, value) + bisect_right(sorted_values, value)) / (
        2 * len(sorted_values)
    )


def print_priorities(customers):
    print("1. Who are our best customers?")
    eligible = [
        c for c in customers
        if c.purchases is not None and c.values["CUSTOMER_DAYS+"] is not None
    ]
    if not eligible:
        print("There are no customers with both purchase counts and tenure on record.")
        return

    purchases = sorted(c.purchases for c in eligible)
    tenure = sorted(c.values["CUSTOMER_DAYS+"] for c in eligible)
    purchase_cutoff = quantiles(purchases, method="inclusive")[2] if len(purchases) > 1 else purchases[0]
    tenure_cutoff = quantiles(tenure, method="inclusive")[2] if len(tenure) > 1 else tenure[0]

    best = [
        c for c in eligible if c.values["COMPLAIN-"] == 0
        and c.purchases >= purchase_cutoff and c.values["CUSTOMER_DAYS+"] >= tenure_cutoff
    ]
    best.sort(key=lambda c: (
        -(percentile(purchases, c.purchases) + percentile(tenure, c.values["CUSTOMER_DAYS+"])),
        c.values["RESPONSE+"] != 1,
        c.line,
    ))
    print(f"{len(best):,} of {len(customers):,} customers meet all three criteria.")
    print(f"At least {purchase_cutoff:g} purchases across web, catalog and store,")
    print(f"at least {tenure_cutoff:g} days as a customer, and no recorded complaint.")
    print(f"The purchase and tenure cutoffs are the upper quartiles. Overall, {response_summary(customers)}.")
    print(f"Among these customers, {response_summary(best)}.")
    print(f"First {min(15, len(best))} to review for outreach, ranked by purchase frequency")
    print("and tenure equally, with past responders first when scores tie.")
    print("The file has no customer IDs, so use the CSV line numbers to locate records.")
    print(f"{'CSV line':>8}  {'Purchases':>9}  {'Tenure (days)':>13}  Last campaign response")
    for c in best[:15]:
        response = {0: "No", 1: "Yes", None: "Unknown"}[c.values["RESPONSE+"]]
        print(f"{c.line:>8}  {c.purchases:>9}  {c.values['CUSTOMER_DAYS+']:>13}  {response}")
    print("Start with a small outreach test. Past response is a guide for planning the test.")


SEGMENTS = {
    "Frequent store shoppers": "Test a mailed in-store offer.",
    "Frequent web shoppers": "Use online offers and save mail and phone for other groups.",
    "Frequent catalog shoppers": "Test a catalog mailing. Reserve calls for a small follow-up test.",
    "Recent light shoppers": "Try a low-cost offer to encourage their next purchase.",
    "Less recent light shoppers": "Hold back paid outreach unless a small win-back test pays off.",
    "Incomplete shopping records": "Check the missing purchase or recency data before targeting.",
}


def segment(customer, frequent_cutoff, recent_cutoff):
    if customer.purchases is None:
        return "Incomplete shopping records"
    if customer.purchases >= frequent_cutoff:
        web, catalog, store = (customer.values[field] for field in CHANNELS)
        if store >= max(web, catalog):
            return "Frequent store shoppers"
        if web >= catalog:
            return "Frequent web shoppers"
        return "Frequent catalog shoppers"

    recency = customer.values["RECENCY"]
    if recency is None:
        return "Incomplete shopping records"
    if recency <= recent_cutoff:
        return "Recent light shoppers"
    return "Less recent light shoppers"


def print_segments(customers):
    print("\n2. What customer types can we plan for?")
    purchase_counts = [c.purchases for c in customers if c.purchases is not None]
    recencies = [c.values["RECENCY"] for c in customers if c.values["RECENCY"] is not None]
    frequent_cutoff = median(purchase_counts) if purchase_counts else 0
    recent_cutoff = median(recencies) if recencies else 0
    groups = {name: [] for name in SEGMENTS}
    for customer in customers:
        groups[segment(customer, frequent_cutoff, recent_cutoff)].append(customer)

    print(f"Frequent shoppers made at least {frequent_cutoff:g} purchases (the median).")
    print("They are grouped by their most-used purchase channel, with ties going to store,")
    print(f"then web. Light shoppers are recent if their last purchase was within {recent_cutoff:g} days.")
    for name, action in SEGMENTS.items():
        members = groups[name]
        if not members:
            continue
        spend = [c.values["MNTTOTAL"] for c in members if c.values["MNTTOTAL"] is not None]
        spend_summary = f"median recorded spend {median(spend):,.0f}" if spend else "spend unavailable"
        print(f"\n{name} — {len(members):,} customers ({len(members) / len(customers):.1%})")
        print(f"  {spend_summary.capitalize()}. Last campaign: {response_summary(members)}.")
        print(f"  {action}")


def main():
    customers = read_customers()
    print(f"Customer outreach priorities | {len(customers):,} records\n")
    print_priorities(customers)
    print_segments(customers)


if __name__ == "__main__":
    main()
