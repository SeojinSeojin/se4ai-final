"""Identify loyal frequent buyers and summarize customer groups for Sam."""

import csv
from bisect import bisect_left, bisect_right
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PURCHASE_CHANNELS = (
    "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"
)


def read_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        columns = next(reader)
        for record, values in enumerate(reader, start=1):
            fields = {}
            for name, value in zip(columns, values):
                value = value.strip()
                if not name.endswith("X"):
                    fields[name] = (
                        None if value in {"", "?"}
                        else float(value) if name[0].isupper()
                        else value
                    )
            channels = [fields[name] for name in PURCHASE_CHANNELS]
            fields["purchases"] = None if None in channels else sum(channels)
            fields["record"] = record
            yield fields


def percentile(value, ordered):
    """Give ties the same percentile using the midpoint of their ranks."""
    return (bisect_left(ordered, value) + bisect_right(ordered, value)) / (
        2 * len(ordered)
    )


def print_shortlist(customers):
    eligible = [
        c for c in customers if c["COMPLAIN-"] == 0
        and c["CUSTOMER_DAYS+"] is not None and c["purchases"] is not None
    ]
    print("1. Who are our best customers?")
    print("The shortlist requires zero recorded complaints and gives equal weight")
    print("to tenure and purchase count, using each customer's standing among eligible buyers.")
    print("Purchase count adds web, catalog and store orders. Deal purchases are")
    print("shown separately in the source and aren't added as a fourth channel.")
    if not eligible:
        print("No customers have the information needed to qualify.")
        return

    tenures = sorted(c["CUSTOMER_DAYS+"] for c in eligible)
    purchases = sorted(c["purchases"] for c in eligible)

    def rank(c):
        score = percentile(c["CUSTOMER_DAYS+"], tenures) + percentile(
            c["purchases"], purchases
        )
        recency = c["RECENCY"] if c["RECENCY"] is not None else float("inf")
        return -score, recency, c["record"]

    print(f"Top {min(10, len(eligible))} of {len(eligible):,} eligible customers.")
    print("Record numbers count data rows starting at 1, excluding the header,")
    print("and can be matched to the original customer list. More recent purchases break ties.")
    print(f"{'Record':>6}  {'Tenure (days)':>13}  {'Orders':>6}  "
          f"{'Days since buy':>14}  {'Prior response':>14}")
    for c in sorted(eligible, key=rank)[:10]:
        response = {0: "No", 1: "Yes"}.get(c["RESPONSE+"], "Unknown")
        recency = "Unknown" if c["RECENCY"] is None else f"{c['RECENCY']:g}"
        print(f"{c['record']:6d}  {c['CUSTOMER_DAYS+']:13.0f}  "
              f"{c['purchases']:6.0f}  {recency:>14}  {response:>14}")


def print_segments(customers):
    print("\n2. What types of customers do we have?")
    usable = [
        c for c in customers if c["purchases"] is not None and c["RECENCY"] is not None
    ]
    if not usable:
        print("No customers have both purchase count and last purchase date information.")
        return
    purchase_cutoff = median(c["purchases"] for c in usable)
    recency_cutoff = median(c["RECENCY"] for c in usable)
    groups = {
        (True, True): ("Active regulars", "Start with a targeted grocery or wine offer."),
        (True, False): ("Lapsed regulars", "Test a small win-back mailing before using phone budget."),
        (False, True): ("Recent occasional shoppers", "Use a low-cost offer to encourage a repeat shop."),
        (False, False): ("Quiet occasional shoppers", "Give these customers the lowest mail and phone priority."),
    }
    members = {key: [] for key in groups}
    for c in usable:
        key = c["purchases"] >= purchase_cutoff, c["RECENCY"] <= recency_cutoff
        members[key].append(c)

    print(f"Regulars made at least {purchase_cutoff:g} orders. Recent shoppers bought")
    print(f"within {recency_cutoff:g} days of the snapshot. Both cutoffs are dataset medians.")
    print("Prior campaign response rates describe past behavior. Use them to plan")
    print("a small test and measure new responses before expanding the budget.")
    for key, (name, action) in groups.items():
        group = members[key]
        responses = [c["RESPONSE+"] for c in group if c["RESPONSE+"] in (0, 1)]
        positive = responses.count(1)
        response = (
            f"{positive / len(responses):.1%} ({positive}/{len(responses)})"
            if responses else "unavailable"
        )
        print(f"\n{name} — {len(group):,} customers ({len(group) / len(customers):.1%})")
        print(f"  Prior campaign response: {response}. {action}")
    missing = len(customers) - len(usable)
    if missing:
        print(f"\n{missing:,} customers are unclassified because purchase count or recency is missing.")


def main():
    customers = list(read_customers())
    print(f"Customer priorities for Sam ({len(customers):,} customer records)\n")
    print_shortlist(customers)
    print_segments(customers)


if __name__ == "__main__":
    main()
