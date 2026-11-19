"""Compare customer groups in the retailer's marketing data."""

import csv
from pathlib import Path
from statistics import median


DATA_PATH = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PRIOR_CAMPAIGNS = tuple(f"ACCEPTEDCMP{i}" for i in range(1, 6))
VISITS = "NUMWEBVISITSMONTH"
WEB = "NUMWEBPURCHASES"
STORE = "NUMSTOREPURCHASES"
CATALOG = "NUMCATALOGPURCHASES"
FREQUENT_VISITS = 7
FEW_WEB_PURCHASES = 2


def read_customers(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        for record in csv.DictReader(source):
            customer = {}
            for header, value in record.items():
                name = header.strip()
                if name.endswith("X"):
                    continue
                value = value.strip()
                if value in {"", "?"}:
                    parsed = None
                elif name[0].isupper():
                    parsed = float(value)
                else:
                    parsed = value
                customer[name.rstrip("+-")] = parsed
            yield customer


def typical(customers, field):
    values = [customer[field] for customer in customers if customer[field] is not None]
    return f"{median(values):,.5g}" if values else "unavailable"


def prior_acceptance(customers):
    histories = [tuple(customer[field] for field in PRIOR_CAMPAIGNS) for customer in customers]
    accepted = sum(1 in history for history in histories)
    known = accepted + sum(all(value == 0 for value in history) for history in histories)
    return f"{accepted / known:.0%} ({accepted:,} of {known:,})" if known else "unavailable"


def show_comparison(first, second, measures):
    print("  Each line compares the two groups in the order shown.")
    print("  Amounts and counts below are medians unless shown as percentages.")
    for label, field in measures:
        print(f"  - {label}: {typical(first, field)} vs {typical(second, field)}.")


def explain_campaign(customers):
    print("What do the customers who ignored our last campaign have in common?")
    ignored = [customer for customer in customers if customer["RESPONSE"] == 0]
    responded = [customer for customer in customers if customer["RESPONSE"] == 1]
    if not ignored or not responded:
        print("  There aren't enough recorded responses to compare the two groups.")
        return

    known = len(ignored) + len(responded)
    print(f"  {len(ignored):,} of {known:,} customers with a recorded response "
          f"({len(ignored) / known:.0%}) did not accept the last offer.")
    print(f"  Comparing {len(ignored):,} non-responders with {len(responded):,} responders:")
    show_comparison(ignored, responded, (
        ("Days since last purchase", "RECENCY"),
        ("Total recorded spending", "MNTTOTAL"),
    ))
    print(f"  - Accepted at least one of the five earlier offers: "
          f"{prior_acceptance(ignored)} vs {prior_acceptance(responded)}.")
    print("  Non-responders had bought less recently, spent less, and accepted "
          "earlier offers less often. Recent buyers and past responders are "
          "reasonable groups to test first with a limited contact budget.")


def explain_browsing(customers):
    print("Why do some people visit the website a lot but hardly ever buy?")
    frequent = [
        customer for customer in customers
        if customer[VISITS] is not None and customer[VISITS] >= FREQUENT_VISITS
        and customer[WEB] is not None
    ]
    few = [customer for customer in frequent if customer[WEB] <= FEW_WEB_PURCHASES]
    more = [customer for customer in frequent if customer[WEB] > FEW_WEB_PURCHASES]
    if not few or not more:
        print("  There aren't enough frequent visitors with known purchase counts to compare.")
        return

    print(f"  Among {len(frequent):,} customers with at least {FREQUENT_VISITS} website visits "
          f"in the recorded month, {len(few):,} ({len(few) / len(frequent):.0%}) "
          f"had {FEW_WEB_PURCHASES} or fewer recorded web purchases.")
    print(f"  Comparing those {len(few):,} customers with the {len(more):,} frequent "
          "visitors who bought online more often:")
    show_comparison(few, more, (
        ("Web purchases", WEB),
        ("Store purchases", STORE),
        ("Catalog purchases", CATALOG),
        ("Total recorded spending", "MNTTOTAL"),
        ("Household income", "INCOME"),
    ))
    print("  Some shopping happens in stores, but purchases and spending are lower "
          "overall in this group. Lower income makes price sensitivity plausible. "
          "These records lack visit-level details, so they cannot tell us whether "
          "price, browsing intent, or checkout problems explain the gap.")
    print("  The visit count covers one month. The purchase counts are reported "
          "as recorded, so these figures do not measure per-visit conversion.")


def main():
    customers = list(read_customers(DATA_PATH))
    explain_campaign(customers)
    print()
    explain_browsing(customers)


if __name__ == "__main__":
    main()
