"""Find the closest observed comparisons for two outreach questions."""

from pathlib import Path
from statistics import median

import ezr
from demo_marketing_02_guess import SIGNUP_FIELDS
from demo_marketing_04_flow import PURCHASES


LABELS = {
    "INCOME": "Income",
    "AGE": "Age (years)",
    "KIDHOME": "Children at home",
    "TEENHOME": "Teens at home",
    "CUSTOMER_DAYS+": "Time as a customer (days)",
    "RECENCY": "Days since last purchase",
}


def show_matches(source, fields, customers, peers, outcome):
    if not customers or not peers:
        print("  There are too few eligible records to make this comparison.")
        return

    indices = [source.names.index(field) for field in fields]

    def profile(record):
        number, row, purchases, _ = record
        return [number, *(row[i] for i in indices), *purchases]

    left = [profile(record) for record in customers]
    right = [profile(record) for record in peers]
    labels = [LABELS[field] for field in fields]
    if len(left[0]) > len(indices) + 1:
        labels.append("Total purchases")
    header = ["RecordX", *(f"Measure{i}" for i in range(len(labels)))]
    table = ezr.Tbl([header, *left, *right])

    matches = []
    for customer in left:
        distance, _, peer = min(
            (ezr.xdist(table, customer, peer), peer[0], peer) for peer in right
        )
        matches.append((distance, customer, peer))

    exact = sum(distance == 0 and customer[1:] == peer[1:]
                for distance, customer, peer in matches)
    _, customer, peer = min(matches)
    records = {record[0]: record for record in (*customers, *peers)}
    print(f"  Matched {len(left):,} customers to their closest peers among {len(right):,} "
          "eligible shoppers. A peer can match more than once.")
    print(f"  {exact:,} customers had an identical match on every measure below.")
    print(f"  Closest example, customer record {customer[0]:,} and peer record {peer[0]:,}")
    print(f"    {outcome(records[customer[0]])} versus {outcome(records[peer[0]])}.")
    print("  Matching measures, shown as customer versus peer")
    for label, a, b in zip(labels, customer[1:], peer[1:]):
        first, second = (f"{value:,g}" if value != "?" else "unknown" for value in (a, b))
        print(f"    {label} — {first} versus {second}")
    print("  Across all closest matches, the median gaps were "
          + ", ".join(
              f"{median(gaps):,g} for {label.lower()}"
              for index, label in enumerate(labels, start=1)
              if (gaps := [abs(a[index] - b[index]) for _, a, b in matches
                           if "?" not in (a[index], b[index])])
          ) + ".")


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    recency, response, deals, *channels = map(
        source.names.index, ("RECENCY", "RESPONSE+", "NUMDEALSPURCHASES+", *PURCHASES)
    )
    fields = (*sorted(SIGNUP_FIELDS), "CUSTOMER_DAYS+")
    inactive, responders, discount, full_price = [], [], [], []
    for number, row in enumerate(source.rows, start=1):
        if row[recency] != "?" and row[recency] > 60 and row[response] in (0, 1):
            group = responders if row[response] else inactive
            group.append((number, row, (), row[response]))

        counts = [row[i] for i in channels]
        deal_count = row[deals]
        if "?" in (*counts, deal_count):
            continue
        total = sum(counts)
        if total > 0 and 0 <= deal_count <= total and 2 * deal_count != total:
            group = discount if 2 * deal_count > total else full_price
            group.append((number, row, (total,), deal_count))

    print("Record numbers count customer rows from 1, excluding the header.")
    print("What differs between inactive customers and similar customers who still respond?")
    print("  Both groups last bought more than 60 days ago. Peers accepted the recorded offer.")
    show_matches(
        source, (*fields, "RECENCY"), inactive, responders,
        lambda record: "Accepted the offer" if record[-1] else "Skipped the offer",
    )

    print("\nWhat differs between mostly discount and mostly full-price shoppers?")
    print("  Mostly means more than half of purchases. Purchases without a recorded deal")
    print("  count as full-price purchases. The total covers store, web and catalog.")
    show_matches(
        source, fields, discount, full_price,
        lambda record: f"{record[-1]} of {record[-2][0]} purchases used a deal",
    )
    print("\nThe matches describe past shopping and offer responses.")


if __name__ == "__main__":
    main()
