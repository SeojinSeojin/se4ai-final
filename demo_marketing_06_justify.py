"""Explain sample contact decisions using historical campaign responses."""

import csv
from pathlib import Path
from random import Random
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
NEIGHBOR_COUNT = 20

# Use one measure per aspect of the customer's shopping history.
FEATURES = {
    "RECENCY": ("days since last purchase", ""),
    "MNTTOTAL": ("total recorded spending", ""),
    "NUMSTOREPURCHASES+": ("store purchases", ""),
    "CUSTOMER_DAYS+": ("time as a customer", "days"),
}


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        return [
            (number, {
                name: (None if value == "?" else
                       float(value) if name[0].isupper() else value)
                for name, value in record.items() if not name.endswith("X")
            })
            for number, record in enumerate(csv.DictReader(source), start=1)
        ]


def distance_scales(history):
    scales = {}
    for name in FEATURES:
        values = sorted(row[name] for _, row in history if row[name] is not None)
        if values:
            scale = values[3 * len(values) // 4] - values[len(values) // 4]
            scales[name] = scale or values[-1] - values[0] or 1
    return scales


def similar_customers(customer, history, scales):
    nearby = []
    for number, other in history:
        differences = [
            abs(customer[name] - other[name]) / scale
            for name, scale in scales.items()
            if customer[name] is not None and other[name] is not None
        ]
        # Require most of the profile to be available in both records.
        if len(differences) >= 3:
            nearby.append((sum(differences) / len(differences), number, other))
    return sorted(nearby)[:NEIGHBOR_COUNT]


def profile(customer):
    parts = []
    for name, (label, unit) in FEATURES.items():
        value = customer[name]
        formatted = "unknown" if value is None else f"{value:,.0f} {unit}".rstrip()
        parts.append(f"{label}: {formatted}")
    return ", ".join(parts)


def main():
    customers = load_customers()
    Random(42).shuffle(customers)
    split = len(customers) * 4 // 5
    history = [(number, row) for number, row in customers[:split]
               if row[RESPONSE] in (0, 1)]
    scales = distance_scales(history)
    typical = {name: median(row[name] for _, row in history if row[name] is not None)
               for name in scales}
    baseline = sum(row[RESPONSE] == 1 for _, row in history) / len(history)

    ranked = []
    for number, row in customers[split:]:
        neighbors = similar_customers(row, history, scales)
        if len(neighbors) == NEIGHBOR_COUNT:
            responses = sum(other[RESPONSE] == 1 for _, _, other in neighbors)
            ranked.append((responses, number, row, neighbors))
    ranked.sort(key=lambda candidate: (-candidate[0], candidate[1]))

    print("Contact priorities for Sam")
    print("Customer numbers are record positions in the CSV, starting at 1 after the header.")
    print(f"Across {len(history):,} historical customers, {baseline:.0%} responded.")
    print("For each candidate, I look at the 20 closest historical customers by")
    print("purchase recency, spending, store purchases and time as a customer.")
    print("I rank candidates by how many of those 20 responded, breaking ties by record number.")
    print("Shopping history and time as a customer give context. The data measures")
    print("campaign response and does not track future purchases or whether customers stay.")

    responses, number, row, neighbors = ranked[0]
    print(f"\nCONTACT FIRST — Customer {number} (highest priority in this sample)")
    print(f"  {profile(row)}.")
    print(f"  {responses} of the {NEIGHBOR_COUNT} closest customers responded.")
    print("  The five closest historical customers:")
    for _, other_number, other in neighbors[:5]:
        outcome = "responded" if other[RESPONSE] == 1 else "did not respond"
        print(f"  Customer {other_number} {outcome}. {profile(other)}.")

    responses, number, row, _ = ranked[-1]
    print(f"\nSKIP ON A TIGHT BUDGET — Customer {number} (lowest priority in this sample)")
    print(f"  {profile(row)}.")
    print(f"  Historical medians for comparison: {profile(typical)}.")
    print(f"  {responses} of the {NEIGHBOR_COUNT} closest customers responded.")
    print("  With limited mail and phone funds, spend them first on customers")
    print("  whose shopping profiles have a stronger record of campaign response.")


if __name__ == "__main__":
    main()
