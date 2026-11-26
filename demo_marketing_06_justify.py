"""Explain which customers to prioritize using past campaign responses."""

import csv
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
NEIGHBOR_COUNT = 9

# One measure per aspect of the relationship keeps related fields from
# receiving multiple votes in the distance calculation.
PROFILE_FIELDS = {
    "RECENCY": "days since last purchase",
    "MNTTOTAL": "total recorded spend",
    "CUSTOMER_DAYS+": "days as a customer",
    "ACCEPTEDCMPOVERALL": "earlier campaigns accepted",
}


@dataclass(frozen=True)
class Customer:
    record: int
    profile: tuple
    responded: bool


def parse_value(name, value):
    if value == "?":
        return None
    return float(value) if name[0].isupper() else value


def load_customers():
    customers = []
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for record, row in enumerate(csv.DictReader(source), start=1):
            response = parse_value(RESPONSE, row[RESPONSE])
            if response in (0, 1):
                profile = tuple(parse_value(name, row[name]) for name in PROFILE_FIELDS)
                customers.append(Customer(record, profile, bool(response)))
    return customers


def split_customers(customers):
    """Keep identical profiles on the same side of the demonstration split."""
    groups = {}
    for customer in customers:
        groups.setdefault(customer.profile, []).append(customer)
    profiles = list(groups)
    Random(42).shuffle(profiles)
    cutoff = int(len(profiles) * 0.8)
    history = [customer for profile in profiles[:cutoff] for customer in groups[profile]]
    examples = [groups[profile][0] for profile in profiles[cutoff:]]
    return history, examples


def profile_scales(history):
    scales = []
    for column in zip(*(customer.profile for customer in history)):
        values = sorted(value for value in column if value is not None)
        # Use the central 90% so an extreme value cannot flatten the scale.
        last = len(values) - 1
        spread = values[int(last * 0.95)] - values[int(last * 0.05)] if values else 0
        scales.append(spread or 1)
    return scales


def distance(first, second, scales):
    return sum(
        min(abs(left - right) / scale, 1)
        if left is not None and right is not None else 1
        for left, right, scale in zip(first.profile, second.profile, scales)
    ) / len(scales)


def closest_customers(customer, history, scales):
    ordered = sorted(history, key=lambda past: (distance(customer, past, scales), past.record))
    neighbors = []
    seen = set()
    for past in ordered:
        if past.profile not in seen:
            neighbors.append(past)
            seen.add(past.profile)
            if len(neighbors) == NEIGHBOR_COUNT:
                break
    return neighbors


def display(value):
    return "unknown" if value is None else f"{value:,g}"


def describe(customer):
    return ", ".join(
        f"{display(value)} {label}"
        for label, value in zip(PROFILE_FIELDS.values(), customer.profile)
    )


def main():
    history, examples = split_customers(load_customers())
    scales = profile_scales(history)
    decisions = []
    for customer in examples:
        neighbors = closest_customers(customer, history, scales)
        yes = sum(past.responded for past in neighbors)
        decisions.append((yes, customer, neighbors))

    # Choose clear examples based on their neighbors, without looking at the
    # examples' own campaign outcomes.
    low_yes, low, low_neighbors = min(decisions, key=lambda decision: decision[0])
    high_yes, high, high_neighbors = max(decisions, key=lambda decision: decision[0])

    print("Where to spend the next mail and phone budget")
    print("Give priority to customers when most of their nine closest historical")
    print("matches responded. Compare purchase recency, spend, time as a customer,")
    print("and earlier offers accepted. Record numbers count data rows after the header.")
    print("Spend and time as a customer describe past behavior. The campaign")
    print("results give evidence about response, while future buying and retention")
    print("are unknown.")
    print()
    print(f"SKIP FOR THIS CAMPAIGN — record {low.record}")
    print(f"  Customer profile: {describe(low)}.")
    print(f"  Only {low_yes} of {len(low_neighbors)} similar customers responded.")
    for index, label in enumerate(PROFILE_FIELDS.values()):
        values = [
            past.profile[index] for past in low_neighbors
            if not past.responded and past.profile[index] is not None
        ]
        if low.profile[index] is not None and values:
            print(f"  {label.capitalize()}: {display(low.profile[index])} for this customer,"
                  f" versus {display(median(values))} for the typical match who did not respond.")
    print("  With a limited budget, put this contact behind stronger candidates.")
    print()
    print(f"CONTACT FIRST — record {high.record}")
    print(f"  Customer profile: {describe(high)}.")
    print(f"  {high_yes} of {len(high_neighbors)} similar customers responded.")
    print("  Closest historical matches, in order of similarity:")
    for past in high_neighbors:
        outcome = "responded" if past.responded else "did not respond"
        print(f"  Record {past.record} — {outcome} — {describe(past)}.")


if __name__ == "__main__":
    main()
