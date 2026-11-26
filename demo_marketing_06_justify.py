"""Explain a limited-budget outreach shortlist using historical customer records."""

import csv
import random
from pathlib import Path
from statistics import mean, median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
PROFILE = {
    "RECENCY": "days since last purchase",
    "MNTTOTAL": "recorded spending",
    "MNTWINES": "recorded wine spending",
    "ACCEPTEDCMPOVERALL": "earlier offers accepted",
}
PURCHASES = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
NEIGHBORS = 25
EXAMPLES = 3


def read_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        for line, row in enumerate(csv.DictReader(source), start=2):
            yield line, {
                name: None if value in ("?", "") else
                float(value) if name[0].isupper() else value
                for name, value in row.items()
                if not name.endswith("X")
            }


def numeric_ranges(history, names):
    ranges = {}
    for name in names:
        values = [row[name] for _, row in history if row[name] is not None]
        if values and min(values) != max(values):
            ranges[name] = min(values), max(values)
    return ranges


def scale(value, bounds):
    low, high = bounds
    return max(0, min(1, (value - low) / (high - low)))


def profile(row, ranges):
    return tuple(
        scale(row[name], ranges[name]) if row[name] is not None else None
        for name in PROFILE if name in ranges
    )


def distance(left, right):
    # Missing entries contribute no evidence of a match.
    return sum(
        abs(a - b) if a is not None and b is not None else 1
        for a, b in zip(left, right)
    ) / len(left)


def rank_customer(customer, historical_profiles, ranges, goals):
    _, row = customer
    target = profile(row, ranges)
    nearest = sorted(
        historical_profiles, key=lambda item: distance(target, item[0])
    )[:NEIGHBORS]
    peers = [peer for _, peer in nearest]
    responses = sum(peer_row[RESPONSE] == 1 for _, peer_row in peers)

    goal_scores = []
    for name in goals:
        value = row[name]
        score = scale(value, ranges[name]) if value is not None else 0.5
        goal_scores.append(1 - score if name.endswith("-") else score)

    # Give response half the weight and split the rest among the recorded goals.
    priority = 0.5 * (responses / len(peers)) + 0.5 * mean(goal_scores)
    return priority, customer, peers, responses


def number(value):
    return "unknown" if value is None else f"{value:,.0f}"


def describe_profile(row):
    return ", ".join(f"{label} ({number(row[name])})" for name, label in PROFILE.items())


def main():
    customers = list(read_customers())
    random.Random(42).shuffle(customers)
    cutoff = len(customers) // 10
    candidates = customers[:cutoff]
    history = [item for item in customers[cutoff:] if item[1][RESPONSE] in (0, 1)]
    goal_names = [
        name for name in customers[0][1]
        if name != RESPONSE and name.endswith(("+", "-"))
    ]
    ranges = numeric_ranges(history, (*PROFILE, *goal_names))
    goals = [name for name in goal_names if name in ranges]
    historical_profiles = [(profile(row, ranges), (line, row)) for line, row in history]
    ranked = sorted(
        (rank_customer(customer, historical_profiles, ranges, goals)
         for customer in candidates),
        key=lambda result: result[0],
        reverse=True,
    )
    baseline = sum(row[RESPONSE] == 1 for _, row in history) / len(history)
    typical_purchases = median(
        sum(row[name] for name in PURCHASES)
        for _, row in history if all(row[name] is not None for name in PURCHASES)
    )

    print("Where to spend the next round of mail and phone budget")
    print(f"This example sets aside {len(candidates):,} customers to rank and uses "
          f"{len(history):,} other customers with known campaign results for comparison.")
    print("Customer numbers refer to CSV line numbers, including the header.")
    print(f"Across the comparison group, {baseline:.0%} accepted the last campaign.")
    print("Priority gives equal weight to how often similar customers accepted and "
          "to the recorded goals for purchases, web visits, tenure and complaints.")
    print("Tenure tells us how long someone has been a customer so far. "
          "The data does not show who will stay or which contact channel works best.")

    print("\n1. Skip these customers for this round")
    for _, (line, row), peers, responses in reversed(ranked[-EXAMPLES:]):
        print(f"\nCustomer on line {line}")
        print(f"  Only {responses} of {len(peers)} similar customers accepted "
              f"({responses / len(peers):.0%}, compared with {baseline:.0%} overall).")
        if all(row[name] is not None for name in PURCHASES):
            purchases = sum(row[name] for name in PURCHASES)
            print(f"  They made {number(purchases)} purchases across web, catalog and "
                  f"stores. The typical customer made {number(typical_purchases)}.")
        print(f"  Their shopping and offer history shows {describe_profile(row)}.")

    print("\n2. Contact these customers first")
    for _, (line, row), peers, responses in ranked[:EXAMPLES]:
        print(f"\nCustomer on line {line} | {describe_profile(row)}.")
        print(f"  {responses} of {len(peers)} similar customers accepted "
              f"({responses / len(peers):.0%}, compared with {baseline:.0%} overall).")
        print("  Five closest matches, in order of similarity:")
        for peer in peers[:5]:
            print_peer(peer)
        if all(peer_row[RESPONSE] == 1 for _, peer_row in peers[:5]):
            declined = next((peer for peer in peers if peer[1][RESPONSE] == 0), None)
            if declined is not None:
                print("  Closest match who did not accept:")
                print_peer(declined)


def print_peer(peer):
    peer_line, peer_row = peer
    outcome = "accepted" if peer_row[RESPONSE] == 1 else "did not accept"
    print(f"  - Line {peer_line} {outcome} the last campaign. "
          f"Profile | {describe_profile(peer_row)}.")


if __name__ == "__main__":
    main()
