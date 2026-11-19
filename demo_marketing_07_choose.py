"""Rank grocery campaign contacts with a fixed historical response budget."""

import csv
import math
from pathlib import Path
from random import Random
from statistics import median, quantiles


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
FEATURES = (
    "RECENCY", "MNTTOTAL", "CUSTOMER_DAYS+", "ACCEPTEDCMPOVERALL",
    "KIDHOME", "TEENHOME",
)
INITIAL_LOOKUPS = 40
ADDITIONAL_LOOKUPS = 40
CHECK_LOOKUPS = 80
SHORTLIST_SIZE = 10


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        customers = {}
        responses = {}
        for number, row in enumerate(csv.DictReader(source), start=1):
            responses[number] = row.pop("RESPONSE+").strip()
            profile = {}
            for name, raw in row.items():
                if name.endswith("X"):
                    continue
                value = raw.strip()
                if value in ("", "?"):
                    profile[name] = None
                else:
                    profile[name] = float(value) if name[0].isupper() else value
            customers[number] = profile
    return customers, responses


def scale_profiles(customers):
    """Center known numeric features, with a neutral value for missing data."""
    profiles = {number: [1.0] for number in customers}
    for feature in FEATURES:
        values = [row[feature] for row in customers.values()
                  if row[feature] is not None]
        if not values:
            continue
        center = median(values)
        lower, _, upper = quantiles(values, n=4) if len(values) > 1 else [center] * 3
        scale = upper - lower or 1.0
        for number, row in customers.items():
            value = row[feature]
            scaled = 0.0 if value is None else (value - center) / scale
            profiles[number].append(max(-4.0, min(4.0, scaled)))
    return profiles


def score(weights, profile):
    linear = sum(weight * value for weight, value in zip(weights, profile))
    return 1.0 / (1.0 + math.exp(-linear))


def fit(profiles, labels):
    """Fit a small regularized logistic model using only queried outcomes."""
    weights = [0.0] * len(next(iter(profiles.values())))
    for _ in range(300):
        gradient = [0.0] * len(weights)
        for number, response in labels.items():
            profile = profiles[number]
            error = score(weights, profile) - response
            for index, value in enumerate(profile):
                gradient[index] += error * value
        for index, total in enumerate(gradient):
            penalty = 0.03 * weights[index] if index else 0.0
            weights[index] -= 0.25 * (total / len(labels) + penalty)
    return weights


def lookup(numbers, responses):
    labels = {}
    for number in numbers:
        answer = responses[number]
        if answer in ("0", "1"):
            labels[number] = int(answer)
    return labels


def has_children(row):
    return any((row[field] or 0) > 0 for field in ("KIDHOME", "TEENHOME"))


def show_shortlist(title, ranked, scores):
    print(f"\n{title}")
    print(f"Showing {min(SHORTLIST_SIZE, len(ranked))} of {len(ranked):,} eligible customers.")
    for number in ranked[:SHORTLIST_SIZE]:
        print(f"  Customer {number:>4}   {scores[number] * 100:5.1f} priority score")


def main():
    customers, responses = load_customers()
    profiles = scale_profiles(customers)
    order = list(customers)
    Random(42).shuffle(order)
    check = order[:CHECK_LOOKUPS]
    initial = order[CHECK_LOOKUPS:CHECK_LOOKUPS + INITIAL_LOOKUPS]
    remaining = order[CHECK_LOOKUPS + INITIAL_LOOKUPS:]
    labels = lookup(initial, responses)
    if not labels:
        raise ValueError("The initial sample has no usable campaign responses.")

    first_model = fit(profiles, labels)
    # Use the second batch to learn about the promising end of the shortlist.
    followup = sorted(remaining, key=lambda n: -score(first_model, profiles[n]))
    followup = followup[:ADDITIONAL_LOOKUPS]
    labels.update(lookup(followup, responses))
    model = fit(profiles, labels)
    queried = set(initial + followup + check)
    scores = {number: score(model, profile) for number, profile in profiles.items()
              if number not in queried}
    ranked = sorted(scores, key=lambda n: (-scores[n], n))
    families = [number for number in ranked if has_children(customers[number])]

    print("Campaign contact priorities for Sam")
    print("Customer numbers are CSV record positions, counting from 1 after the header.")
    print(f"Used {len(initial) + len(followup)} past-response lookups to build the ranking "
          f"({len(labels)} usable), plus {len(check)} for a separate check.")
    print(f"That is {len(queried):,} of {len(customers):,} records checked "
          f"({len(queried) / len(customers):.1%}). Higher scores indicate stronger candidates for a "
          "campaign like the historical one.")

    show_shortlist("1. Start with these customers for mail or phone outreach",
                   ranked, scores)
    show_shortlist("2. Start with these households for the family campaign",
                   families, scores)
    print("The family list includes households with a child or teen at home.")
    print("Family scores use general campaign history. Take-up for the new offer is unknown.")

    check_scores = {number: score(model, profiles[number]) for number in check}
    checked = lookup(check, responses)
    if checked:
        top = sorted(checked, key=lambda n: (-check_scores[n], n))[:max(1, len(checked) // 4)]
        print(f"\nIn the separate check, {sum(checked[n] for n in top)} of the "
              f"{len(top)} highest-scored customers responded, compared with "
              f"{sum(checked.values())} of {len(checked)} across the full check sample.")


if __name__ == "__main__":
    main()
