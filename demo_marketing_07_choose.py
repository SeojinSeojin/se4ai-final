"""Shortlist customers using a small sample of past campaign responses."""

import csv
import math
import random
from pathlib import Path


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
LABEL_BUDGET = 64
SHORTLIST_SIZE = 10
NEIGHBORS = 12

# Use past behavior available before the campaign. The spend total and
# campaign acceptance total avoid counting their component columns twice.
PREDICTORS = (
    "RECENCY",
    "MNTTOTAL",
    "NUMDEALSPURCHASES+",
    "NUMWEBPURCHASES+",
    "NUMCATALOGPURCHASES+",
    "NUMSTOREPURCHASES+",
    "ACCEPTEDCMPOVERALL",
    "KIDHOME",
    "TEENHOME",
)


def has_children(row):
    return any(row[name] != "?" and float(row[name]) > 0
               for name in ("KIDHOME", "TEENHOME"))


def build_profiles(rows):
    """Scale numeric predictors so their units do not determine similarity."""
    profiles = [[] for _ in rows]
    for name in PREDICTORS:
        values = [None if row[name] == "?" else row[name] for row in rows]
        if name[0].isupper():
            values = [None if value is None else float(value) for value in values]
            if name == "MNTTOTAL":
                values = [None if value is None else math.log1p(max(0, value))
                          for value in values]
            known = [value for value in values if value is not None]
            if not known or min(known) == max(known):
                continue
            low, high = min(known), max(known)
            values = [None if value is None else (value - low) / (high - low)
                      for value in values]
        for profile, value in zip(profiles, values):
            profile.append(value)
    return profiles


def distance(left, right):
    differences = [
        abs(a - b) if isinstance(a, float) else float(a != b)
        for a, b in zip(left, right) if a is not None and b is not None
    ]
    return sum(differences) / len(differences) if differences else 1.0


def sample_responses(rows, family):
    """Spend one shared budget, reserving half for each household group."""
    rng = random.Random(7)
    groups = [[index for index, flag in enumerate(family) if flag == group]
              for group in (False, True)]
    for group in groups:
        rng.shuffle(group)
    half = LABEL_BUDGET // 2
    selected = groups[0][:half] + groups[1][:half]
    selected += (groups[0][half:] + groups[1][half:])[:LABEL_BUDGET - len(selected)]
    responses = {}
    for index in selected:
        value = rows[index]["RESPONSE+"]
        if value != "?":
            responses[index] = int(value)
    return selected, responses


def response_score(profile, profiles, responses):
    nearest = sorted(
        (distance(profile, profiles[index]), index) for index in responses
    )[:NEIGHBORS]
    weighted_hits = total_weight = 0.0
    for gap, index in nearest:
        weight = 1.0 / (0.05 + gap)
        weighted_hits += weight * responses[index]
        total_weight += weight
    return weighted_hits / total_weight


def print_shortlist(title, ranked, family):
    print(f"\n{title}")
    print(f"{'Rank':>4}  {'CSV row':>7}  {'Response score':>14}  Children at home")
    for rank, (index, score) in enumerate(ranked[:SHORTLIST_SIZE], start=1):
        print(f"{rank:>4}  {index + 2:>7}  {score:>14.0%}  "
              f"{'Yes' if family[index] else 'No'}")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    family = [has_children(row) for row in rows]
    profiles = build_profiles(rows)
    selected, responses = sample_responses(rows, family)
    print(f"Checked {len(selected):,} past responses out of {len(rows):,} "
          f"customer records ({len(selected) / len(rows):.1%}).")
    print(f"{sum(family[index] for index in selected)} checks were for households "
          "with children or teens. Both lists use the same checks.")
    if not responses:
        print("No response scores are available because the checked responses were missing.")
        return

    checked = set(selected)
    ranked = sorted(
        ((index, response_score(profile, profiles, responses))
         for index, profile in enumerate(profiles) if index not in checked),
        key=lambda entry: (-entry[1], entry[0]),
    )
    print("Higher scores mean similar customers responded more often in the sample.")
    print("Use the scores for ranking. Actual response rates can differ.")
    print("CSV row numbers start at 2 for the first customer because row 1 is the header.")
    print_shortlist("1. General campaign — customers to contact first", ranked, family)
    print_shortlist("2. Family campaign — customers with children or teens at home",
                    [entry for entry in ranked if family[entry[0]]], family)


if __name__ == "__main__":
    main()
