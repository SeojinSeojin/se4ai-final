"""Rank unqueried customers for two campaigns using a small response sample."""

import csv
import math
import random
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
LOOKUPS_PER_GROUP = 32
CONTACTS = 10
NEIGHBORS = 12

# Give each kind of behavior equal weight, even when it spans several columns.
FEATURE_GROUPS = (
    ("RECENCY", "CUSTOMER_DAYS+"),
    ("MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS", "MNTFISHPRODUCTS",
     "MNTSWEETPRODUCTS", "MNTGOLDPRODS"),
    ("NUMDEALSPURCHASES+", "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+",
     "NUMSTOREPURCHASES+", "NUMWEBVISITSMONTH+"),
    ("ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4",
     "ACCEPTEDCMP5"),
)


def read_customers():
    customers = {}
    outcomes = {}
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row_number, raw in enumerate(csv.DictReader(source), start=2):
            # Keep the target separate so feature processing cannot read it.
            outcomes[row_number] = raw.pop(RESPONSE)
            customers[row_number] = {
                name: None if value == "?" else
                float(value) if name[0].isupper() else value
                for name, value in raw.items() if not name.endswith("X")
            }
    return customers, outcomes


def has_children(customer):
    counts = [customer[name] for name in ("KIDHOME", "TEENHOME")]
    if any(count is not None and count > 0 for count in counts):
        return True
    return None if None in counts else False


def profiles(customers):
    """Scale numeric features between the 5th and 95th percentiles."""
    scales = {}
    for group in FEATURE_GROUPS:
        for name in group:
            if not name[0].isupper():
                continue
            values = sorted(row[name] for row in customers.values()
                            if row[name] is not None)
            if values:
                last = len(values) - 1
                low = values[int(0.05 * last)]
                high = values[math.ceil(0.95 * last)]
                # Preserve rare values, such as acceptance of a past campaign.
                scales[name] = (low, high) if low < high else (values[0], values[-1])

    def normalized(name, value):
        if value is None or name not in scales:
            return value
        low, high = scales[name]
        if high == low:
            return 0.0
        return min(1.0, max(0.0, (value - low) / (high - low)))

    return {
        number: tuple(tuple(normalized(name, row[name]) for name in group)
                      for group in FEATURE_GROUPS)
        for number, row in customers.items()
    }


def distance(left, right):
    group_distances = []
    for left_group, right_group in zip(left, right):
        differences = [
            abs(a - b) if isinstance(a, float) else float(a != b)
            for a, b in zip(left_group, right_group)
            if a is not None and b is not None
        ]
        if differences:
            group_distances.append(sum(differences) / len(differences))
    return sum(group_distances) / len(group_distances) if group_distances else 1.0


def response_score(profile, training):
    nearest = sorted((distance(profile, example), response)
                     for example, response in training)
    # Include all ties at the cutoff so outcomes cannot break distance ties.
    cutoff = nearest[min(NEIGHBORS, len(nearest)) - 1][0]
    weighted_responses = total_weight = 0.0
    for separation, response in nearest:
        if separation > cutoff:
            break
        weight = 1 / (0.1 + separation)
        weighted_responses += weight * response
        total_weight += weight
    return weighted_responses / total_weight


def print_contacts(title, ranked):
    print(f"\n{title}")
    if not ranked:
        print("  No eligible customers to rank.")
    for rank, (number, score) in enumerate(ranked[:CONTACTS], start=1):
        print(f"  {rank:2}. CSV row {number:<4}   Response score {score:.0%}")


def main():
    customers, outcomes = read_customers()
    family = {number: has_children(row) for number, row in customers.items()}
    vectors = profiles(customers)
    rng = random.Random(7)
    looked_up = set()
    training = []

    for group in (True, False):
        candidates = [number for number in customers if family[number] is group]
        for number in rng.sample(candidates, min(LOOKUPS_PER_GROUP, len(candidates))):
            looked_up.add(number)
            label = outcomes[number]
            if label != "?":
                training.append((vectors[number], int(float(label))))

    print(f"Checked {len(looked_up):,} past responses across {len(customers):,} "
          f"customer records ({len(looked_up) / len(customers):.1%}).")
    if not training:
        print("The sample had no recorded outcomes, so no response ranking is available.")
        return
    print("Scores show how often similar sampled customers responded, with closer "
          "matches counting more.")
    print("Use these scores as estimates to prioritize outreach.")
    print("The CSV has no customer ID. Row numbers count the header as row 1.")

    ranked = [
        (number, response_score(vectors[number], training))
        for number in customers if number not in looked_up
    ]
    ranked.sort(key=lambda entry: (-entry[1], entry[0]))
    print_contacts("General outreach shortlist", ranked)
    print_contacts("Family campaign shortlist (children or teens at home)",
                   [(number, score) for number, score in ranked if family[number]])


if __name__ == "__main__":
    main()
