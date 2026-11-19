"""Build two contact lists with a fixed budget for historical response lookups."""

import csv
import math
import random
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
LOOKUP_BUDGET = 64
CONTACTS_PER_CAMPAIGN = 10
NEIGHBORS = 9

# Use one total for spending and one for past campaign acceptances so their
# component columns do not count the same behavior multiple times.
FEATURES = (
    "INCOME", "KIDHOME", "TEENHOME", "RECENCY", "MNTTOTAL",
    "NUMDEALSPURCHASES+", "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+",
    "NUMSTOREPURCHASES+", "NUMWEBVISITSMONTH+", "ACCEPTEDCMPOVERALL",
    "CUSTOMER_DAYS+",
)


def number(value):
    return None if value == "?" else float(value)


def has_children(row, columns):
    counts = [number(row[columns[name]]) for name in ("KIDHOME", "TEENHOME")]
    return any(count is not None and count > 0 for count in counts)


def scaled_features(rows, columns):
    """Put selected numeric features on comparable scales using unlabeled data."""
    features = []
    for name in FEATURES:
        values = [number(row[columns[name]]) for row in rows]
        observed = sorted(value for value in values if value is not None)
        if not observed or observed[0] == observed[-1]:
            continue
        low = observed[round(0.05 * (len(observed) - 1))]
        high = observed[round(0.95 * (len(observed) - 1))]
        if low == high:
            low, high = observed[0], observed[-1]
        features.append([
            None if value is None else (min(high, max(low, value)) - low) / (high - low)
            for value in values
        ])
    return list(zip(*features))


def distance(left, right):
    differences = [
        (a - b) ** 2 for a, b in zip(left, right)
        if a is not None and b is not None
    ]
    return math.sqrt(sum(differences) / len(differences)) if differences else 1.0


def response_score(customer, profiles, known):
    nearest = sorted(
        (distance(profiles[customer], profiles[other]), other, response)
        for other, response in known.items()
    )[:NEIGHBORS]
    weights = [1 / (0.1 + gap) for gap, _, _ in nearest]
    return sum(weight * item[2] for weight, item in zip(weights, nearest)) / sum(weights)


def print_contacts(title, ranked, rows, columns):
    print(f"\n{title}")
    print("Rank   CSV line   Last purchase (days ago)   Kids   Teens")
    for rank, (_, index) in enumerate(ranked[:CONTACTS_PER_CAMPAIGN], start=1):
        row = rows[index]
        recency, kids, teens = (row[columns[name]] for name in ("RECENCY", "KIDHOME", "TEENHOME"))
        print(f"{rank:>4}   {index + 2:>8}   {recency:>24}   {kids:>4}   {teens:>5}")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        columns = {name: index for index, name in enumerate(next(reader))}
        rows = list(reader)

    profiles = scaled_features(rows, columns)
    family = {index for index, row in enumerate(rows) if has_children(row, columns)}
    other = set(range(len(rows))) - family
    rng = random.Random(7)
    # Sample both audiences before looking at any response values.
    sample = rng.sample(sorted(family), LOOKUP_BUDGET // 2)
    sample += rng.sample(sorted(other), LOOKUP_BUDGET - len(sample))
    known = {}
    for index in sample:
        response = rows[index][columns["RESPONSE+"]]
        if response != "?":
            known[index] = int(float(response))
    if not known:
        raise SystemExit("None of the sampled customers had a recorded response.")

    ranked = sorted(
        ((response_score(index, profiles, known), index)
         for index in range(len(rows)) if index not in known),
        key=lambda entry: (-entry[0], entry[1]),
    )
    print(f"Checked {len(sample)} past responses out of {len(rows):,} customer records "
          f"({len(sample) / len(rows):.1%}).")
    print(f"{len(known)} checks had a recorded answer. The lists rank the other customers "
          "by how often similar customers in the sample responded.")
    print("Use the CSV line number to find the customer record (the header is line 1).")

    print_contacts("General campaign | First 10 customers to contact", ranked, rows, columns)
    print_contacts(
        "Family campaign | First 10 customers with a child or teen at home",
        [entry for entry in ranked if entry[1] in family], rows, columns,
    )
    print("\nThese rankings estimate response to outreach from past behavior. "
          "A customer can appear on both lists.")


if __name__ == "__main__":
    main()
