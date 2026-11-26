"""Rank campaign contacts using a small sample of historical response labels."""

import csv
import random
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
LOOKUP_BUDGET = 64
CONTACTS = 10
NEIGHBORS = 12
RESPONSE = "RESPONSE+"


def has_children(row, columns):
    return any(row[columns[name]] not in ("?", "") and
               float(row[columns[name]]) > 0 for name in ("KIDHOME", "TEENHOME"))


def make_features(header, rows):
    features = [[] for _ in rows]
    redundant = {"MNTTOTAL", "MNTREGULARPRODS"}
    for column, name in enumerate(header):
        if name.endswith(("+", "-", "X")) or name.startswith("ACCEPTEDCMP"):
            continue
        if name in redundant:
            continue

        values = [row[column] for row in rows]
        known = set(values) - {"?", ""}
        if len(known) < 2:
            continue

        if name[0].isupper():
            ordered = sorted(float(value) for value in values if value in known)
            last = len(ordered) - 1
            low, high = ordered[int(last * 0.05)], ordered[int(last * 0.95)]
            if low == high:
                low, high = ordered[0], ordered[-1]
            if low == high:
                continue
            values = [
                min(1.0, max(0.0, (float(value) - low) / (high - low)))
                if value in known else None for value in values
            ]
        else:
            values = [value if value in known else None for value in values]

        for customer, value in zip(features, values):
            customer.append(value)
    return features


def distance(left, right):
    differences = []
    for a, b in zip(left, right):
        if a is None or b is None:
            continue
        differences.append(abs(a - b) if isinstance(a, float) else float(a != b))
    return sum(differences) / len(differences) if differences else 1.0


def response_score(customer, examples, features, baseline):
    neighbors = sorted(
        (distance(features[customer], features[other]), other, response)
        for other, response in examples.items() if other != customer
    )[:NEIGHBORS]
    # A little shrinkage keeps small neighborhoods from producing extreme scores.
    weighted_responses = 2 * baseline
    total_weight = 2.0
    for gap, _, response in neighbors:
        weight = 1 / (0.05 + gap)
        weighted_responses += weight * response
        total_weight += weight
    return weighted_responses / total_weight


def print_shortlist(title, ranking):
    print(f"\n{title}")
    if not ranking:
        print("No eligible customers.")
        return
    for place, (_, customer) in enumerate(ranking[:CONTACTS], start=1):
        print(f"  {place:2}. CSV row {customer + 2}")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.reader(source)
        header = [name.strip() for name in next(reader)]
        rows = [[cell.strip() for cell in row] for row in reader]

    columns = {name: index for index, name in enumerate(header)}
    families = {index for index, row in enumerate(rows) if has_children(row, columns)}
    features = make_features(header, rows)
    budget = min(LOOKUP_BUDGET, len(rows))
    rng = random.Random(7)
    # Reserve half the lookups for families so both lists draw on family examples.
    family_sample = rng.sample(sorted(families), min(len(families), budget // 2))
    other_customers = sorted(set(range(len(rows))) - families)
    other_sample = rng.sample(other_customers, min(len(other_customers), budget - len(family_sample)))
    sampled = family_sample + other_sample
    if len(sampled) < budget:
        sampled.extend(rng.sample(sorted(families - set(sampled)), budget - len(sampled)))

    # Only these sampled customers' outcomes are opened. Missing outcomes use a lookup too.
    examples = {}
    for index in sampled:
        answer = rows[index][columns[RESPONSE]]
        if answer not in ("", "?"):
            examples[index] = float(answer)

    print(f"Past responses checked: {len(sampled):,} of {len(rows):,} customer records.")
    print(f"Usable examples: {len(examples):,}, including "
          f"{len(families.intersection(examples)):,} households with kids or teens.")
    if not examples:
        print("No response history was available to rank either campaign.")
        return

    baseline = sum(examples.values()) / len(examples)
    ranking = sorted(
        ((response_score(index, examples, features, baseline), index)
         for index in range(len(rows)) if index not in sampled),
        key=lambda item: (-item[0], item[1]),
    )
    print("Each list starts with the customers most likely to respond based on "
          "how similar customers responded in the past.")
    print("Use the row numbers to find customers in the CSV, counting the header as row 1.")
    print_shortlist("General campaign — contact these customers first", ranking)
    print_shortlist("Family campaign — contact these households with kids or teens first",
                    [item for item in ranking if item[1] in families])
    print("\nThe lists can overlap. If running both campaigns, count each household once.")


if __name__ == "__main__":
    main()
