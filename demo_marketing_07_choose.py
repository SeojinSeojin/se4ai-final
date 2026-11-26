"""Rank customers for two campaigns with a limited response lookup budget."""

import csv
import math
import random
from bisect import bisect_right
from collections import Counter
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
TRAIN_LOOKUPS = 64
AUDIT_LOOKUPS = 100
SHORTLIST_SIZE = 10
# Use the combined history of earlier campaigns once and avoid spend totals
# that duplicate the individual product categories.
REDUNDANT = {
    "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4",
    "ACCEPTEDCMP5", "MNTTOTAL", "MNTREGULARPRODS",
}


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames
        rows = list(reader)

    features = [
        name for name in headers
        if name[-1] not in "+-X" and name not in REDUNDANT
    ]
    profiles = [[] for _ in rows]
    cardinalities = []
    for name in features:
        values = [row[name].strip() for row in rows]
        if name[0].isupper():
            observed = sorted(float(value) for value in values if value != "?")
            unique = sorted(set(observed))
            if len(unique) <= 5:
                cuts = unique[1:]
            else:
                cuts = sorted({
                    observed[len(observed) * part // 5]
                    for part in range(1, 5)
                } - {observed[0]})
            values = [
                None if value == "?" else bisect_right(cuts, float(value))
                for value in values
            ]
        else:
            values = [None if value == "?" else value for value in values]

        cardinalities.append(len(set(values) - {None}))
        for profile, value in zip(profiles, values):
            profile.append(value)

    return rows, profiles, cardinalities


class ResponseModel:
    """Estimate response likelihood from binned customer attributes."""

    def __init__(self, cardinalities):
        self.cardinalities = cardinalities
        self.labels = [0, 0]
        self.counts = [[Counter() for _ in cardinalities] for _ in range(2)]

    def learn(self, profile, response):
        self.labels[response] += 1
        for counts, value in zip(self.counts[response], profile):
            if value is not None:
                counts[value] += 1

    def score(self, profile):
        scores = []
        for label, columns in enumerate(self.counts):
            score = math.log(self.labels[label] + 1)
            for value, counts, size in zip(profile, columns, self.cardinalities):
                if value is not None:
                    score += math.log((counts[value] + 1) / (sum(counts.values()) + size))
            scores.append(score)
        return scores[1] - scores[0]


def response_at(rows, index):
    value = rows[index]["RESPONSE+"].strip()
    return None if value == "?" else int(value)


def has_children(row):
    return any(
        row[name].strip() != "?" and float(row[name]) > 0
        for name in ("KIDHOME", "TEENHOME")
    )


def show_results(title, ranked, audit, audit_responses, eligible):
    candidates = [index for index in ranked if eligible(index)]
    checked = [
        index for index in audit
        if eligible(index) and audit_responses[index] is not None
    ]
    print(f"\n{title}")
    print("  Start with these customers in priority order (CSV line numbers):")
    print("  " + ", ".join(str(index + 2) for index in candidates[:SHORTLIST_SIZE]))
    print(f"  {len(candidates):,} eligible customers had no response looked up.")
    if checked:
        top = checked[:max(1, math.ceil(len(checked) / 5))]
        top_hits = sum(audit_responses[index] for index in top)
        all_hits = sum(audit_responses[index] for index in checked)
        print(f"  In the separate check, {top_hits} of {len(top)} from the highest-ranked")
        print(f"  fifth responded, compared with {all_hits} of {len(checked)} across the check.")


def main():
    rows, profiles, cardinalities = load_customers()
    rng = random.Random(7)
    order = list(range(len(rows)))
    rng.shuffle(order)
    audit, pool = order[:AUDIT_LOOKUPS], order[AUDIT_LOOKUPS:]
    model = ResponseModel(cardinalities)

    for step in range(TRAIN_LOOKUPS):
        if step < 16 or step % 3 == 0:
            position = rng.randrange(len(pool))
        elif step % 3 == 1:
            position = max(range(len(pool)), key=lambda pos: model.score(profiles[pool[pos]]))
        else:
            position = min(
                range(len(pool)), key=lambda pos: abs(model.score(profiles[pool[pos]]))
            )
        index = pool.pop(position)
        response = response_at(rows, index)
        if response is not None:
            model.learn(profiles[index], response)

    ranked = sorted(pool, key=lambda index: (-model.score(profiles[index]), index))
    audit.sort(key=lambda index: (-model.score(profiles[index]), index))
    audit_responses = {index: response_at(rows, index) for index in audit}

    print("Where to spend the mail and phone budget")
    print(f"  Looked up {TRAIN_LOOKUPS + AUDIT_LOOKUPS} of {len(rows):,} past responses")
    print(f"  ({(TRAIN_LOOKUPS + AUDIT_LOOKUPS) / len(rows):.1%} of the file).")
    print(f"  Used {TRAIN_LOOKUPS} to learn and {AUDIT_LOOKUPS} to check the ranking.")
    print("  After a random start, learning looked at promising and uncertain cases")
    print("  while continuing to sample at random.")
    print("  The CSV has no customer ID, so line 2 identifies the first customer.")
    show_results("1. General campaign", ranked, audit, audit_responses, lambda index: True)
    show_results(
        "2. Family campaign (children or teens at home)",
        ranked, audit, audit_responses, lambda index: has_children(rows[index]),
    )


if __name__ == "__main__":
    main()
