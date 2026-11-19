"""Recommend customer records using a small, fixed budget of response lookups."""

import csv
import math
import random
from bisect import bisect_right
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
TARGET = "RESPONSE+"
LOOKUPS_PER_GROUP = 80
SHORTLIST_SIZE = 10

# Use a compact set of predictors to avoid counting the same behavior twice.
FEATURES = (
    "INCOME", "RECENCY", "MNTTOTAL", "NUMWEBVISITSMONTH+",
    "AGE", "CUSTOMER_DAYS+", "ACCEPTEDCMPOVERALL",
)


def read_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        columns = [name for name in reader.fieldnames if not name.endswith("X")]
        customers = []
        for raw in reader:
            fields = {}
            for name in columns:
                if name == TARGET:
                    continue
                value = raw[name].strip()
                fields[name] = (
                    None if value == "?" else float(value) if name[0].isupper() else value
                )
            customers.append((reader.line_num, fields, raw[TARGET]))
    return customers


def has_children(fields):
    return any((fields[name] or 0) > 0 for name in ("KIDHOME", "TEENHOME"))


def fit(customers, sample):
    # Numeric cut points use customer information without looking up responses.
    cuts = {}
    for name in FEATURES:
        values = sorted(fields[name] for _, fields, _ in customers if fields[name] is not None)
        cuts[name] = sorted({values[len(values) * i // 4] for i in (1, 2, 3)
                             if values and values[len(values) * i // 4] > values[0]})

    def buckets(fields):
        for name in FEATURES:
            value = fields[name]
            yield None if value is None else bisect_right(cuts[name], value)

    group_counts = Counter()
    response_counts = Counter()
    feature_counts = [Counter() for _ in FEATURES]
    for _, fields, outcome in sample:
        family = has_children(fields)
        group_counts[family] += 1
        response_counts[family, outcome] += 1
        for counts, bucket in zip(feature_counts, buckets(fields)):
            counts[outcome, bucket] += 1
    totals = {outcome: sum(response_counts[group, outcome] for group in (False, True))
              for outcome in (0, 1)}

    def score(fields):
        family = has_children(fields)
        prior = (response_counts[family, 1] + 1) / (group_counts[family] + 2)
        odds = math.log(prior / (1 - prior))
        for name, counts, bucket in zip(FEATURES, feature_counts, buckets(fields)):
            # Include a bucket for missing values and smooth rare observations.
            kinds = len(cuts[name]) + 2
            positive = (counts[1, bucket] + 1) / (totals[1] + kinds)
            negative = (counts[0, bucket] + 1) / (totals[0] + kinds)
            odds += math.log(positive / negative)
        return odds

    return score


def main():
    customers = read_customers()
    rng = random.Random(7)
    sample = []
    looked_up = set()
    for family in (False, True):
        group = [row for row in customers if has_children(row[1]) == family]
        for line, fields, response in rng.sample(group, min(LOOKUPS_PER_GROUP, len(group))):
            looked_up.add(line)
            if response.strip() in {"0", "1"}:
                sample.append((line, fields, int(response)))

    score = fit(customers, sample)
    ranked = sorted(
        ((line, fields) for line, fields, _ in customers if line not in looked_up),
        key=lambda row: (-score(row[1]), row[0]),
    )
    families = [(line, fields) for line, fields in ranked if has_children(fields)]

    print(f"Looked up {len(looked_up):,} past responses out of {len(customers):,} customers "
          f"({len(looked_up) / len(customers):.1%}). Used {len(sample):,} known outcomes.")
    print("The rankings estimate who is most likely to respond based on past campaign "
          "acceptance, shopping activity and customer details.")
    print("Customer references are CSV line numbers, counting the header as line 1.")

    for title, shortlist in (
        ("General campaign — start with these customers", ranked),
        ("Family campaign — start with these customers with children or teens at home",
         families),
    ):
        print(f"\n{title}")
        for rank, (line, _) in enumerate(shortlist[:SHORTLIST_SIZE], 1):
            print(f"  {rank:2}. Customer on CSV line {line:,}")


if __name__ == "__main__":
    main()
