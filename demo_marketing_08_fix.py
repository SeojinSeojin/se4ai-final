"""Compare each customer with their closest observed customer in a reference group."""

import csv
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
LAPSED_DAYS = 60
PROFILE = ("INCOME", "AGE", "KIDHOME", "TEENHOME", "CUSTOMER_DAYS")
CHANNELS = ("NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES")


def parse_value(value, numeric):
    if value == "?":
        return None
    return float(value) if numeric else value


def read_customers():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        columns = [
            (header, header.rstrip("+-"), header[0].isupper())
            for header in reader.fieldnames
            if not header.endswith("X")
        ]
        return [
            {
                name: parse_value(raw[header], numeric)
                for header, name, numeric in columns
            }
            for raw in reader
        ]


def profile_vectors(customers):
    # Scale each profile field to the same range before comparing customers.
    scales = {}
    for field in PROFILE:
        values = [row[field] for row in customers if row[field] is not None]
        if values and min(values) < max(values):
            scales[field] = min(values), max(values) - min(values)

    return [
        tuple(
            None if row[field] is None else (row[field] - low) / span
            for field, (low, span) in scales.items()
        )
        for row in customers
    ]


def profile_distance(left, right):
    differences = [abs(a - b) for a, b in zip(left, right)
                   if a is not None and b is not None]
    # Missing comparisons offer no evidence of a close match.
    if not differences:
        return float("inf")
    missing = len(left) - len(differences)
    return (sum(differences) + missing) / len(left)


def closest_comparisons(targets, references, profiles):
    pairs = []
    for index, value in targets:
        candidates = (
            (profile_distance(profiles[index], profiles[other]), value - benchmark, benchmark)
            for other, benchmark in references
        )
        match = min(candidates, default=None)
        if match is not None and match[0] != float("inf"):
            distance, gap, benchmark = match
            pairs.append((distance, gap, value, benchmark))
    return pairs


def discount_share(row):
    # A deal purchase is assumed to be included in one of the channel counts.
    deals = row["NUMDEALSPURCHASES"]
    purchases = [row[field] for field in CHANNELS]
    if deals is None or any(count is None for count in purchases):
        return None
    total = sum(purchases)
    return deals / total if total > 0 and 0 <= deals <= total else None


def recap(pairs, targets, references, scale, unit, describe_pair):
    print(f"Matched {len(pairs):,} of {len(targets):,} customers against "
          f"{len(references):,} eligible comparison customers.")
    if not pairs:
        print("There were no comparable customers.")
        return
    _, gap, value, benchmark = min(pairs, key=lambda pair: (pair[1], pair[0]))
    print(f"Smallest gap among those matches: {round(scale * gap, 1):g} {unit} "
          f"({describe_pair(value, benchmark)}).")
    typical = median(pair[1] for pair in pairs)
    print(f"Across all matches, the median gap was {round(scale * typical, 1):g} {unit}.")


def main():
    customers = read_customers()
    profiles = profile_vectors(customers)
    print("Customers were matched by closest income, age, children and teens at "
          "home, and time as a customer, with equal weight after scaling each field. "
          "Ties in profile similarity favor the smaller gap.")

    lapsed = [(i, row["RECENCY"]) for i, row in enumerate(customers)
              if row["RECENCY"] is not None and row["RECENCY"] > LAPSED_DAYS]
    responders = [(i, row["RECENCY"]) for i, row in enumerate(customers)
                  if row["RESPONSE"] == 1 and row["RECENCY"] is not None
                  and row["RECENCY"] <= LAPSED_DAYS]
    print("\n1. Customers who last bought more than 60 days ago")
    print("Compared with similar customers who bought in the past 60 days "
          "and responded to the recorded campaign.")
    recap(closest_comparisons(lapsed, responders, profiles), lapsed, responders,
          1, "days since the last purchase",
          lambda a, b: f"{a:g} days for the lapsed customer vs. {b:g} for the responder")
    known_responses = [customers[i]["RESPONSE"] for i, _ in lapsed
                       if customers[i]["RESPONSE"] is not None]
    if known_responses:
        responded = known_responses.count(1)
        print(f"Among lapsed customers with a recorded outcome, {responded:,} of "
              f"{len(known_responses):,} ({responded / len(known_responses):.1%}) responded.")

    shares = [(i, discount_share(row)) for i, row in enumerate(customers)]
    mostly_deals = [(i, share) for i, share in shares if share is not None and share > 0.5]
    mostly_full = [(i, share) for i, share in shares if share is not None and share < 0.5]
    unavailable = sum(share is None for _, share in shares)
    evenly_split = sum(share == 0.5 for _, share in shares)
    print("\n2. Customers who mostly buy on discount")
    print("Compared with similar customers who buy at full price more than half the time. "
          "Discount share is deal purchases divided by total web, catalog and store purchases, "
          "assuming those totals include deals and all other purchases were full price.")
    print(f"Excluded {unavailable:,} records with unavailable or inconsistent shares and "
          f"{evenly_split:,} with a 50/50 split.")
    recap(closest_comparisons(mostly_deals, mostly_full, profiles), mostly_deals, mostly_full,
          100, "percentage points in discount share",
          lambda a, b: f"{a:.1%} for the discount shopper vs. {b:.1%} for the full-price shopper")
    print("\nThese are historical comparisons. The effect of a new mailing or call "
          "would need to be measured in a campaign test.")


if __name__ == "__main__":
    main()
