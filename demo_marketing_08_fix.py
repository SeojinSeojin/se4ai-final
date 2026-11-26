"""Compare lapsed and discount-heavy customers with their closest counterparts."""

import csv
from pathlib import Path
from statistics import median


DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
CHANNELS = ("NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES")
PROFILE_FIELDS = {
    "INCOME": "Household income",
    "AGE": "Age",
    "KIDHOME": "Children at home",
    "TEENHOME": "Teens at home",
    "CUSTOMER_DAYS": "Customer tenure (days)",
    "MNTTOTAL": "Recorded spending",
    "PURCHASES": "Recorded purchases",
    "NUMWEBVISITSMONTH": "Monthly website visits",
    "ACCEPTEDCMPOVERALL": "Earlier campaign offers accepted",
}


def purchase_count(customer):
    counts = [customer[name] for name in CHANNELS]
    if None in counts or min(counts) < 0:
        return None
    return sum(counts)


def load_customers():
    customers = []
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        for line, row in enumerate(csv.DictReader(source), start=2):
            customer = {"line": line}
            for header, value in row.items():
                if header.endswith("X"):
                    continue
                value = value.strip()
                customer[header.rstrip("+-")] = (
                    None if value in {"", "?"}
                    else float(value) if header[0].isupper()
                    else value
                )
            count = purchase_count(customer)
            deals = customer["NUMDEALSPURCHASES"]
            customer["PURCHASES"] = count
            customer["deal_share"] = (
                deals / count
                if count and deals is not None and 0 <= deals <= count
                else None
            )
            customers.append(customer)
    return customers


def closest_matches(targets, comparisons, fields):
    """Match each target once, allowing the same comparison to be reused."""
    scales = {}
    for field in fields:
        values = [row[field] for row in targets + comparisons if row[field] is not None]
        if values and max(values) > min(values):
            scales[field] = max(values) - min(values)

    def distance(left, right):
        # Missing values cannot make two records look artificially close.
        return sum(
            1.0 if left[field] is None or right[field] is None
            else abs(left[field] - right[field]) / scale
            for field, scale in scales.items()
        ) / len(scales)

    if not scales:
        return []
    pairs = []
    for target in targets:
        gap, _, comparison = min(
            (distance(target, row), row["line"], row) for row in comparisons
        )
        pairs.append((gap, target, comparison))
    return pairs


def recurring_difference(pairs, fields):
    """Find the single field with the most consistent direction across pairs."""
    contrasts = []
    for field, label in fields.items():
        values = [(left[field], right[field]) for _, left, right in pairs
                  if left[field] is not None and right[field] is not None]
        if not values:
            continue
        higher = sum(right > left for left, right in values)
        lower = sum(right < left for left, right in values)
        if higher != lower:
            contrasts.append((abs(higher - lower), label, higher, lower, values))
    if not contrasts:
        return
    _, label, higher, lower, values = max(contrasts, key=lambda item: item[0])
    direction = "higher" if higher > lower else "lower"
    ties = len(values) - higher - lower
    left, right = zip(*values)
    print(f"  Most consistent single difference: {label.lower()} was {direction} "
          f"in the comparison customer in {max(higher, lower):,} of {len(values):,} "
          f"pairs with known values ({ties:,} tied).")
    print(f"  Group medians across those pairs: {median(left):,.1f} vs "
          f"{median(right):,.1f}, in the order above.")


def compare(title, definition, targets, comparisons, fields, describe):
    print(f"\n{title}")
    print(f"  {definition}")
    if not targets or not comparisons:
        print("  There are too few eligible customers to make this comparison.")
        return
    pairs = closest_matches(targets, comparisons, fields)
    if not pairs:
        print("  There is too little profile information to match these groups.")
        return
    distinct = len({right["line"] for _, _, right in pairs})
    print(f"  Matched {len(pairs):,} customers to {distinct:,} distinct counterparts "
          f"from {len(comparisons):,} eligible comparison customers.")
    gap, left, right = min(pairs, key=lambda pair: pair[0])
    print(f"  Closest example (CSV rows {left['line']} and {right['line']}): "
          f"{describe(left, right)} Their average profile gap was {gap:.3%} "
          "of the observed range per measure.")
    recurring_difference(pairs, fields)


def main():
    customers = load_customers()
    lapsed = [row for row in customers
              if row["RECENCY"] is not None and row["RECENCY"] > 60]
    compare(
        "1. Who still responds after more than 60 days without a purchase?",
        "Compare lapsed customers who ignored the last campaign with lapsed responders.",
        [row for row in lapsed if row["RESPONSE"] == 0],
        [row for row in lapsed if row["RESPONSE"] == 1],
        PROFILE_FIELDS,
        lambda left, right: (
            f"Both had gone over 60 days without buying "
            f"({left['RECENCY']:g} and {right['RECENCY']:g} days). "
            "The second customer responded to the last campaign."
        ),
    )
    known_shares = [row for row in customers if row["deal_share"] is not None]
    compare(
        "2. What differs between customers who mostly buy on deals and at full price?",
        "Compare customers with over half their purchases on deals with those under half. "
        "Full-price purchases are estimated as recorded purchases without a deal. "
        "Even splits and unmeasurable shares are excluded.",
        [row for row in known_shares if row["deal_share"] > 0.5],
        [row for row in known_shares if row["deal_share"] < 0.5],
        {**PROFILE_FIELDS, "RECENCY": "Days since last purchase"},
        lambda left, right: (
            f"{left['deal_share']:.0%} vs {right['deal_share']:.0%} of purchases "
            "were made on deals."
        ),
    )
    print("\nMatches use equally weighted profile measures after scaling each to its "
          "observed range. These are past customer comparisons and do not measure "
          "whether another contact or discount would change behavior.")


if __name__ == "__main__":
    main()
