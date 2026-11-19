"""Compare campaign and shopping outcomes among customers with similar profiles."""

from pathlib import Path
from statistics import median

import ezr


PROFILE = {
    "INCOME": "reported income",
    "AGE": "age",
    "KIDHOME": "children at home",
    "TEENHOME": "teenagers at home",
}
CATEGORY_PREFIXES = {"MARITAL_": "marital status", "EDUCATION_": "education"}


def customer_table():
    """Use one field per profile trait and leave shopping outcomes out of matching."""
    source = iter(ezr.csv(str(Path(__file__).parent / "data/Marketing_Analytics.csv")))
    header = next(source)
    fields = {name: index for index, name in enumerate(header)}
    categories = [
        [(index, name.removeprefix(prefix).lower()) for index, name in enumerate(header)
         if name.startswith(prefix) and not name.endswith("X")]
        for prefix in CATEGORY_PREFIXES
    ]

    def category(row, indicators):
        values = [label for index, label in indicators if row[index] == 1]
        return values[0] if len(values) == 1 else "?"

    original_rows = list(source)

    def rows():
        yield [*PROFILE, "marital", "education"]
        for row in original_rows:
            profile = [row[fields[name]] for name in PROFILE]
            profile.extend(category(row, group) for group in categories)
            yield profile

    return ezr.Tbl(rows()), original_rows, fields


def nearest_pairs(profiles, targets, peers):
    """Match each target to its nearest eligible peer, allowing peer reuse."""
    pairs = []
    for target in targets:
        distance, peer = min(
            (ezr.xdist(profiles, profiles.rows[target], profiles.rows[peer]), peer)
            for peer in peers
        )
        pairs.append((distance, target, peer))
    return pairs


def describe_match(profiles, target, peer):
    labels = [*PROFILE.values(), *CATEGORY_PREFIXES.values()]
    left, right = profiles.rows[target], profiles.rows[peer]
    differences = [
        f"{label} ({a} vs {b})"
        for label, a, b in zip(labels, left, right)
        if a != b or a == "?"
    ]
    if differences:
        return "Profile differences in the same order as above (" + "; ".join(differences) + ")."
    return "The two customers have identical recorded profiles on the traits used for matching."


def report_response(profiles, rows, fields):
    recency, response = (fields[name] for name in ("RECENCY", "RESPONSE+"))
    stale = [
        i for i, row in enumerate(rows)
        if row[recency] != "?" and row[recency] > 60
    ]
    targets = [i for i in stale if rows[i][response] == 0]
    peers = [i for i in stale if rows[i][response] == 1]

    print("Customers who last bought more than 60 days ago")
    print(f"{len(peers)} of {len(peers) + len(targets)} customers with a recorded "
          "campaign outcome responded.")
    if not targets or not peers:
        print("There are too few eligible customers to compare responders and nonresponders.")
        return

    pairs = nearest_pairs(profiles, targets, peers)
    _, target, peer = min(pairs)
    print("In the closest profile match, the customer who did not respond last "
          f"bought {rows[target][recency]} days ago. The customer who responded "
          f"last bought {rows[peer][recency]} days ago "
          f"(a gap of {abs(rows[target][recency] - rows[peer][recency])} days).")
    print(describe_match(profiles, target, peer))
    typical_gap = median(rows[target][recency] - rows[peer][recency]
                         for _, target, peer in pairs)
    print(f"Across {len(pairs)} matches, the median gap in days since purchase "
          f"(nonresponder minus responder) was {typical_gap:+g} days.")


def report_discounts(profiles, rows, fields):
    deals = fields["NUMDEALSPURCHASES+"]
    channels = [fields[name] for name in (
        "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"
    )]
    counts = {}
    targets, peers = [], []
    for i, row in enumerate(rows):
        channel_counts = [row[channel] for channel in channels]
        discounted = row[deals]
        if discounted == "?" or "?" in channel_counts:
            continue
        total = sum(channel_counts)
        if total <= 0 or not 0 <= discounted <= total or 2 * discounted == total:
            continue
        counts[i] = discounted, total
        (targets if 2 * discounted > total else peers).append(i)

    print("\nCustomers who mostly buy on discount")
    print("Discount share is the number of deal purchases divided by purchases "
          "across web, catalog and stores. The rest are treated as full-price purchases. "
          "Mostly means more than half.")
    if not targets or not peers:
        print("There are too few eligible customers to compare purchasing habits.")
        return

    pairs = nearest_pairs(profiles, targets, peers)
    _, target, peer = min(pairs)
    first_deals, first_total = counts[target]
    second_deals, second_total = counts[peer]
    gap = first_deals / first_total - second_deals / second_total
    print(f"In the closest profile match, the discount shopper used deals on "
          f"{first_deals} of {first_total} purchases ({first_deals / first_total:.1%}). "
          f"The mostly full-price shopper used deals on {second_deals} of "
          f"{second_total} ({second_deals / second_total:.1%}). "
          f"The gap was {100 * gap:.1f} percentage points.")
    print(describe_match(profiles, target, peer))
    shares = {i: discounted / total for i, (discounted, total) in counts.items()}
    typical_gap = median(shares[target] - shares[peer] for _, target, peer in pairs)
    print(f"Across {len(pairs)} matches, the median discount-share gap was "
          f"{100 * typical_gap:.1f} percentage points.")


def main():
    profiles, rows, fields = customer_table()
    print("Customer similarity is based on income, age, children and teenagers "
          "at home, marital status and education. A peer can match more than one customer.")
    print()
    report_response(profiles, rows, fields)
    report_discounts(profiles, rows, fields)


if __name__ == "__main__":
    main()
