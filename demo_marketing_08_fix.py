"""Compare customer groups using their closest observed counterparts."""

from fractions import Fraction
from itertools import chain
from pathlib import Path
from statistics import mean, median

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PROFILE = {
    "AGE": "age",
    "INCOME": "income",
    "KIDHOME": "children at home",
    "TEENHOME": "teens at home",
    "CUSTOMER_DAYS+": "days as a customer",
}


def closest_matches(table, customers, comparisons):
    """Match each customer to the closest comparison row, allowing reuse."""
    matches = []
    for customer in customers:
        distance, _, peer = min(
            (ezr.xdist(table, customer, peer), order, peer)
            for order, peer in enumerate(comparisons)
        )
        matches.append((distance, customer, peer))
    return matches


def describe_matches(matches):
    _, customer, peer = min(matches, key=lambda match: match[0])
    differences = [
        f"{label} {left:,} vs {right:,}"
        for label, left, right in zip(PROFILE.values(), customer, peer)
        if left != right
    ]
    print("  Closest profiles differ in " + ", ".join(differences) + "."
          if differences else "  The closest pair agrees on all five profile measures.")
    peer_count = len({id(peer) for _, _, peer in matches})
    print(f"  Matched {len(matches):,} customers to {peer_count:,} distinct peers.")
    return customer, peer


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    columns = {name: index for index, name in enumerate(header)}
    profile_columns = [columns[name] for name in PROFILE]
    profiles = []
    recencies = {}
    responses = {}
    deals = {}
    skipped_deals = 0
    for row in source:
        profile = [row[index] for index in profile_columns]
        # Use complete profiles so every match compares the same five measures.
        if "?" in profile:
            continue
        profiles.append(profile)
        key = id(profile)
        recencies[key] = row[columns["RECENCY"]]
        responses[key] = row[columns["RESPONSE+"]]

        discounted = row[columns["NUMDEALSPURCHASES+"]]
        channels = [row[columns[name]] for name in (
            "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"
        )]
        if discounted != "?" and "?" not in channels:
            purchases = sum(channels)
            if purchases > 0 and 0 <= discounted <= purchases:
                deals[key] = (discounted, purchases)
                continue
        skipped_deals += 1

    # Tenure is a profile measure here even though the source marks it as a goal.
    table = ezr.Tbl(chain([[name.rstrip("+") for name in PROFILE]], profiles))
    print("Similarity uses age, income, children and teens at home, and customer tenure.")
    print("Each customer is paired with their closest available peer on those measures.")
    print("\n1. Customers who last bought more than 60 days ago")
    inactive = [row for row in profiles if recencies[id(row)] != "?"
                and recencies[id(row)] > 60]
    recent_responders = [
        row for row in profiles if recencies[id(row)] != "?"
        and recencies[id(row)] <= 60 and responses[id(row)] == 1
    ]
    if inactive and recent_responders:
        matches = closest_matches(table, inactive, recent_responders)
        customer, peer = describe_matches(matches)
        left, right = recencies[id(customer)], recencies[id(peer)]
        response = {0: "did not respond", 1: "responded", "?": "response unknown"}
        print(f"  In that pair, the last purchases were {left} vs {right} days ago "
              f"(a {left - right}-day gap). The inactive customer "
              f"{response[responses[id(customer)]]} and the recent customer responded.")
        gap = median(recencies[id(a)] - recencies[id(b)] for _, a, b in matches)
        known = [responses[id(row)] for row in inactive if responses[id(row)] != "?"]
        print(f"  Across all matches, the median gap was {gap:g} days.")
        if known:
            print(f"  {sum(known):,} of {len(known):,} inactive customers with a recorded "
                  f"response responded ({mean(known):.1%}).")
    else:
        print("  There are too few eligible records to compare these groups.")

    print("\n2. Customers who mostly buy on discount")
    print("  Discount share is deal purchases divided by web, catalog and store purchases combined.")
    print(f"  Exactly half is excluded, along with {skipped_deals:,} profiles with "
          "missing counts, no purchases or inconsistent counts.")
    shares = {key: Fraction(discounted, total) for key, (discounted, total) in deals.items()}
    majority_discount = [row for row in profiles if shares.get(id(row), 0) > 0.5]
    majority_full = [row for row in profiles if shares.get(id(row), 0.5) < 0.5]
    if majority_discount and majority_full:
        matches = closest_matches(table, majority_discount, majority_full)
        customer, peer = describe_matches(matches)
        left, right = deals[id(customer)], deals[id(peer)]
        left_share, right_share = float(shares[id(customer)]), float(shares[id(peer)])
        print(f"  In that pair, {left[0]} of {left[1]} purchases were on deal "
              f"({left_share:.1%}) vs {right[0]} of {right[1]} ({right_share:.1%}), "
              f"a {(left_share - right_share) * 100:.1f}-percentage-point gap.")
        gap = median(shares[id(a)] - shares[id(b)] for _, a, b in matches)
        print(f"  Across all matches, the median discount-share gap was "
              f"{float(gap) * 100:.1f} percentage points.")
    else:
        print("  There are too few eligible records to compare these groups.")


if __name__ == "__main__":
    main()
