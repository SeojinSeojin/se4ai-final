"""Compare each customer with the closest observed customer in the other group."""

from pathlib import Path
from statistics import median

import ezr
from demo_marketing_02_guess import CAMPAIGN, fit
from demo_marketing_04_flow import PURCHASES, RESPONSE, TENURE


PROFILE_LABELS = {
    **dict(zip(PURCHASES, ("Online purchases", "Catalog purchases", "Store purchases"))),
    "RECENCY": "Days since last purchase",
    "CUSTOMER_DAYS": "Days as a customer",
    "INCOME": "Reported income",
    "AGE": "Age",
    "KIDHOME": "Children at home",
    "TEENHOME": "Teens at home",
    **{f"ACCEPTEDCMP{i}": f"Accepted earlier offer {i} (1 means yes)" for i in range(1, 6)},
}


def compare(source, features, left, right, describe):
    if not left or not right:
        print("There are too few records with known outcomes to make this comparison.")
        return

    model = fit(source, source.rows, features, set())
    matches = []
    for number, row in left:
        distance, peer_number, peer = min(
            (ezr.xdist(model, row, candidate), candidate_number, candidate)
            for candidate_number, candidate in right
        )
        matches.append((distance, number, peer_number, row, peer))

    distance, number, peer_number, row, peer = min(matches)
    print(f"Matched {len(matches):,} customers to their closest profile among "
          f"{len(right):,} comparison customers. A peer can match more than once.")
    print(f"Closest pair (profile difference {distance:.1%} on a 0–100% scale)")
    print(f"  Record {number:,} — {describe(row)}")
    print(f"  Record {peer_number:,} — {describe(peer)}")
    gaps = sorted(model.x, key=lambda col: ezr.gap(col, row[col.at], peer[col.at]),
                  reverse=True)
    differences = [col for col in gaps if row[col.at] != peer[col.at]]
    if differences:
        print("Largest differences in the details used to match this pair")
        for col in differences[:3]:
            print(f"  {PROFILE_LABELS[col.txt]} — {row[col.at]} vs {peer[col.at]}")
    else:
        print("The recorded details used for matching are identical for this pair.")
    print(f"Across all matches, the typical profile difference was "
          f"{median(match[0] for match in matches):.1%} (median).")


def main():
    source = ezr.Tbl(ezr.csv(str(Path(__file__).with_name("data") / "Marketing_Analytics.csv")))
    columns = {name: i for i, name in enumerate(source.names)}
    recency, response, deals, tenure = (
        columns[name] for name in ("RECENCY", RESPONSE, "NUMDEALSPURCHASES+", TENURE)
    )
    channels = [columns[name] for name in PURCHASES]
    records = list(enumerate(source.rows, 1))

    def purchases(row):
        return sum(row[i] for i in channels)

    def shopping(row):
        total = "unknown" if any(row[i] == "?" for i in channels) else purchases(row)
        return f"{total} recorded purchases, {row[tenure]} days as a customer"

    def campaign(row):
        outcome = "responded" if row[response] == 1 else "did not respond"
        return f"last bought {row[recency]} days ago, {outcome}, {shopping(row)}."

    print("What separates customers who last bought over two months ago "
          "from similar customers who still responded?")
    print("Both groups last bought more than 60 days ago. We compare shopping by "
          "channel, past offers, time as a customer, age, income and household details.")
    lapsed = [(number, row) for number, row in records
              if row[recency] != "?" and row[recency] > 60]
    compare(source, CAMPAIGN - {"RECENCY"},
            [pair for pair in lapsed if pair[1][response] == 0],
            [pair for pair in lapsed if pair[1][response] == 1], campaign)

    print("\nWhat separates mostly discount shoppers from similar mostly full-price shoppers?")
    print("We use the share of purchases recorded as deals, using online, catalog "
          "and store purchases as the total. Mostly means more than half.")
    print("We skip ties, unknown counts and records where the counts do not add up.")
    print("We match on the same profile details as above, plus days since the last purchase.")

    discount, full_price = [], []
    for number, row in records:
        if any(row[i] == "?" for i in [deals, *channels]):
            continue
        total = purchases(row)
        if not 0 <= row[deals] <= total or 2 * row[deals] == total:
            continue
        group = discount if 2 * row[deals] > total else full_price
        group.append((number, row))

    def price(row):
        total = purchases(row)
        return (f"{row[deals]} of {total} purchases on deal ({row[deals] / total:.0%}), "
                f"{row[tenure]} days as a customer.")

    compare(source, CAMPAIGN, discount, full_price, price)
    print("\nRecord numbers start at 1 after the header. These are comparisons "
          "of past behavior. They cannot show what would change a customer's behavior.")


if __name__ == "__main__":
    main()
