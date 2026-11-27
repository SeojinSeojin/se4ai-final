"""Compare customer groups with their closest observed peers."""

from statistics import median

from demo_marketing_01_remember import read_customers
from demo_marketing_02_guess import RESPONSE, SIGNUP, make_neighbor_finder


DEALS = "NUMDEALSPURCHASES+"
RECENCY = "RECENCY"
EARLIER_OFFERS = "ACCEPTEDCMPOVERALL"
MATCH_FIELDS = dict(zip(
    SIGNUP + (RECENCY, "purchases"),
    ("age", "income", "children at home", "teens at home",
     "days since last purchase", "recorded purchases"),
))


def closest_pairs(customers, peers, measure):
    by_record = {row["record"]: row for row in peers}
    find_neighbors = make_neighbor_finder(peers, MATCH_FIELDS, measure)
    pairs = []
    for customer in customers:
        neighbors = find_neighbors(customer)
        if neighbors:
            distance, record, _ = neighbors[0]
            pairs.append((distance, customer, by_record[record]))
    return pairs


def report(pairs, measure, label, fmt):
    if not pairs:
        print("There were too few comparable records to make a match.")
        return

    _, customer, peer = min(pairs, key=lambda pair: pair[0])
    print(f"Closest pair by profile (data rows {customer['record']} and {peer['record']})")
    print(f"  {label}: {customer[measure]:{fmt}} vs {peer[measure]:{fmt}}.")
    differences = [
        f"{label} {customer[key]:,.0f} vs {peer[key]:,.0f}"
        for key, label in MATCH_FIELDS.items()
        if customer[key] is not None and peer[key] is not None
        and customer[key] != peer[key]
    ]
    print("  Profile differences on file: " + (", ".join(differences) or "none") + ".")
    gap = median(match[measure] - row[measure] for _, row, match in pairs)
    gap_text = f"{gap * 100:+.1f} percentage points" if fmt.endswith("%") else f"{gap:+.0f}"
    print(f"Across {len(pairs):,} matched customers, the median peer-minus-customer "
          f"difference in {label.lower()} was {gap_text}.")


def main():
    customers = list(read_customers())
    dormant = [row for row in customers if row[RECENCY] is not None and row[RECENCY] > 60
               and row[EARLIER_OFFERS] is not None]

    print("What sets long-inactive customers apart from peers who still respond?")
    print("We compare customers who last shopped more than 60 days ago and did not "
          "respond to the latest campaign with equally inactive customers who responded.")
    print("We match on age, income, children and teens at home, days since the last "
          "purchase, and number of purchases.")
    pairs = closest_pairs(
        [row for row in dormant if row[RESPONSE] == 0],
        [row for row in dormant if row[RESPONSE] == 1],
        EARLIER_OFFERS,
    )
    report(pairs, EARLIER_OFFERS, "Earlier offers accepted", ".0f")

    print("\nHow different are customers who mostly buy on discount from full-price peers?")
    print("We divide deal purchases by total web, catalog and store purchases. "
          "Above half counts as mostly on discount, below half as mostly full price.")
    print("We match on age, income, children and teens at home, days since the last "
          "purchase, and number of purchases.")
    shoppers = []
    for row in customers:
        total, deals = row["purchases"], row[DEALS]
        if total and deals is not None and 0 <= deals <= total:
            shoppers.append(dict(row, deal_share=deals / total))

    pairs = closest_pairs(
        [row for row in shoppers if row["deal_share"] > 0.5],
        [row for row in shoppers if row["deal_share"] < 0.5],
        "deal_share",
    )
    report(pairs, "deal_share", "Share of purchases on a deal", ".1%")


if __name__ == "__main__":
    main()
