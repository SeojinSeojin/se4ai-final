"""Compare lapsed shoppers and discount shoppers with their closest peers."""

from statistics import mean

from demo_marketing_01_remember import load_customers, purchases
from demo_marketing_02_guess import RESPONSE, SIGNUP_FIELDS, similar_customers

DEALS = "NUMDEALSPURCHASES+"


def deal_share(row):
    total = purchases(row)
    deals = row[DEALS]
    if total and deals is not None and 0 <= deals <= total:
        return deals / total
    return None


def closest_pairs(customers, peers, fields):
    for customer in customers:
        matches = similar_customers(customer, peers, fields, ())
        if matches:
            yield customer, matches[0]


def print_comparison(pairs, measure, label, fmt):
    if not pairs:
        print("There were too few comparable records to make a match.")
        return
    customers, peers = zip(*pairs)
    first = mean(map(measure, customers))
    second = mean(map(measure, peers))
    print(f"Across {len(pairs):,} matched shoppers, {label} averaged "
          f"{first:{fmt}} for the shoppers in question and {second:{fmt}} "
          "for their closest peers.")


def main():
    rows = [row for _, row in load_customers()]
    print("Each shopper is compared with their closest peer by age, income, "
          "and the number of children and teens at home. A peer can be used more than once.")

    print("\nShoppers who last bought more than 60 days ago")
    lapsed = [row for row in rows if row["RECENCY"] is not None and row["RECENCY"] > 60]
    responders = [row for row in lapsed if row[RESPONSE] == 1]
    nonresponders = [row for row in lapsed if row[RESPONSE] == 0]
    pairs = list(closest_pairs(nonresponders, responders, SIGNUP_FIELDS))
    print(f"{len(responders):,} of {len(responders) + len(nonresponders):,} lapsed "
          "shoppers with a recorded answer said yes to the last campaign.")
    print_comparison(pairs, lambda row: row["RECENCY"], "days since the last purchase", ".1f")
    if pairs:
        gap = min(abs(a["RECENCY"] - b["RECENCY"]) for a, b in pairs)
        print(f"The smallest gap in time since the last purchase was {gap:g} days.")
    pairs = [(a, b) for a, b in pairs
             if a["ACCEPTEDCMPOVERALL"] is not None and b["ACCEPTEDCMPOVERALL"] is not None]
    print_comparison(pairs, lambda row: row["ACCEPTEDCMPOVERALL"] > 0,
                     "the share who accepted an earlier campaign", ".1%")

    print("\nShoppers who buy mostly on discount")
    print("We count a shopper as buying mostly on discount when deals account for "
          "more than half of recorded purchases, and mostly at full price when "
          "deals account for less than half.")
    discount, full_price = [], []
    for row in rows:
        share = deal_share(row)
        if share is not None and share != 0.5:
            (discount if share > 0.5 else full_price).append(row)
    pairs = list(closest_pairs(discount, full_price, SIGNUP_FIELDS))
    print_comparison(pairs, deal_share, "the share of purchases made on a deal", ".1%")
    if pairs:
        a, b = min(pairs, key=lambda pair: deal_share(pair[0]) - deal_share(pair[1]))
        print(f"The smallest gap among these matches was "
              f"{100 * (deal_share(a) - deal_share(b)):.1f} percentage points "
              f"({deal_share(a):.1%} versus {deal_share(b):.1%} of purchases on a deal).")
    print_comparison(pairs, purchases, "the number of recorded purchases", ".1f")


if __name__ == "__main__":
    main()
