"""Compare each customer with their closest observed counterpart."""

from statistics import mean, median

from demo_marketing_01_remember import RESPONSE, purchases, read_customers
from demo_marketing_02_guess import SIGNUP, nearest_customers
from demo_marketing_03_certify import earlier_response


FEATURES = SIGNUP + ("RECENCY", "Purchases")
DEALS = "NUMDEALSPURCHASES+"


def deal_share(row):
    total = row["Purchases"]
    deals = row[DEALS]
    if total and deals is not None and 0 <= deals <= total:
        return deals / total
    return None


def match(customers, measure, target, counterpart):
    eligible = [(line, row) for line, row in customers if target(row[measure])]
    candidates = [(line, row) for line, row in customers if counterpart(row[measure])]
    if not candidates or not eligible:
        print("There are too few customers with the required records to compare.")
        return []

    pairs = [
        (row, nearest_customers(row, candidates, FEATURES, (measure,))[0][1])
        for _, row in eligible
    ]
    days, orders = (
        median(abs(other[name] - row[name]) for row, other in pairs)
        for name in ("RECENCY", "Purchases")
    )
    print(f"Matched {len(pairs):,} customers to their closest counterparts "
          f"among {len(candidates):,} candidates. A counterpart can be reused.")
    print(f"The typical pair differed by {days:g} days since the last purchase "
          f"and {orders:g} total purchases (median gaps).")
    return pairs


def main():
    customers = []
    for line, row in read_customers():
        row["Purchases"] = purchases(row)
        if all(row[name] is not None for name in FEATURES):
            row["Deal share"] = deal_share(row)
            customers.append((line, row))

    print("Each match uses age, income, children and teens at home, days since "
          "the last purchase, and total purchases. Each field is scaled by "
          "how much it varies among the candidates.")

    print("\n1. What differs between lapsed customers who skipped the last offer "
          "and lapsed customers who accepted it?")
    print("Lapsed means more than 60 days since the last purchase.")
    lapsed = [(line, row) for line, row in customers if row["RECENCY"] > 60]
    pairs = match(lapsed, RESPONSE, lambda value: value == 0, lambda value: value == 1)
    earlier = [
        (first, second) for row, other in pairs
        if (first := earlier_response(row)) is not None
        and (second := earlier_response(other)) is not None
    ]
    if earlier:
        skipped, accepted = map(mean, zip(*earlier))
        print(f"Among those matched pairs, {skipped:.1%} of customers who skipped "
              f"the last offer had accepted an earlier one, versus {accepted:.1%} "
              f"of their counterparts ({len(earlier):,} pairs with known history).")

    print("\n2. How much more often do discount shoppers buy on deals than "
          "their closest mostly full-price counterparts?")
    print("We treat purchases without a recorded deal as full price. "
          "Mostly means more than half of recorded purchases.")
    pairs = match(
        customers, "Deal share",
        lambda share: share is not None and share > 0.5,
        lambda share: share is not None and share < 0.5,
    )
    if pairs:
        discount, full_price = (
            median(row["Deal share"] for row in group) for group in zip(*pairs)
        )
        gap = median(row["Deal share"] - other["Deal share"] for row, other in pairs)
        print(f"Discount shoppers bought on deals for a median {discount:.1%} of "
              f"purchases, versus {full_price:.1%} for their closest counterparts. "
              f"The median gap within a pair was {gap * 100:.1f} percentage points.")

    print("\nThese comparisons describe past behavior. They do not establish "
          "what would make someone respond or pay full price.")


if __name__ == "__main__":
    main()
