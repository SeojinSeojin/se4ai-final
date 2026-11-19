"""Compare each customer segment with its closest historical peers."""

from statistics import mean, median

from demo_marketing_01_remember import CHANNELS, purchase_count, read_customers
from demo_marketing_02_guess import RESPONSE, SIGNUP, nearest_customers
from demo_marketing_04_flow import TENURE


DEALS = "NUMDEALSPURCHASES+"
EARLIER_OFFERS = "ACCEPTEDCMPOVERALL"
FEATURES = (*SIGNUP, TENURE, "RECENCY", *CHANNELS)


def matched_pairs(rows, segment, peers, target):
    """Match each source customer to one peer, allowing peers to be reused."""
    reference = [row for row in rows if peers(row)]
    for row in rows:
        if segment(row):
            matches = nearest_customers(reference, row, FEATURES, target)
            if matches:
                yield row, matches[0]


def deal_share(row):
    if any(row[name] is None for name in (*CHANNELS, DEALS)):
        return None
    total = purchase_count(row)
    if total > 0 and 0 <= row[DEALS] <= total:
        return row[DEALS] / total
    return None


def main():
    rows = [dict(items) for items in dict.fromkeys(
        tuple(row.items()) for _, row in read_customers()
    )]
    print("Each customer is compared with their closest eligible historical peer "
          "based on household details, customer tenure, days since last purchase, "
          "and purchase counts by channel. A peer can match more than one customer.")

    print("\n1. Among customers who last bought more than 60 days ago, what differs "
          "between those who did and didn’t respond?")
    lapsed = [row for row in rows if row["RECENCY"] is not None and row["RECENCY"] > 60]
    pairs = list(matched_pairs(lapsed, lambda row: row[RESPONSE] == 0,
                              lambda row: row[RESPONSE] == 1, RESPONSE))
    offer_pairs = [(a[EARLIER_OFFERS] > 0, b[EARLIER_OFFERS] > 0) for a, b in pairs
                   if a[EARLIER_OFFERS] is not None and b[EARLIER_OFFERS] is not None]
    if pairs:
        gaps = [abs(a["RECENCY"] - b["RECENCY"]) for a, b in pairs]
        print(f"  Across {len(pairs):,} matches, the typical pair was {median(gaps):g} days "
              f"apart in time since their last purchase. The smallest gap was {min(gaps):g} days.")
    if offer_pairs:
        ignored, replied = zip(*offer_pairs)
        print(f"  {mean(ignored):.1%} of nonresponders had accepted an earlier offer, "
              f"compared with {mean(replied):.1%} of their matched responders. "
              "Past offer acceptance is a signal Sam can check before paying for outreach.")
    else:
        print("  There are too few matches with earlier offer records to compare.")

    print("\n2. How different are mostly-discount shoppers from similar mostly-full-price shoppers?")
    print("  Mostly means more than half of recorded purchases. Purchases without a "
          "recorded deal count as full price, and half-and-half shoppers are left out.")
    shoppers = [{**row, "deal_share": share} for row in rows
                if (share := deal_share(row)) is not None]
    pairs = list(matched_pairs(shoppers, lambda row: row["deal_share"] > 0.5,
                              lambda row: row["deal_share"] < 0.5, "deal_share"))
    if pairs:
        discount, full_price = zip(*pairs)
        discount_share = median(row["deal_share"] for row in discount)
        full_price_share = median(row["deal_share"] for row in full_price)
        gaps = [(a["deal_share"] - b["deal_share"]) * 100 for a, b in pairs]
        print(f"  Across {len(pairs):,} matches, the median share of purchases on a deal "
              f"was {discount_share:.0%} for discount shoppers and {full_price_share:.0%} "
              f"for their closest full-price peers. The typical gap within a pair was "
              f"{median(gaps):.0f} percentage points. The smallest was {min(gaps):.1f} points.")
        print("  These purchase histories show how the groups shop. They cannot tell us "
              "how either group would respond to a change in price.")
    else:
        print("  There are too few comparable purchase records to match these groups.")


if __name__ == "__main__":
    main()
