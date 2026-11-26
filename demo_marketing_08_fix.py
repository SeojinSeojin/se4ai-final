"""Compare two outreach segments with their closest historical counterparts."""

from statistics import median

from demo_marketing_01_remember import COMPLAINT, RECENCY, RESPONSE, TENURE, read_customers
from demo_marketing_02_guess import nearest_examples


DEALS = "NUMDEALSPURCHASES+"
DEAL_SHARE = "deal_share"


def deal_share(row):
    purchases, deals = row["purchases"], row[DEALS]
    if purchases and deals is not None and 0 <= deals <= purchases:
        return deals / purchases
    return None


def show_comparison(customers, peers, features, target, measures):
    pairs = []
    for customer in customers:
        matches = nearest_examples(customer, peers, features, target)
        if matches:
            pairs.append((customer, matches[0]))

    print(f"Matched {len(pairs):,} of {len(customers):,} customers to their closest "
          f"counterpart among {len(peers):,} eligible customers. A counterpart can be reused.")
    for field, label, scale, unit in measures:
        values = [(left[field], right[field]) for left, right in pairs
                  if left[field] is not None and right[field] is not None]
        if values:
            gaps = [abs(left - right) * scale for left, right in values]
            first = median(left for left, _ in values) * scale
            second = median(right for _, right in values) * scale
            print(f"  {label} (median): {first:g} vs {second:g}. "
                  f"Gap in {unit}: {median(gaps):.3g} typical, {min(gaps):.3g} smallest.")


def main():
    rows = [row for _, row in read_customers()]
    lapsed = [row for row in rows if row[RECENCY] is not None and row[RECENCY] > 60]

    print("What separates lapsed customers from similar customers who still respond?")
    print("Among customers who last bought more than 60 days ago, we matched people who "
          "skipped the recorded campaign with people who responded.")
    print("We matched on days since the last purchase, time as a customer, "
          "complaints and total purchases.")
    show_comparison(
        [row for row in lapsed if row[RESPONSE] == 0],
        [row for row in lapsed if row[RESPONSE] == 1],
        (RECENCY, TENURE, COMPLAINT, "purchases"), RESPONSE,
        ((RECENCY, "Days since the last purchase", 1, "days"),
         ("purchases", "Total purchases", 1, "purchases")),
    )

    print("\nWhat separates discount-heavy shoppers from similar full-price shoppers?")
    print("We treat purchases without a recorded deal as full price. Each group made "
          "more than half its purchases at its respective price type.")
    print("We matched on days since the last purchase, time as a customer and total purchases.")
    for row in rows:
        row[DEAL_SHARE] = deal_share(row)
    known = [row for row in rows if row[DEAL_SHARE] is not None]
    show_comparison(
        [row for row in known if row[DEAL_SHARE] > 0.5],
        [row for row in known if row[DEAL_SHARE] < 0.5],
        (RECENCY, TENURE, "purchases"), DEAL_SHARE,
        ((DEAL_SHARE, "Purchases on a deal (%)", 100, "percentage points"),
         ("purchases", "Total purchases", 1, "purchases")),
    )


if __name__ == "__main__":
    main()
