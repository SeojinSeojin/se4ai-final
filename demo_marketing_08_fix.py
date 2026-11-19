"""Compare each customer with their closest observed counterpart."""

from pathlib import Path
from statistics import median

import ezr
from demo_marketing_02_guess import HISTORY, SIGNUP, neighbor_matches
from demo_marketing_04_flow import TARGET
from demo_marketing_05_blame import PROFILE


DEALS = "NUMDEALSPURCHASES+"
CHANNEL_COUNTS = HISTORY[3:]
LABELS = {**PROFILE, **dict(zip(CHANNEL_COUNTS, (
    "Store purchases", "Online purchases", "Catalog purchases",
)))}


def compare(names, customers, counterparts, features, outcome, labels):
    if not customers or not counterparts:
        print("There are too few eligible records to make this comparison.")
        return
    print(f"Matched {len(customers):,} customers to their closest counterpart "
          f"among {len(counterparts):,} eligible records. A counterpart can match "
          "more than one customer.")
    pairs = [(row, matches[0][1]) for _, row, matches in
             neighbor_matches(names, counterparts, customers, features, outcome)]
    print("Typical difference for each matched pair (median, counterpart minus customer):")
    for name, label in labels.items():
        at = names.index(name)
        differences = [right[at] - left[at] for left, right in pairs
                       if "?" not in (left[at], right[at])]
        if differences:
            shift = median(differences)
            print(f"- {label}: {shift:+,.1f}" if shift else f"- {label}: 0")

    if outcome == DEALS:
        at = names.index(outcome)
        left, right = (median(row[at] for row in group) for group in zip(*pairs))
        typical_change = median(a[at] - b[at] for a, b in pairs)
        print(f"The matched full-price shoppers made a median of {typical_change:g} "
              f"fewer discount purchases per pair ({left:g} vs {right:g} "
              "median discount purchases across the two groups).")


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    source = ezr.csv(str(path))
    names = next(source)
    records = list(enumerate(source, start=1))
    recency, response, deals = map(names.index, ("RECENCY", TARGET, DEALS))
    channels = [names.index(name) for name in CHANNEL_COUNTS]

    inactive = [record for record in records
                if record[1][recency] != "?" and record[1][recency] > 60]
    missed, replied = ([record for record in inactive if record[1][response] == flag]
                       for flag in (0, 1))
    print("Who still responds after more than 60 days without a purchase?")
    print("Both groups were over 60 days since their last purchase. We pair customers "
          "who gave no recorded yes with customers who said yes to the last campaign, "
          "using household profile, recency, spending, purchase counts and time as a customer.")
    features = SIGNUP + HISTORY
    compare(names, missed, replied, features, TARGET,
            {name: LABELS[name] for name in ("RECENCY", "MNTTOTAL", "CUSTOMER_DAYS+")})

    discount, full_price = [], []
    for record in records:
        _, row = record
        counts = [row[i] for i in channels]
        if "?" in counts or row[deals] == "?":
            continue
        total = sum(counts)
        discounted = row[deals]
        if total <= 0 or not 0 <= discounted <= total or 2 * discounted == total:
            continue
        (discount if 2 * discounted > total else full_price).append(record)

    print("\nWhat differs between mostly discount and mostly full-price shoppers?")
    print("We use a strict majority of store, online and catalog purchases. We treat "
          "purchases outside the recorded discount count as full price. We match on "
          "household profile and shopping history, leaving discount counts out of "
          "the match.")
    compare(names, discount, full_price, features, DEALS,
            {name: LABELS[name] for name in CHANNEL_COUNTS})

    print("\nThese are observed differences between similar customers. The records "
          "cannot tell us whether changing any of these differences would make "
          "someone respond or pay full price.")


if __name__ == "__main__":
    main()
