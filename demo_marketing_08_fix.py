"""Compare overdue and discount-heavy shoppers with similar customers."""

from statistics import median

from demo_marketing_01_remember import CHANNELS, RESPONSE, TENURE, customers, purchases
from demo_marketing_02_guess import PROFILE, nearest

RECENCY = "RECENCY"
DEALS = "NUMDEALSPURCHASES+"
VISITS = "NUMWEBVISITSMONTH+"
MATCH_ON = PROFILE + (TENURE,)
SHOPPING = (
    ("Store purchases", CHANNELS[0]),
    ("Web purchases", CHANNELS[1]),
    ("Catalog purchases", CHANNELS[2]),
    ("Monthly website visits", VISITS),
)
OVERDUE_DAYS = 60


def deal_share(row):
    total, deals = purchases(row), row[DEALS]
    if total and deals is not None and 0 <= deals <= total:
        return deals / total
    return None


def compare(title, group, peers, measures):
    print(f"\n{title}")
    if not group or not peers:
        print("There are too few records to make this comparison.")
        return

    pairs = [(row, nearest(row, peers, MATCH_ON, "eligible")[0]) for row in group]
    print(f"Matched {len(pairs):,} shoppers to their closest records from "
          f"{len(peers):,} comparison shoppers. A comparison shopper can be reused.")

    differences = []
    for label, column in measures:
        values = [row[column] for rows in (group, peers) for row in rows
                  if row[column] is not None]
        gaps = [peer[column] - row[column] for row, peer in pairs
                if None not in (row[column], peer[column])]
        if gaps:
            change = median(gaps)
            direction = f"{abs(change):g} {'more' if change > 0 else 'fewer'}" if change else "no difference"
            print(f"  {label}: {direction} for the comparison shoppers "
                  f"(median of {len(gaps):,} matched differences).")
            if change:
                differences.append((abs(change) / (max(values) - min(values)), label, direction))

    if differences:
        smallest = min(score for score, _, _ in differences)
        answer = ", ".join(f"{label.lower()} ({direction})"
                           for score, label, direction in differences if score == smallest)
        print(f"Smallest nonzero typical difference after adjusting for each measure's range: {answer}.")
    else:
        print("The available measures show no nonzero median difference.")


def main():
    unique = {tuple(row.items()): row for _, row in customers()}
    rows = [dict(row, eligible=True) for row in unique.values()
            if all(row[column] is not None for column in MATCH_ON)]
    print("We match distinct records with known income, age, children and teens at home,")
    print("and time as a customer. Each of those measures gets equal weight after scaling.")

    recent = [row for row in rows if row[RECENCY] is not None and row[RECENCY] <= OVERDUE_DAYS]
    overdue = [row for row in rows if row[RECENCY] is not None and row[RECENCY] > OVERDUE_DAYS]
    compare("1. Over 60 days since last purchase vs recent shoppers who responded",
            overdue, [row for row in recent if row[RESPONSE] == 1], SHOPPING)

    shares = [(row, deal_share(row)) for row in rows]
    print("\nWe count recorded deals as discounted purchases and use the remaining purchases")
    print("as a proxy for full-price purchases. Mostly means more than half.")
    compare("2. Mostly discounted purchases vs mostly full-price purchases",
            [row for row, share in shares if share is not None and share > 0.5],
            [row for row, share in shares if share is not None and share < 0.5],
            (("Days since last purchase", RECENCY),) + SHOPPING)

    print("\nThese are differences in past shopping records. The records cannot tell us")
    print("whether changing any of these behaviors would improve campaign response.")


if __name__ == "__main__":
    main()
