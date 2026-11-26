"""Compare shoppers with their closest counterparts in the customer export."""

import csv
from statistics import median

from demo_marketing_01_remember import CHANNELS, DATA, number
from demo_marketing_02_guess import CALL_FIELDS, RESPONSE, similar_customers
from demo_marketing_04_flow import purchases


RECENCY = "RECENCY"
DEALS = "NUMDEALSPURCHASES+"
INACTIVE_DAYS = 60


def matched_pairs(group, comparison, fields):
    if not comparison:
        return []
    return [(row, similar_customers(row, comparison, fields, ())[0]) for row in group]


def show_inactivity(customers):
    inactive = [row for row in customers if row[RECENCY] is not None
                and row[RECENCY] > INACTIVE_DAYS]
    responders = [row for row in inactive if row[RESPONSE] == 1]
    nonresponders = [row for row in inactive if row[RESPONSE] == 0]

    print("What is the smallest gap between inactive shoppers and similar responders?")
    print(f"Among shoppers whose last purchase was over 60 days ago in the export, "
          f"{len(responders):,} of {len(responders) + len(nonresponders):,} with a known "
          "result accepted the last offer.")
    fields = tuple(field for field in CALL_FIELDS if field != RECENCY)
    pairs = matched_pairs(nonresponders, responders, fields)
    if pairs:
        row, peer = min(pairs, key=lambda pair: abs(pair[0][RECENCY] - pair[1][RECENCY]))
        gap = abs(row[RECENCY] - peer[RECENCY])
        print(f"The smallest gap in time since purchase between closest matches was "
              f"{gap} days. CSV line {row['line']} (did not accept) was at {row[RECENCY]} days "
              f"and line {peer['line']} (accepted) was at {peer[RECENCY]} days.")
        print(f"Across {len(pairs):,} matches, the typical absolute gap was "
              f"{median(abs(a[RECENCY] - b[RECENCY]) for a, b in pairs):g} days.")
    else:
        print("There were too few records to compare the two groups.")


def deal_share_gap(pair):
    row, peer = pair
    return row[DEALS] / purchases(row) - peer[DEALS] / purchases(peer)


def show_discounts(customers):
    deal_buyers, full_price_buyers = [], []
    excluded = 0
    for row in customers:
        if any(row[field] is None for field in (*CHANNELS, DEALS)):
            excluded += 1
            continue
        total, deals = purchases(row), row[DEALS]
        if total <= 0 or not 0 <= deals <= total:
            excluded += 1
        elif 2 * deals > total:
            deal_buyers.append(row)
        elif 2 * deals < total:
            full_price_buyers.append(row)

    print("\nHow small is the difference between discount and full-price shoppers?")
    print(f"{len(deal_buyers):,} shoppers made more than half their purchases on a deal. "
          f"{len(full_price_buyers):,} made more than half without a recorded deal. "
          f"Even splits were left out, as were {excluded:,} records with missing, zero "
          "or inconsistent purchase totals or missing deal counts.")
    pairs = matched_pairs(deal_buyers, full_price_buyers, CALL_FIELDS)
    if pairs:
        row, peer = min(pairs, key=deal_share_gap)
        print(f"The smallest gap between closest matches was {deal_share_gap((row, peer)) * 100:.1f} "
              f"percentage points. CSV line {row['line']} had {row[DEALS]} of {purchases(row)} "
              f"purchases on a deal, and line {peer['line']} had {peer[DEALS]} of "
              f"{purchases(peer)}. The typical gap was {median(map(deal_share_gap, pairs)) * 100:.1f} points.")
    else:
        print("There were too few records to compare the two groups.")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        customers = [
            {"line": reader.line_num, **{field: number(row, field)
                                        for field in (*CALL_FIELDS, RESPONSE, DEALS)}}
            for row in reader
        ]

    print("Each shopper is paired with the closest match in the comparison group using "
          "age, income, household, shopping and earlier campaign history. The first "
          "comparison holds out days since last purchase when finding matches. "
          "CSV line numbers include the header.")
    show_inactivity(customers)
    show_discounts(customers)
    print("\nThese are differences in past records. The data cannot tell whether changing "
          "purchase timing or offering fewer deals would change a shopper's behavior.")


if __name__ == "__main__":
    main()
