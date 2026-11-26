"""Estimate campaign response and channel purchases from similar customers."""

import csv
from statistics import mean

from demo_marketing_01_remember import CHANNELS, DATA, number


SIGNUP_FIELDS = ("AGE", "INCOME", "KIDHOME", "TEENHOME")
CALL_FIELDS = SIGNUP_FIELDS + (
    "RECENCY", "CUSTOMER_DAYS+", *CHANNELS, "COMPLAIN-",
    "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4", "ACCEPTEDCMP5",
)
RESPONSE = "RESPONSE+"
NEIGHBOR_COUNT = 30


def similar_customers(customer, history, fields, targets):
    """Find peers with known outcomes, scaling each numeric field to its range."""
    scales = {}
    for field in fields:
        values = [row[field] for row in history if row[field] is not None]
        if customer[field] is not None and values and max(values) > min(values):
            scales[field] = max(values) - min(values)

    def distance(row):
        return mean(
            abs(customer[field] - row[field]) / scale if row[field] is not None else 1
            for field, scale in scales.items()
        ) if scales else 0

    eligible = [row for row in history if all(row[target] is not None for target in targets)]
    return sorted(eligible, key=distance)[:NEIGHBOR_COUNT]


def main():
    fields = (*CALL_FIELDS, RESPONSE)
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        customers = [{field: number(row, field) for field in fields}
                     for row in csv.DictReader(source)]

    example, *history = customers
    print("Example customer from CSV line 2. Their recorded outcomes are held out.")

    peers = similar_customers(example, history, CALL_FIELDS, (RESPONSE,))
    yes_count = sum(row[RESPONSE] for row in peers)
    chance = yes_count / len(peers)
    answer = "Yes" if chance >= 0.5 else "No"
    print(f"\nWill this customer say yes to the next campaign? Best guess: {answer}.")
    print(f"{yes_count} of {len(peers)} similar customers said yes to the recorded "
          f"campaign, suggesting about a {chance:.0%} chance for this customer.")

    peers = similar_customers(example, history, SIGNUP_FIELDS, CHANNELS)
    print("\nHow often might this customer shop if they signed up today?")
    print("Using only age, income and counts of children and teens at home, "
          f"here are the average purchases among {len(peers)} similar customers.")
    for channel, label in zip(reversed(CHANNELS), ("In store", "Online", "By catalog")):
        print(f"  {label}: {mean(row[channel] for row in peers):.1f} purchases")
    print("These estimates use the purchase totals as recorded in the file. "
          "The file gives no common time window for those totals.")


if __name__ == "__main__":
    main()
