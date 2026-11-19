"""Explain two outreach decisions with evidence from comparable customers."""

from random import Random

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import OUTREACH, RESPONSE, SIGNUP, find_neighbors
from demo_marketing_04_flow import COUPON_SHARE


def shopping_history(row):
    return ", ".join(
        f"{row[field]:,.0f} {label}" if field in row else f"{label} unknown"
        for field, label in (
            ("orders", "recorded purchases"),
            ("RECENCY", "days since last purchase"),
            ("CUSTOMER_DAYS+", "days as a customer"),
        )
    )


def main():
    customers = list(load_customers())
    Random(42).shuffle(customers)
    split = len(customers) // 5
    candidates = customers[:split]
    history = [(record, row) for record, row in customers[split:]
               if row.get(RESPONSE) in (0, 1)]
    slots = int(len(candidates) * COUPON_SHARE)
    if not history or not slots:
        print("There are too few customer records or known responses for these examples.")
        return

    features = tuple(name for name in OUTREACH if name not in SIGNUP)
    closest = find_neighbors([row for _, row in history], features)
    record_by_row = {id(row): record for record, row in history}
    ranked = []
    for record, row in candidates:
        matches = closest(row)
        yes = sum(match[RESPONSE] == 1 for match in matches)
        ranked.append((yes, record, row, matches))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    cutoff = ranked[slots - 1][0]

    print(f"Assume the mail and phone budget covers {slots} of {len(candidates)} example "
          "customers (one fifth, rounded down).")
    print("We compare shopping frequency by channel, spending, days since last purchase,")
    print("time as a customer and earlier offer acceptances. We rank by how many of")
    print("the closest past customers responded. CSV row order breaks ties.")
    print("Record numbers count customer rows below the header, starting at 1.")
    print("The evidence comes from past responses. Extra sales and future retention")
    print("would need to be measured in an outreach test.")

    yes, record, row, matches = ranked[-1]
    print(f"\nWhy skip paid outreach for record {record}?")
    print(f"This customer had {shopping_history(row)}.")
    print(f"{yes} of {len(matches)} similar customers responded to the recorded campaign.")
    print(f"The last spot on the paid list went to a customer with {cutoff} responses "
          f"among {len(matches)} matches, with ties decided by CSV row order.")

    yes, record, row, matches = ranked[0]
    print(f"\nWhy contact record {record}?")
    print(f"This customer had {shopping_history(row)}.")
    print(f"{yes} of {len(matches)} similar customers responded to the recorded campaign.")
    print("Here are the five closest matches and what they did on that campaign.")
    for match in matches[:5]:
        response = "Yes" if match[RESPONSE] else "No"
        print(f"  Record {record_by_row[id(match)]} — {shopping_history(match)}. "
              f"Responded? {response}.")


if __name__ == "__main__":
    main()
