"""Explain who to prioritize for limited mail and phone outreach."""

from random import Random
from statistics import median

from demo_marketing_01_remember import (
    FEATURES, RESPONSE, TENURE, average, load_customers, purchases,
)
from demo_marketing_02_guess import similar_customers
from demo_marketing_04_flow import MIN_RESPONSE


PANEL_SIZE = 20


def main():
    customers = load_customers()
    data_rows = {id(customer): row for row, customer in enumerate(customers, 1)}
    Random(42).shuffle(customers)
    panel, history = customers[:PANEL_SIZE], customers[PANEL_SIZE:]
    purchase_cutoff = median(count for customer in history
                             if (count := purchases(customer)) is not None)
    tenure_cutoff = median(customer[TENURE] for customer in history
                           if customer[TENURE] is not None)
    features = (*FEATURES, *(f"ACCEPTEDCMP{i}" for i in range(1, 6)))

    print(f"Mail and phone outreach review for {len(panel)} sample customers")
    print("Data row 1 is the first customer below the CSV header.")
    print(f"Prioritize customers with at least {purchase_cutoff:g} recorded purchases,")
    print(f"at least {tenure_cutoff:,.0f} days as a customer, and a campaign response")
    print(f"rate of at least {MIN_RESPONSE:.0%} among similar customers.")
    print("The buying and tenure cutoffs are the midpoints in the comparison group.")
    print("Past buying and time as a customer are clues about future shopping and loyalty.")
    print("We compare purchases by channel, spending, time since the last purchase,")
    print("time as a customer, and which earlier offers customers accepted.")

    for customer, matches in zip(
        panel, similar_customers(history, panel, features, RESPONSE)
    ):
        count = purchases(customer)
        tenure = customer[TENURE]
        replies = sum(match[RESPONSE] == 1 for match in matches)
        rate = average(matches, RESPONSE)
        response = f"{replies} of {len(matches)} similar customers responded ({rate:.0%})"
        reasons = []
        if count is None:
            reasons.append("purchase records are incomplete")
        elif count < purchase_cutoff:
            reasons.append(f"only {count:g} recorded purchases, below {purchase_cutoff:g}")
        if tenure is None:
            reasons.append("time as a customer is missing")
        elif tenure < tenure_cutoff:
            reasons.append(f"{tenure:,.0f} days as a customer, below {tenure_cutoff:,.0f}")
        if rate < MIN_RESPONSE:
            reasons.append(f"{response}, below the {MIN_RESPONSE:.0%} cutoff")

        row = data_rows[id(customer)]
        if reasons:
            print(f"\nData row {row} — Skip paid outreach because " + " and ".join(reasons) + ".")
        else:
            print(f"\nData row {row} — Prioritize for outreach.")
            print(f"  {count:g} recorded purchases and {tenure:,.0f} days as a customer.")
            print(f"  {response}. Here are the five closest matches:")
            for match in matches[:5]:
                reply = "Yes" if match[RESPONSE] == 1 else "No"
                print(f"    Data row {data_rows[id(match)]} — Responded? {reply}")


if __name__ == "__main__":
    main()
