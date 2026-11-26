"""Replay sign-ups and check when coupon recommendations level off."""

import csv
from statistics import mean, median, quantiles

from demo_marketing_01_remember import CHANNELS, DATA, number
from demo_marketing_02_guess import RESPONSE, SIGNUP_FIELDS, similar_customers


TENURE = "CUSTOMER_DAYS+"
COMPLAINT = "COMPLAIN-"
OUTCOMES = (*CHANNELS, TENURE, COMPLAINT, RESPONSE)
START_SIZE = 300
BATCH_SIZE = 100
PANEL_SIZE = 30
MIN_AGREEMENT = 0.95
REQUIRED_CHECKS = 3


def purchases(customer):
    return sum(customer[field] for field in CHANNELS)


def recommend(signup, history, purchase_cutoff, tenure_cutoff):
    peers = similar_customers(signup, history, SIGNUP_FIELDS, OUTCOMES)
    response_rate = mean(peer[RESPONSE] for peer in peers)
    send = (
        response_rate >= 0.20
        and mean(map(purchases, peers)) >= purchase_cutoff
        and mean(peer[TENURE] for peer in peers) >= tenure_cutoff
        and mean(peer[COMPLAINT] for peer in peers) <= 0.05
    )
    return send, response_rate


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        customers = [
            (reader.line_num, {field: number(row, field) for field in (*SIGNUP_FIELDS, *OUTCOMES)})
            for row in reader
        ]

    # Spread held-out sign-ups across the export and keep them fixed at every check.
    panel = customers[::len(customers) // PANEL_SIZE][:PANEL_SIZE]
    panel_lines = {line for line, _ in panel}
    records = [row for line, row in customers if line not in panel_lines]
    starter = [row for row in records[:START_SIZE] if all(row[f] is not None for f in OUTCOMES)]
    purchase_cutoff = median(map(purchases, starter))
    tenure_cutoff = quantiles([row[TENURE] for row in starter], n=4, method="inclusive")[0]

    sizes = [*range(START_SIZE, len(records), BATCH_SIZE), len(records)]
    previous = None
    stable_since = None
    stable_checks = 0
    print("When does the coupon advice settle down?")
    print(f"Start with {START_SIZE} past customer records and replay the rest in file order.")
    print(f"After each batch of up to {BATCH_SIZE}, check the same {len(panel)} held-out "
          "sign-ups using only age, income and household counts of children and teens.")
    for size in sizes:
        history = records[:size]
        recommendations = [
            recommend(signup, history, purchase_cutoff, tenure_cutoff)
            for _, signup in panel
        ]
        decisions = [send for send, _ in recommendations]
        if previous is not None:
            changes = sum(old != new for old, new in zip(previous, decisions))
            print(f"  {size - START_SIZE:,} added records | {changes} of {len(panel)} decisions changed")
            if 1 - changes / len(panel) >= MIN_AGREEMENT:
                if stable_checks == 0:
                    stable_since = size - START_SIZE
                stable_checks += 1
            else:
                stable_checks = 0
        previous = decisions

    print(f"Settled means at least {MIN_AGREEMENT:.0%} of decisions stayed the same "
          f"for {REQUIRED_CHECKS} consecutive checks and at every later check in this replay.")
    if stable_checks >= REQUIRED_CHECKS:
        print(f"That lasting run started after {stable_since:,} added records and "
              f"continued through the final check ({stable_checks} checks).")
    else:
        print("The advice had yet to meet that rule by the end of this replay.")
    print("The export is a snapshot. The replay counts records with historical data "
          "available, so it gives no calendar date for when live advice will settle.")

    print("\nShould I send each new sign-up a discount coupon?")
    print("Send when at least 20% of similar past shoppers responded to the recorded "
          f"campaign, they averaged at least {purchase_cutoff:g} purchases and "
          f"{tenure_cutoff:,.2f} days as customers, and at most 5% had a complaint.")
    print("The cutoffs use the starter group's median purchase count and lower quarter of tenure. "
          "Tenure is used as a sign of loyalty.")
    for (line, _), (send, response_rate) in zip(panel, recommendations):
        action = "Send a coupon" if send else "Skip the coupon"
        print(f"  Sign-up from CSV line {line:>4} | {action} | "
              f"{response_rate:.0%} of similar shoppers responded")
    print("Past response is a guide for targeting. How many extra purchases a coupon "
          "would generate is unknown.")


if __name__ == "__main__":
    main()
