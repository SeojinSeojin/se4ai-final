"""Explain paid outreach decisions using shopping history and past responses."""

from random import Random

from demo_marketing_01_remember import RESPONSE, TENURE, read_customers
from demo_marketing_02_guess import CAMPAIGN_FIELDS, similar_customers
from demo_marketing_04_flow import SEND_THRESHOLD


def shopping_history(customer):
    details = []
    for field, label in (
        ("purchases", "purchases"),
        ("RECENCY", "days since last purchase"),
        (TENURE, "days as a customer"),
    ):
        value = customer[field]
        details.append(f"{value:,.0f} {label}" if value is not None else f"{label} unknown")
    return ", ".join(details)


def main():
    records = list(read_customers())
    Random(42).shuffle(records)
    examples, history = records[:300], records[300:]
    find_similar = similar_customers(history, CAMPAIGN_FIELDS, (RESPONSE,))

    print("Who should Sam spend the mail and phone budget on?")
    print("For this demo, prioritize customers with 18 or more purchases, a purchase")
    print(f"in the last 30 days, and at least {SEND_THRESHOLD:.0%} past response among similar shoppers.")
    print("These cutoffs are budget assumptions. Time as a customer describes past loyalty.")
    print("Future response and retention are unknown. Use CSV row numbers to look up records.")
    print(f"The {len(examples)} customers considered for these examples are held out of the comparison group.")

    decisions = {}
    for row, customer in examples:
        if customer["purchases"] is None or customer["RECENCY"] is None:
            continue
        neighbors = find_similar(customer)
        if not neighbors:
            continue
        answered = sum(peer[RESPONSE] == 1 for _, peer in neighbors)
        reasons = []
        if customer["purchases"] < 18:
            reasons.append("They have fewer than 18 recorded purchases across web, catalog and stores.")
        if customer["RECENCY"] > 30:
            reasons.append("Their last purchase was more than 30 days ago.")
        if answered / len(neighbors) < SEND_THRESHOLD:
            reasons.append(f"Fewer than {SEND_THRESHOLD:.0%} of similar shoppers responded.")
        decisions.setdefault(not reasons, (row, customer, neighbors, answered, reasons))

    for contact, action in ((False, "Skip paid outreach"), (True, "Recommend contacting")):
        if contact not in decisions:
            print(f"\n{action} has no example in this sample.")
            continue
        row, customer, neighbors, answered, reasons = decisions[contact]
        print(f"\n{action} for CSV row {row}")
        print(f"  This customer has {shopping_history(customer)}.")
        print(f"  {answered} of {len(neighbors)} similar shoppers responded ({answered / len(neighbors):.0%}).")
        if reasons:
            for reason in reasons:
                print(f"  {reason}")
        else:
            print("  They shop often, bought recently and meet the response cutoff.")
            print("  Five closest matches, based on shopping patterns, past offers and household information.")
            for peer_row, peer in neighbors[:5]:
                outcome = "Responded" if peer[RESPONSE] == 1 else "Did not respond"
                print(f"    CSV row {peer_row} | {shopping_history(peer)} | {outcome}")


if __name__ == "__main__":
    main()
