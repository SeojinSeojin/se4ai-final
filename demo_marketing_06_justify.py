"""Explain paid outreach decisions using the past customers behind them."""

from random import Random

from demo_marketing_01_remember import read_customers
from demo_marketing_02_guess import CAMPAIGN, RESPONSE, make_neighbor_finder
from demo_marketing_04_flow import COUPON_THRESHOLD


FEATURES = CAMPAIGN + ("purchases", "RECENCY", "CUSTOMER_DAYS+")


def shopping_profile(row):
    details = (
        ("purchases", "Recorded purchases"),
        ("RECENCY", "Days since last purchase"),
        ("CUSTOMER_DAYS+", "Days as a customer"),
        ("ACCEPTEDCMPOVERALL", "Earlier offers accepted"),
    )
    return ", ".join(
        f"{label} = {row[key]:,.0f}" if row[key] is not None else f"{label} unknown"
        for key, label in details
    )


def main():
    customers = list(read_customers())
    Random(42).shuffle(customers)
    split = len(customers) // 5
    candidates, history = customers[:split], customers[split:]
    find_neighbors = make_neighbor_finder(history, FEATURES, RESPONSE)
    by_record = {row["record"]: row for row in history}
    examples = {False: [], True: []}

    for customer in candidates:
        neighbors = find_neighbors(customer)
        if not neighbors:
            continue
        responses = sum(value == 1 for _, _, value in neighbors)
        contact = responses / len(neighbors) >= COUPON_THRESHOLD
        if len(examples[contact]) < 2:
            examples[contact].append((customer, neighbors, responses))
        if all(len(group) == 2 for group in examples.values()):
            break

    print("Who should get a paid mailing or call?")
    print(f"Use the trial cutoff of {COUPON_THRESHOLD:.0%}: prioritize contact when at "
          "least that share of similar past customers responded.")
    print("We match on household details, earlier offers, shopping history, and time "
          "as a customer. The response figure comes from separate customer records.")
    print("This shows past campaign response. Future purchases and whether customers "
          "stay would need follow-up measurement.")
    print("Record numbers are data rows, starting at 1 after the header.")
    print("Below are two examples of each decision from the records set aside for the demo.")

    for contact, group in examples.items():
        print("\nContact these customers" if contact else "\nSave the budget on these customers")
        if not group:
            print("No examples met this decision rule in the demo sample.")
        for customer, neighbors, responses in group:
            rate = responses / len(neighbors)
            print(f"Record {customer['record']} ({shopping_profile(customer)})")
            if not contact:
                print(f"  Skip paid outreach. Only {responses} of {len(neighbors)} similar "
                      f"customers responded ({rate:.0%}), below the {COUPON_THRESHOLD:.0%} cutoff.")
                continue
            print(f"  Prioritize contact. {responses} of {len(neighbors)} similar customers "
                  f"responded ({rate:.0%}). Here are the five closest available matches.")
            for _, record, response in neighbors[:5]:
                outcome = "responded" if response == 1 else "did not respond"
                print(f"  - Record {record} {outcome} ({shopping_profile(by_record[record])}).")


if __name__ == "__main__":
    main()
