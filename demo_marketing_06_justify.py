"""Explain which customer records merit a sales mailing or call."""

import csv
from statistics import median

from demo_marketing_01_remember import CHANNELS, DATA, number
from demo_marketing_02_guess import CALL_FIELDS, RESPONSE, similar_customers
from demo_marketing_04_flow import COMPLAINT, TENURE, purchases


MIN_RESPONSE = 0.20
PEERS_TO_SHOW = 3
DECISION_FIELDS = (*CHANNELS, TENURE, COMPLAINT)


def reasons_to_skip(customer, responders, peer_count, purchase_cutoff, tenure_cutoff):
    if any(customer[field] is None for field in DECISION_FIELDS):
        return ["Purchase, tenure or complaint information is missing. Review the record first."]

    reasons = []
    count = purchases(customer)
    if customer[COMPLAINT]:
        reasons.append("They have a recorded complaint. Follow up on service first.")
    if count < purchase_cutoff:
        reasons.append(f"They made {count} purchases, below the usual "
                       f"{purchase_cutoff:g} across web, catalog and stores.")
    if customer[TENURE] < tenure_cutoff:
        reasons.append(f"They have been a customer for {customer[TENURE]:,} days, "
                       f"below the usual {tenure_cutoff:,g} days.")
    if not peer_count:
        reasons.append("There are no similar shoppers with a known campaign result.")
    elif responders / peer_count < MIN_RESPONSE:
        reasons.append(f"Only {responders} of {peer_count} similar shoppers accepted "
                       "the last offer, below the 20% cutoff.")
    return reasons


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        customers = []
        for row in reader:
            customer = {field: number(row, field) for field in (*CALL_FIELDS, RESPONSE)}
            customer["line"] = reader.line_num
            customers.append(customer)

    # Keep the example customers out of the comparison pool.
    examples = customers[::max(1, len(customers) // 20)][:20]
    example_lines = {customer["line"] for customer in examples}
    history = [customer for customer in customers if customer["line"] not in example_lines]
    purchase_cutoff = median(purchases(row) for row in history
                             if all(row[field] is not None for field in CHANNELS))
    tenure_cutoff = median(row[TENURE] for row in history if row[TENURE] is not None)

    print("Who should get a sales mailing or call?")
    print(f"Showing {len(examples)} example customers spaced across the export.")
    print(f"Contact shoppers with at least {purchase_cutoff:g} purchases and "
          f"{tenure_cutoff:,g} days as a customer (the comparison group medians), "
          "no recorded complaint, and at least 20% response among similar shoppers.")
    print("Days as a customer give us a rough guide to loyalty. We match on age, "
          "income, household, shopping and earlier campaign history, among other "
          "recorded details. Each decision uses the closest shoppers with a known "
          "result, up to 30. Use the CSV line numbers to find the records.")

    for customer in examples:
        peers = similar_customers(customer, history, CALL_FIELDS, (RESPONSE,))
        responders = sum(peer[RESPONSE] for peer in peers)
        reasons = reasons_to_skip(customer, responders, len(peers),
                                  purchase_cutoff, tenure_cutoff)
        if reasons:
            print(f"\nCSV line {customer['line']} | Skip paid outreach")
            for reason in reasons:
                print(f"  {reason}")
        else:
            print(f"\nCSV line {customer['line']} | Contact")
            print(f"  {purchases(customer)} purchases, {customer[TENURE]:,} days as a "
                  f"customer, and no recorded complaint. {responders} of {len(peers)} "
                  f"similar shoppers accepted the last offer ({responders / len(peers):.0%}).")
            print("  Closest shoppers and their results from the last campaign")
            for peer in peers[:PEERS_TO_SHOW]:
                result = "Accepted the offer" if peer[RESPONSE] else "Did not accept the offer"
                print(f"    CSV line {peer['line']} | {result}")

    print("\nThese decisions use past campaign results and purchase records. "
          "Future response, purchases and retention are unknown.")


if __name__ == "__main__":
    main()
