"""Explain paid outreach decisions using recorded shopping and campaign history."""

from random import Random
from statistics import median

from demo_marketing_01_remember import COMPLAINT, RECENCY, RESPONSE, TENURE, read_customers
from demo_marketing_02_guess import CAMPAIGN_FEATURES, nearest_examples
from demo_marketing_04_flow import MIN_RESPONSE


def reasons_to_skip(profile, purchase_cutoff, tenure_cutoff, responses, count):
    reasons = []
    for field, cutoff, label, unit in (
        ("purchases", purchase_cutoff, "purchase history", "purchases"),
        (TENURE, tenure_cutoff, "time as a customer", "days as a customer"),
    ):
        value = profile[field]
        if value is None:
            reasons.append(f"We're missing their {label}.")
        elif value < cutoff:
            reasons.append(f"They have {value:g} {unit}, below our {cutoff:g} cutoff.")
    if profile[COMPLAINT] is None:
        reasons.append("Their complaint history is missing.")
    elif profile[COMPLAINT] > 0:
        reasons.append("They have a recorded complaint. Follow up on that before sending an offer.")
    if not count:
        reasons.append("We lack past campaign results for comparison.")
    elif responses / count < MIN_RESPONSE:
        reasons.append(f"Only {responses} of {count} similar customers responded "
                       f"({responses / count:.0%}, below our {MIN_RESPONSE:.0%} cutoff).")
    return reasons


def shopping_summary(row):
    return ", ".join(
        f"{row[field]:g} {label}" if row[field] is not None else f"unknown {label}"
        for field, label in (
            ("purchases", "purchases"), (RECENCY, "days since last purchase"),
            (TENURE, "days as a customer"),
        )
    )


def main():
    customers = list(read_customers())
    Random(42).shuffle(customers)
    panel, past = customers[:40], customers[40:]
    history = [row for _, row in past]
    records = {id(row): record for record, row in past}
    purchase_cutoff = median(row["purchases"] for row in history if row["purchases"] is not None)
    tenure_cutoff = median(row[TENURE] for row in history if row[TENURE] is not None)

    print("Who should get a paid mailing or sales call?")
    print(f"Give priority to customers with at least {purchase_cutoff:g} recorded purchases "
          f"and {tenure_cutoff:g} days as a customer (the historical medians), no recorded "
          f"complaint, and a response rate of at least {MIN_RESPONSE:.0%} among similar customers.")
    print("Time as a customer is a rough sign of loyalty. These records cannot tell us "
          "whether reaching out will generate an extra sale or keep someone as a customer.")
    print(f"We set aside {len(panel)} customers to demonstrate the rule. Their campaign "
          "results are excluded from the comparisons. Record numbers count from 1 after the header.")
    print("We match customers on time since last purchase, time as a customer, "
          "complaints, and web, catalog and store purchase counts.")

    for record, profile in panel:
        neighbors = nearest_examples(profile, history, CAMPAIGN_FEATURES, RESPONSE)
        responses = sum(row[RESPONSE] == 1 for row in neighbors)
        reasons = reasons_to_skip(profile, purchase_cutoff, tenure_cutoff, responses, len(neighbors))
        if reasons:
            print(f"\nRecord {record} — Skip paid outreach")
            for reason in reasons:
                print(f"  {reason}")
            continue

        print(f"\nRecord {record} — Contact ({shopping_summary(profile)})")
        print(f"  {responses} of {len(neighbors)} similar customers responded to the past campaign.")
        print("  Five closest examples and their recorded responses")
        for row in neighbors[:5]:
            response = "responded" if row[RESPONSE] == 1 else "did not respond"
            print(f"    Record {records[id(row)]} — {shopping_summary(row)} — {response}")


if __name__ == "__main__":
    main()
