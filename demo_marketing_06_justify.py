"""Explain whom to contact and show the past responses behind each recommendation."""

from pathlib import Path
from random import Random
from statistics import median

import ezr
from demo_marketing_02_guess import CAMPAIGN_FIELDS, closest_customers
from demo_marketing_04_flow import INITIAL_HISTORY, RESPONSE_THRESHOLD, TARGETS


CONTACT_LIMIT = 10
SAMPLE_SIZE = 30


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    records = list(enumerate(source.rows, start=1))
    record_numbers = {id(row): number for number, row in records}
    Random(42).shuffle(records)
    candidates, past = records[:SAMPLE_SIZE], records[SAMPLE_SIZE:]
    response, *channels, tenure = (source.names.index(name) for name in TARGETS)
    history = [
        row for _, row in past
        if all(row[i] != "?" for i in (response, *channels, tenure))
    ]
    if not history:
        print("There are no past customers with complete response, purchase and tenure records.")
        return

    seed = history[:INITIAL_HISTORY]
    purchase_cutoff = median(sum(row[i] for i in channels) for row in seed)
    tenure_cutoff = median(row[tenure] for row in seed)
    inputs = CAMPAIGN_FIELDS.difference(TARGETS)
    ready, skipped = [], []
    for number, customer in sorted(candidates):
        table, indices, neighbors = closest_customers(
            source.names, history, customer, inputs, TARGETS
        )
        profile = ezr.mids(ezr.clone(table, neighbors))
        accepted, *purchases, days = (profile[i] for i in indices)
        orders = sum(purchases)
        reasons = []
        if accepted < RESPONSE_THRESHOLD:
            reasons.append(f"only {accepted:.1%} of similar customers accepted the past offer")
        if orders < purchase_cutoff:
            reasons.append(f"similar customers averaged just {orders:.1f} purchases")
        if days < tenure_cutoff:
            reasons.append(f"similar customers had been with us for only {days:,.0f} days on average")
        if reasons:
            skipped.append((number, ". ".join(reason.capitalize() for reason in reasons)))
        else:
            ready.append((accepted, orders, days, number, neighbors))

    ready.sort(key=lambda item: (-item[0], -item[1], -item[2], item[3]))
    print(f"Mail and phone shortlist for {len(candidates)} sample customers")
    print("Record numbers count customer rows from 1, excluding the CSV header.")
    print("We match on age, income, children at home, time since the last purchase,")
    print("and earlier offer responses. The sample customers are held out of the comparison.")
    print(f"To qualify, at least {RESPONSE_THRESHOLD:.0%} of similar customers must have accepted")
    print(f"the past offer, with averages of at least {purchase_cutoff:g} purchases and")
    print(f"{tenure_cutoff:,.0f} days as a customer. The purchase and tenure cutoffs")
    print(f"are medians from {len(seed)} past customers. Recorded tenure is a guide to loyalty.")
    print("The shortlist uses past behavior to estimate who is most likely to buy and respond.")
    print(f"We can contact up to {CONTACT_LIMIT} customers, prioritizing past offer acceptance,")
    print("then average purchases and tenure.")

    print("\nWho should we skip, and why?")
    skipped.extend((item[3], "qualified, but other customers ranked higher for the available spots")
                   for item in ready[CONTACT_LIMIT:])
    for number, reason in sorted(skipped):
        print(f"  Record {number} — {reason[0].upper() + reason[1:]}.")

    print("\nWho should we contact, and how did similar customers respond?")
    if not ready:
        print("  No sample customers reached all three cutoffs.")
    for accepted, orders, days, number, neighbors in ready[:CONTACT_LIMIT]:
        print(f"  Contact record {number} — {accepted:.1%} accepted, with {orders:.1f} purchases "
              f"and {days:,.0f} days as a customer on average.")
        for label, outcome in (("Accepted", 1), ("Did not accept", 0)):
            examples = [str(record_numbers[id(row)]) for row in neighbors if row[response] == outcome]
            print(f"    {label} ({len(examples)}): {', '.join(examples) or 'None'}")


if __name__ == "__main__":
    main()
