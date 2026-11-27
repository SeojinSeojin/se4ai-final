"""Shortlist campaign contacts using a small sample of past responses."""

from random import Random

from demo_marketing_01_remember import read_customers
from demo_marketing_02_guess import predict


LOOKUP_BUDGET = 64
CONTACTS = 10
NEIGHBORS = 12
FEATURES = ("ACCEPTEDCMPOVERALL", "RECENCY", "CUSTOMER_DAYS", "KIDHOME", "TEENHOME")


def has_children(customer):
    return any((customer[name] or 0) > 0 for name in ("KIDHOME", "TEENHOME"))


def print_contacts(heading, ranked, peer_count):
    print(f"\n{heading}")
    print(f"  First {min(CONTACTS, len(ranked))} contacts out of {len(ranked):,} eligible customers.")
    for score, customer in ranked[:CONTACTS]:
        print(f"  CSV record {customer['record']:>4} | "
              f"{round(score * peer_count)} of {peer_count} similar customers responded")


def main():
    customers = list(read_customers())
    Random(42).shuffle(customers)
    sample = customers[:LOOKUP_BUDGET]
    candidates = customers[LOOKUP_BUDGET:]
    history = [row for row in sample if row["RESPONSE"] in (0, 1)]
    if not history:
        print("The sampled records have no known campaign responses to rank customers.")
        return

    peer_count = min(NEIGHBORS, len(history))
    scores = predict(history, candidates, FEATURES, ("RESPONSE",), peer_count)
    ranked = sorted(
        ((score, customer) for (score,), customer in zip(scores, candidates)),
        key=lambda entry: (-entry[0], entry[1]["record"]),
    )

    print(f"Used {len(sample):,} past-response lookups across {len(customers):,} records "
          f"({len(sample) / len(customers):.1%}). {len(history):,} had a known answer.")
    print("Both lists share those lookups. The remaining customers are ranked by")
    print("how often similar customers responded to the recorded campaign.")
    print("Matches use earlier offers accepted, days since last purchase, time as")
    print("a customer, and counts of children and teenagers at home.")
    print("Record numbers start at 1 after the header and break ties in the ranking.")

    print_contacts("Who should get the general campaign first?", ranked, peer_count)
    families = [entry for entry in ranked if has_children(entry[1])]
    print_contacts("Who should get the family campaign first?", families, peer_count)
    print("  Family eligibility requires at least one recorded child or teenager at home.")
    print("  The scores use past campaign responses to guide the new outreach.")


if __name__ == "__main__":
    main()
