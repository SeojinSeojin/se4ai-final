"""Build two outreach shortlists using a small shared response budget."""

from random import Random
from statistics import mean

from demo_marketing_01_remember import RESPONSE, read_customers
from demo_marketing_02_guess import CAMPAIGN_FEATURES, nearest_examples


FEATURES = (*CAMPAIGN_FEATURES, "KIDHOME", "TEENHOME")
SEED_LOOKUPS = 32
ROUNDS = 3
SHORTLIST_SIZE = 10
COMPARISONS = 12


def has_children(row):
    return any((row[field] or 0) > 0 for field in ("KIDHOME", "TEENHOME"))


def rank_customers(candidates, history):
    def score(customer):
        _, row = customer
        neighbors = nearest_examples(row, history, FEATURES, RESPONSE)[:COMPARISONS]
        return mean(example[RESPONSE] for example in neighbors) if neighbors else None

    ranked = [(record, row, score((record, row))) for record, row in candidates.items()]
    return sorted(ranked, key=lambda entry: (-(entry[2] or 0), entry[0]))


def print_shortlist(title, ranked):
    print(f"\n{title}")
    print("Customer record | Past response among similar customers")
    for record, _, score in ranked[:SHORTLIST_SIZE]:
        estimate = f"{score:.0%}" if score is not None else "unavailable"
        print(f"  {record:>4}            | {estimate}")
    if not ranked:
        print("  No eligible customers remain.")


def main():
    candidates = dict(read_customers())
    total = len(candidates)
    random = Random(7)
    history = []
    lookups = 0

    def look_up(records):
        nonlocal lookups
        for record in records:
            row = candidates.pop(record)
            lookups += 1
            if row[RESPONSE] is not None:
                history.append(row)

    look_up(random.sample(list(candidates), min(SEED_LOOKUPS, total)))
    for _ in range(ROUNDS):
        ranked = rank_customers(candidates, history)
        general = [record for record, _, _ in ranked[:4]]
        family = [record for record, row, _ in ranked
                  if has_children(row) and record not in general][:4]
        other = [record for record in candidates if record not in general + family]
        look_up(general + family + random.sample(other, min(8, len(other))))

    ranked = rank_customers(candidates, history)
    print(f"Used {lookups:,} past-response lookups across {total:,} customer records. "
          f"{len(history):,} had a recorded result.")
    print("We started with a random sample, then checked a mix of promising customers, "
          "promising families and randomly picked customers.")
    print("The lists rank customers whose past answers were left unchecked. "
          "The percentages summarize similar customers' past answers.")
    print("Record 1 is the first customer after the CSV header.")
    print_shortlist("General campaign — contact these customers first", ranked)
    print_shortlist("Family campaign — contact these households with children or teens first",
                    [entry for entry in ranked if has_children(entry[1])])


if __name__ == "__main__":
    main()
