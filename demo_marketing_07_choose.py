"""Choose campaign prospects using a small sample of past responses."""

import csv
from random import Random

from demo_marketing_01_remember import DATA, number
from demo_marketing_02_guess import CALL_FIELDS, RESPONSE, similar_customers


LOOKUP_BUDGET = 100
SHORTLIST_SIZE = 10


def show_shortlist(heading, ranked):
    print(f"\n{heading}")
    if not ranked:
        print("No eligible prospects could be ranked with the available responses.")
        return

    print("CSV line   Similar shoppers who accepted the past offer")
    for _, line, accepted, total in ranked[:SHORTLIST_SIZE]:
        print(f"{line:>8}   {accepted:>2} of {total} ({accepted / total:.0%})")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        customers = {reader.line_num: {field: number(row, field) for field in CALL_FIELDS}
                     for row in reader}

        sample = set(Random(42).sample(list(customers), min(LOOKUP_BUDGET, len(customers))))
        source.seek(0)
        reader = csv.DictReader(source)
        history = {}
        for row in reader:
            line = reader.line_num
            if line in sample:
                response = number(row, RESPONSE)
                if response is not None:
                    history[line] = {**customers[line], RESPONSE: response}

    ranked = []
    for line, customer in customers.items():
        peers = similar_customers(customer, [row for peer, row in history.items()
                                             if peer != line], CALL_FIELDS, (RESPONSE,))
        if peers:
            accepted = sum(peer[RESPONSE] for peer in peers)
            ranked.append((-accepted / len(peers), line, accepted, len(peers)))
    ranked.sort()

    print(f"We checked {len(sample):,} of {len(customers):,} past campaign results "
          f"({len(history):,} available in the sample).")
    print("Each shopper is ranked by how often similar shoppers in that sample accepted "
          "the past offer. A shopper's own result is left out of their score.")
    print("Use the CSV line numbers to find the records. Start at the top of the list "
          "for the campaign you are running.")
    show_shortlist("Who should get the first mailings or calls?", ranked)
    family = [entry for entry in ranked if any((customers[entry[1]][field] or 0) > 0
                                               for field in ("KIDHOME", "TEENHOME"))]
    show_shortlist("Who should get the family offer? (Children or teens at home)", family)
    print("\nThe percentages describe past offers to similar shoppers. "
          "The new offers may draw different responses.")


if __name__ == "__main__":
    main()
