"""Choose outreach candidates using a small sample of past responses."""

from random import Random

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import CALL_FIELDS, RESPONSE, similar_customers
from demo_marketing_05_blame import at_home


RESPONSE_BUDGET = 100
SHORTLIST_SIZE = 10


def print_shortlist(heading, candidates):
    print(f"\n{heading}")
    if not candidates:
        print("No eligible customers had comparable campaign history.")
        return

    print(f"Start with up to {SHORTLIST_SIZE} of {len(candidates):,} ranked customers.")
    print(f"{'CSV line':>8}  {'Similar customers who said yes':>31}")
    for line, yes, count, _ in candidates[:SHORTLIST_SIZE]:
        print(f"{line:8d}  {yes:2d} of {count:2d} ({yes / count:.0%})")


def main():
    records = list(load_customers())
    sampled_lines = set(Random(42).sample(
        [line for line, _ in records], min(RESPONSE_BUDGET, len(records))
    ))
    history = [row for line, row in records
               if line in sampled_lines and row[RESPONSE] in (0, 1)]
    print(f"We checked past responses for {len(sampled_lines):,} of {len(records):,} "
          f"customers chosen at random. {len(history):,} had a recorded yes or no.")
    if history:
        baseline = sum(row[RESPONSE] for row in history) / len(history)
        print(f"In that sample, {baseline:.0%} said yes to the past campaign.")
    print("We rank the remaining customers by how often similar shoppers in the sample "
          "said yes. CSV line numbers count the header as line 1.")

    ranked = []
    for line, row in records:
        if line in sampled_lines:
            continue
        neighbors = similar_customers(row, history, CALL_FIELDS, (RESPONSE,))
        if neighbors:
            yes = sum(neighbor[RESPONSE] == 1 for neighbor in neighbors)
            family = at_home(row["KIDHOME"]) or at_home(row["TEENHOME"])
            ranked.append((line, yes, len(neighbors), family))
    ranked.sort(key=lambda item: (-item[1] / item[2], -item[2], item[0]))

    print_shortlist("General outreach", ranked)
    print_shortlist("Family campaign for households with children or teens at home",
                    [item for item in ranked if item[3]])


if __name__ == "__main__":
    main()
