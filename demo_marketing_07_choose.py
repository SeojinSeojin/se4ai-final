"""Choose outreach prospects with a limited number of past reply lookups."""

import random

import ezr
from demo_marketing_01_remember import DATA
from demo_marketing_04_flow import RESPONSE
from demo_marketing_06_justify import PROFILE


REPLY_BUDGET = 50
CHECK_SIZE = 250
CONTACTS = 10


def family(row):
    return row[1] != "?" and row[1] > 0


def show_list(title, prospects, check, score, replies):
    print(f"\n{title}")
    top = sorted(prospects, key=score)[:CONTACTS]
    print(f"Start with these {len(top)} of {len(prospects):,} eligible customers.")
    for row in top:
        print(f"  CSV row {row[0]}")

    # Judge the ranking on a larger group than the illustrative call list.
    ranked = sorted(check, key=score)
    first = ranked[:max(1, len(ranked) // 5)]
    if first:
        yes = sum(replies[row[0]] == 1 for row in first)
        overall = sum(replies[row[0]] == 1 for row in ranked)
        print(f"In the separate check, {yes} of the top {len(first)} said yes "
              f"({yes / len(first):.0%}), versus {overall} of {len(ranked)} "
              f"overall ({overall / len(ranked):.0%}).")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    features = ("KIDHOME", "TEENHOME", *PROFILE)
    positions = [header.index(name) for name in features]
    response_at = header.index(RESPONSE)
    replies = {}
    customers = []
    for line, row in enumerate(source, start=2):
        replies[line] = row[response_at]
        customers.append([line, *(row[i] for i in positions), "?"])

    random.seed(42)
    random.shuffle(customers)
    check, pool = customers[:CHECK_SIZE], customers[CHECK_SIZE:]
    names = ["CsvRowX", *(name.rstrip("+") for name in features), RESPONSE]
    table = ezr.Tbl([names, *pool])
    looked_up = set()

    def reveal(row):
        looked_up.add(row[0])
        return [*row[:-1], replies[row[0]]]

    labeled = ezr.acquire(table, cap=REPLY_BUDGET, label=reveal)
    score = ezr.ranker(ezr.clone(table, [
        row for row in labeled if row[-1] in (0, 1)
    ]))
    prospects = [row for row in pool if row[0] not in looked_up]
    check = [row for row in check if replies[row[0]] in (0, 1)]

    print(f"We used {len(looked_up)} past replies to build both contact lists "
          f"from {len(customers):,} customer records.")
    print(f"We checked the rankings separately using {len(check)} other past replies.")
    print("We rank customers using shopping history, earlier offer acceptances "
          "and children at home. Tied customers are ranked in CSV row order.")
    print("CSV row 1 is the header. Use the row numbers to find the customer records.")

    def priority(row):
        return score(row), row[0]

    show_list("Who should get a mailing or call first?", prospects, check, priority, replies)
    show_list("Who should get the family offer first?", list(filter(family, prospects)),
              list(filter(family, check)), priority, replies)
    print("\nFamily eligibility uses the recorded number of children at home (KIDHOME). "
          "The check uses replies to the recorded campaign. Response to the new "
          "family offer is still unknown.")


if __name__ == "__main__":
    main()
