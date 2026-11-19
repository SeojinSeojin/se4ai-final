"""Compare three mailing lists on held-out campaign responses."""

from collections import Counter
from itertools import chain
from pathlib import Path
from random import Random
from statistics import mean

import ezr


FOLDS = 5
CONTACT_FRACTION = 0.10
RESPONSE = "RESPONSE+"
SPEND = "MNTTOTAL"
PAST_YES = "ACCEPTEDCMPOVERALL"

# Use customer information that can plausibly be available before contact.
# Mark the remaining columns as ignored in the modeling table.
FEATURES = {
    "INCOME", "KIDHOME", "TEENHOME", "RECENCY", "AGE",
    "MNTWINES", "MNTFRUITS", "MNTMEATPRODUCTS", "MNTFISHPRODUCTS",
    "MNTSWEETPRODUCTS", "MNTGOLDPRODS", SPEND, PAST_YES,
}


def percentiles(rows, column):
    """Give tied values the same midpoint rank and put missing values last."""
    counts = Counter(row[column] for row in rows if row[column] != "?")
    ranks = {"?": -1.0}
    below = 0
    for value, count in sorted(counts.items()):
        ranks[value] = (below + count / 2) / len(rows)
        below += count
    return ranks


def known_mean(rows, column):
    return mean(row[column] for row in rows if row[column] != "?")


def compare(names, rows):
    at = {name: index for index, name in enumerate(names)}
    income, spend, past_yes = (at[name] for name in ("INCOME", SPEND, PAST_YES))
    model_header = [
        name if name in FEATURES or name == RESPONSE or name.endswith("X")
        else name + "X"
        for name in names
    ]
    richest, current, model = [], [], []
    rows = rows[:]
    Random(42).shuffle(rows)
    folds = [rows[index::FOLDS] for index in range(FOLDS)]

    # Keep response estimates from depending on just a handful of customers.
    original_leaf = ezr.the.Leaf
    ezr.the.Leaf = 40
    try:
        for index, test in enumerate(folds):
            train = chain.from_iterable(folds[:index] + folds[index + 1:])
            response_score = ezr.ranker(ezr.Tbl(chain([model_header], train)))
            budget = max(1, round(len(test) * CONTACT_FRACTION))
            income_rank = percentiles(test, income)
            spend_rank = percentiles(test, spend)
            yes_rank = percentiles(test, past_yes)
            richest.extend(sorted(test, key=lambda row: -income_rank[row[income]])[:budget])
            current.extend(sorted(
                test, key=lambda row: -(spend_rank[row[spend]] + yes_rank[row[past_yes]])
            )[:budget])
            model.extend(sorted(test, key=response_score)[:budget])
    finally:
        ezr.the.Leaf = original_leaf

    return richest, current, model


def main():
    source = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    records = ezr.csv(str(source))
    names = next(records)
    response, spend, tenure = (names.index(name) for name in (RESPONSE, SPEND, "CUSTOMER_DAYS+"))
    rows = [row for row in records if row[response] != "?"]
    lists = compare(names, rows)
    budget = len(lists[0])
    responders = [sum(row[response] == 1 for row in selected) for selected in lists]
    print(f"Same budget for each strategy: {budget:,} contacts out of {len(rows):,} "
          "customers (about 10%).")
    print("We tested on five groups, using the other four to learn whom to contact. "
          "Each customer's campaign answer was held back when making their list.")
    print("The current strategy gives past spending and past campaign yeses equal "
          "weight by ranking customers on each.")
    print()
    print(f"{'Contact strategy':<28} {'Said yes':>8} {'Yes rate':>9} "
          f"{'Avg past spend':>15} {'Avg customer days':>18}")
    for label, selected, yes in zip(
        ("Highest income", "Past spend + past yeses", "Predicted response"), lists, responders
    ):
        print(f"{label:<28} {yes:>8,} {yes / budget:>9.1%} "
              f"{known_mean(selected, spend):>15,.0f} {known_mean(selected, tenure):>18,.0f}")

    print()
    for question, baseline in zip(
        ("Better than contacting the richest customers?",
         "More responders than targeting past spend and past yeses?"),
        responders,
    ):
        difference = responders[-1] - baseline
        if difference:
            direction = "more" if difference > 0 else "fewer"
            answer = "Yes" if difference > 0 else "No"
            result = f"{answer}, {abs(difference):,} {direction} people said yes"
        else:
            result = "They tied on the number of people who said yes"
        print(f"{question} {result} at the same contact budget.")
    print("Past spending and time as a customer describe who made each list. "
          "Future purchases and retention were unmeasured. "
          "These results compare recorded responses and do not measure the added effect of contact.")


if __name__ == "__main__":
    main()
