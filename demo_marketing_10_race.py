#!/usr/bin/env python3
"""Compare contact lists on held-out campaign responses."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from random import Random

import ezr


FOLDS = 5
CONTACT_FRACTION = 0.10
DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"


def percentile_score(training, at):
    """Use average ranks for ties and put unknown values below known ones."""
    values = sorted(row[at] for row in training if row[at] != "?")

    def score(row):
        value = row[at]
        if value == "?" or not values:
            return -1
        return (bisect_left(values, value) + bisect_right(values, value)) / (
            2 * len(values)
        )

    return score


def compare(total, budget, baseline, question):
    model_count = total["Response model"]
    difference = model_count - total[baseline]
    print(f"\n{question}")
    if difference:
        answer = "Yes" if difference > 0 else "No"
        direction = "more" if difference > 0 else "fewer"
        print(f"{answer}. The model found {abs(difference)} {direction} responders "
              f"across {budget} contacts.")
    else:
        print(f"They tied at {model_count} responders across {budget} contacts.")


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    income, spend, past, response = (
        names.index(name)
        for name in ("INCOME", "MNTTOTAL", "ACCEPTEDCMPOVERALL", "RESPONSE+")
    )

    # Exclude other MOOT goals and constant campaign accounting fields from
    # the model. The only training target is the recorded campaign response.
    model_names = [
        name + "X"
        if index != response and (
            name.endswith(("+", "-")) or name in {"Z_COSTCONTACT", "Z_REVENUE"}
        )
        else name
        for index, name in enumerate(names)
    ]
    template = ezr.Tbl([model_names])
    groups = defaultdict(list)
    rows = dict.fromkeys(tuple(row) for row in source)
    for row in rows:
        if row[response] in (0, 1):
            groups[row[:response] + row[response + 1:]].append(row)

    # Keep identical profiles together so copies cannot cross the train/test
    # boundary. Shuffle once to make equal scores independent of file order.
    profiles = list(groups.values())
    Random(2026).shuffle(profiles)
    folds = [
        [row for group in profiles[fold::FOLDS] for row in group]
        for fold in range(FOLDS)
    ]

    ezr.the.Leaf = 40
    totals = defaultdict(int)
    budget = 0
    for fold, test in enumerate(folds):
        train = [row for i, part in enumerate(folds) if i != fold for row in part]
        model = ezr.ranker(ezr.clone(template, train))
        spend_rank = percentile_score(train, spend)
        past_rank = percentile_score(train, past)
        policies = {
            "Response model": lambda row: -model(row),
            "Highest income": lambda row: (
                float("-inf") if row[income] == "?" else row[income]
            ),
            "Past spending and campaign yeses": lambda row: (
                spend_rank(row) + past_rank(row)
            ),
        }
        contacts = round(len(test) * CONTACT_FRACTION)
        budget += contacts
        for name, score in policies.items():
            selected = sorted(test, key=score, reverse=True)[:contacts]
            totals[name] += sum(row[response] for row in selected)

    population = sum(map(len, folds))
    print("Which customers should we contact?")
    print(f"Historical test on {population:,} distinct records with known responses.")
    print("Each record was scored by a model trained on other records.")
    print(f"Each strategy got the same budget, about {CONTACT_FRACTION:.0%} "
          f"of each test group ({budget} contacts total).")
    print("The current strategy gives spending and past campaign yeses equal "
          "weight after converting both to percentile ranks.")
    print()
    for name, responders in totals.items():
        print(f"{name:<33} {responders:>3}/{budget} responded "
              f"({responders / budget:.1%})")

    compare(totals, budget, "Highest income", "Is this better than calling the richest?")
    compare(totals, budget, "Past spending and campaign yeses",
            "Does this beat our current strategy at finding responders?")
    print("\nThese figures measure recorded campaign response. The data has "
          "no follow-up measure of purchases or retention and no comparison "
          "group to show how many extra responses contacting people would cause.")


if __name__ == "__main__":
    main()
