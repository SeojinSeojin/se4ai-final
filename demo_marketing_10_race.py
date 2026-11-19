"""Compare three ways to fill a fixed campaign contact list."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import mean

import ezr


FOLDS = 5
CONTACT_SHARE = 0.10
MIN_LEAF_SIZE = 30


def held_out_groups(rows, profile_columns):
    """Keep matching profiles together when assigning rows to folds."""
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[i] for i in profile_columns)].append(row)
    groups = list(groups.values())
    Random(42).shuffle(groups)
    folds = [[] for _ in range(FOLDS)]
    for group in groups:
        min(folds, key=len).extend(group)
    return folds


def percentile_ranker(rows, column):
    values = sorted(row[column] for row in rows if row[column] != "?")

    def rank(row):
        value = row[column]
        if value == "?" or not values:
            return 0.0
        return (bisect_left(values, value) + bisect_right(values, value)) / (
            2 * len(values)
        )

    return rank


def main():
    source = ezr.csv(str(Path(__file__).with_name("data") / "Marketing_Analytics.csv"))
    names = next(source)
    response = names.index("RESPONSE+")
    income = names.index("INCOME")
    spend = names.index("MNTTOTAL")
    past_yes = names.index("ACCEPTEDCMPOVERALL")
    tenure = names.index("CUSTOMER_DAYS+")
    purchase_columns = [
        names.index(name)
        for name in ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
    ]

    # Fit a response tree using customer profiles and prior campaign history.
    model_names = [
        name + "X" if name != "RESPONSE+" and name.endswith(("+", "-")) else name
        for name in names
    ]
    profile_columns = [
        i for i, name in enumerate(model_names) if not name.endswith(("X", "+"))
    ]
    rows = [row for row in source if row[response] in (0, 1)]
    folds = held_out_groups(rows, profile_columns)
    ezr.the.Leaf = MIN_LEAF_SIZE

    model = "Response model"
    richest = "Highest income"
    current = "Spending + past campaign yeses"
    selections = {name: [] for name in (model, richest, current)}
    for i, test in enumerate(folds):
        train = [row for j, fold in enumerate(folds) if i != j for row in fold]
        table = ezr.Tbl([model_names, *train])
        tree = ezr.tree(table, table.rows)
        rates = {
            id(leaf): mean(row[response] for row in leaf.rows)
            for leaf in ezr.leafs(tree)
        }
        spend_rank = percentile_ranker(test, spend)
        yes_rank = percentile_ranker(test, past_yes)
        scores = {
            model: lambda row: rates[id(ezr.leaf(tree, row))],
            richest: lambda row: float("-inf") if row[income] == "?" else row[income],
            current: lambda row: spend_rank(row) + yes_rank(row),
        }
        budget = round(len(test) * CONTACT_SHARE)
        for name, score in scores.items():
            selections[name].extend(sorted(test, key=score, reverse=True)[:budget])

    responders = {
        name: sum(row[response] for row in selected)
        for name, selected in selections.items()
    }
    contacts = len(selections[model])
    print(f"Sam, each strategy gets {contacts} contacts, about 10% of {len(rows):,} records.")
    print("We tested each list on records whose campaign answers the model had never seen.")
    print("We kept matching customer profiles together and gave spending and past yeses")
    print("equal weight by ranking customers on each and adding those ranks.\n")
    print(f"{'Contact strategy':32} {'Responders':>10} {'Rate':>7} "
          f"{'Past buys':>10} {'Tenure days':>12}")
    for name, selected in selections.items():
        purchases = mean(
            sum(row[i] for i in purchase_columns)
            for row in selected
            if all(row[i] != "?" for i in purchase_columns)
        )
        days = mean(row[tenure] for row in selected if row[tenure] != "?")
        count = responders[name]
        print(f"{name:32} {count:10} {count / contacts:7.1%} {purchases:10.1f} {days:12.0f}")

    for label, baseline in (("Richest customers", richest),
                            ("Your current spending-and-yeses rule", current)):
        difference = responders[model] - responders[baseline]
        if difference:
            direction = "more" if difference > 0 else "fewer"
            answer = f"the model found {abs(difference)} {direction} responders"
        else:
            answer = "both lists found the same number of responders"
        print(f"\n{label}? At the same contact budget, {answer}.")

    winner = max(selections, key=responders.get)
    leaders = [name for name in selections if responders[name] == responders[winner]]
    if len(leaders) == 1:
        print(f"For campaign replies, the best result came from {winner.lower()}.")
    else:
        print(f"For campaign replies, these strategies tied: {', '.join(leaders)}.")
    print("Past buys and tenure are averages per selected record. Future purchases,")
    print("retention, and extra sales caused by contacting customers were unmeasured.")


if __name__ == "__main__":
    main()
