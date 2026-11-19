"""Replay three customer contact lists at the same budget."""
from bisect import bisect_left, bisect_right
from pathlib import Path
from random import Random
from statistics import mean

import ezr


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
CONTACT_FRACTION = 0.10
FOLDS = 5
SEED = 42
RESPONSE = "RESPONSE+"
# Use customer history as inputs. RESPONSE+ is the only training outcome.
FEATURES = (
    "INCOME", "RECENCY", "MNTTOTAL", "MNTWINES", "MNTMEATPRODUCTS",
    "NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+",
    "NUMWEBVISITSMONTH+", "CUSTOMER_DAYS+", "ACCEPTEDCMPOVERALL",
    "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4",
    "ACCEPTEDCMP5",
)
CHANNELS = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")


def percentile(values, value):
    """Give tied values the same midrank and put missing values last."""
    if value == "?":
        return 0
    return (bisect_left(values, value) + bisect_right(values, value)) / (
        2 * len(values)
    )


def learned_scores(train, candidates, columns, rng):
    """Average response predictions from trees fit on bootstrap samples."""
    inputs = [columns[name] for name in FEATURES]
    target = columns[RESPONSE]
    names = [name.removesuffix("+") for name in FEATURES] + [RESPONSE]
    training = [[row[i] for i in inputs] + [row[target]] for row in train]
    scoring = [[row[i] for i in inputs] for row in candidates]
    scores = [0.0] * len(scoring)
    for _ in range(12):
        table = ezr.Tbl([names, *rng.choices(training, k=len(training))])
        tree = ezr.tree(table, table.rows)
        rates = {
            id(leaf): mean(row[-1] for row in leaf.rows)
            for leaf in ezr.leafs(tree)
        }
        for idx, row in enumerate(scoring):
            scores[idx] += rates[id(ezr.leaf(tree, row))]
    return scores


def replay(rows, columns):
    rng = Random(SEED)
    rng.shuffle(rows)
    selected = {name: [] for name in ("Response model", "Highest income", "Spending + past yeses")}
    income = columns["INCOME"]
    spending = columns["MNTTOTAL"]
    yeses = columns["ACCEPTEDCMPOVERALL"]
    previous_leaf = ezr.the.Leaf
    ezr.the.Leaf = 35
    try:
        for fold in range(FOLDS):
            test = rows[fold::FOLDS]
            train = [row for i, row in enumerate(rows) if i % FOLDS != fold]
            budget = max(1, round(len(test) * CONTACT_FRACTION))
            spend_values = sorted(r[spending] for r in test if r[spending] != "?")
            yes_values = sorted(r[yeses] for r in test if r[yeses] != "?")
            scores = {
                "Response model": learned_scores(train, test, columns, rng),
                "Highest income": [r[income] if r[income] != "?" else float("-inf") for r in test],
                "Spending + past yeses": [
                    percentile(spend_values, r[spending]) + percentile(yes_values, r[yeses])
                    for r in test
                ],
            }
            for name, values in scores.items():
                # Ties follow the seeded shuffle, shared by all three strategies.
                order = sorted(range(len(test)), key=values.__getitem__, reverse=True)
                selected[name].extend(test[i] for i in order[:budget])
    finally:
        ezr.the.Leaf = previous_leaf
    return selected


def report(rows, columns, selected):
    target = columns[RESPONSE]
    counts = {name: sum(row[target] for row in group) for name, group in selected.items()}
    budget = len(selected["Response model"])
    print("Who should Sam contact?")
    print(f"Historical replay of {len(rows):,} customers with a recorded reply.")
    print(f"Each strategy gets {budget} contacts across five held-out groups (about 10%).")
    print("The response model learns from other groups using customer history.")
    print("The current rule gives equal weight to ranks for total spending and past yeses.")
    print(f"Across the file, {mean(row[target] for row in rows):.1%} said yes.")
    print()
    print(f"{'Contact strategy':24} {'Yes replies':>11} {'Yes rate':>9} "
          f"{'Past orders/customer':>21} {'Tenure (days)':>14}")
    for name, group in selected.items():
        purchases = [sum(row[i] for i in (columns[c] for c in CHANNELS))
                     for row in group if all(row[columns[c]] != "?" for c in CHANNELS)]
        tenure = [row[columns["CUSTOMER_DAYS+"]] for row in group
                  if row[columns["CUSTOMER_DAYS+"]] != "?"]
        avg_orders = f"{mean(purchases):.1f}" if purchases else "n/a"
        avg_tenure = f"{mean(tenure):.0f}" if tenure else "n/a"
        print(f"{name:24} {counts[name]:11} {counts[name] / budget:9.1%} "
              f"{avg_orders:>21} {avg_tenure:>14}")
    print()
    for question, baseline in (
        ("Can we beat calling the richest customers?", "Highest income"),
        ("Can we beat our spending and past-yes rule?", "Spending + past yeses"),
    ):
        delta = counts["Response model"] - counts[baseline]
        print(question)
        if delta > 0:
            print(f"Yes. The response model found {delta} more yes replies for the same budget.")
        elif delta < 0:
            print(f"The existing comparison list found {-delta} more yes replies for the same budget.")
        else:
            print("Both lists found the same number of yes replies.")
    print()
    print("Past orders and tenure describe the selected customers' history.")
    print("Use the reply counts to choose a list for a pilot. Measure new purchases and")
    print("retention in that pilot to see what the outreach actually changes.")


def main():
    source = ezr.csv(str(DATA))
    columns = {name: i for i, name in enumerate(next(source)) if not name.endswith("X")}
    rows = [row for row in source if row[columns[RESPONSE]] in (0, 1)]
    report(rows, columns, replay(rows, columns))


if __name__ == "__main__":
    main()
