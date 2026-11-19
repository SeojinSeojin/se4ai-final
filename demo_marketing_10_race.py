"""Compare equal-budget mailing lists on an unseen set of customers."""

from pathlib import Path
from random import Random
from statistics import mean

import ezr


FEATURES = (
    "INCOME",
    "RECENCY",
    "MNTTOTAL",
    "ACCEPTEDCMPOVERALL",
    "CUSTOMER_DAYS+",
    "NUMWEBPURCHASES+",
    "NUMCATALOGPURCHASES+",
    "NUMSTOREPURCHASES+",
    "NUMDEALSPURCHASES+",
    "NUMWEBVISITSMONTH+",
)


def percentile_ranks(values):
    """Give ties the same rank and put missing values last."""
    observed = sorted(value for value in values if value != "?")
    ranks = {}
    start = 0
    while start < len(observed):
        end = start + 1
        while end < len(observed) and observed[end] == observed[start]:
            end += 1
        ranks[observed[start]] = (start + end + 1) / (2 * len(observed))
        start = end
    return [ranks.get(value, 0) for value in values]


def response_rankers(training, feature_positions, response, rng):
    # Historical columns are predictors even when tagged as MOOT goals.
    header = [name.rstrip("+-") for name in FEATURES] + ["RESPONSE+"]
    examples = [
        [row[pos] for pos in feature_positions] + [row[response]]
        for row in training
    ]
    original_leaf_size = ezr.the.Leaf
    try:
        ezr.the.Leaf = 40
        return [
            ezr.ranker(ezr.Tbl([header, *rng.choices(examples, k=len(examples))]))
            for _ in range(9)
        ]
    finally:
        ezr.the.Leaf = original_leaf_size


def main():
    source = ezr.csv(str(Path(__file__).with_name("data") / "Marketing_Analytics.csv"))
    columns = {name: pos for pos, name in enumerate(next(source))}
    response = columns["RESPONSE+"]
    feature_positions = [columns[name] for name in FEATURES]
    purchase_positions = [
        columns[name] for name in
        ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")
    ]
    tenure = columns["CUSTOMER_DAYS+"]

    rng = Random(421)
    rows = [row for row in source if row[response] in (0, 1)]
    rng.shuffle(rows)
    split = 3 * len(rows) // 5
    training, test = rows[:split], rows[split:]
    budget = max(1, len(test) // 5)

    rankers = response_rankers(training, feature_positions, response, rng)
    predicted = [
        mean(rank([row[pos] for pos in feature_positions]) for rank in rankers)
        for row in test
    ]
    income = percentile_ranks([row[columns["INCOME"]] for row in test])
    spend = percentile_ranks([row[columns["MNTTOTAL"]] for row in test])
    past_yes = percentile_ranks([row[columns["ACCEPTEDCMPOVERALL"]] for row in test])
    # Stable sorting breaks cutoff ties using the same shuffled customer order.
    strategies = (
        ("Recommended list", predicted),
        ("Highest income", [-rank for rank in income]),
        ("Past spending + campaign yeses", [-s - y for s, y in zip(spend, past_yes)]),
    )

    print(f"Campaign replay: {len(training):,} customers to learn from, "
          f"{len(test):,} different customers to check.")
    print(f"Each strategy gets {budget} contacts, about 20% of the test group.")
    print("The recommended list uses shopping and campaign history to predict a yes.")
    print("The current rule gives equal weight to spending rank and past yes rank.")
    print()
    print(f"{'Contact strategy':34} {'Yeses':>6} {'Yes rate':>9} "
          f"{'Past buys*':>11} {'Tenure*':>10}")
    counts = []
    for name, scores in strategies:
        selected = sorted(range(len(test)), key=scores.__getitem__)[:budget]
        contacted = [test[i] for i in selected]
        yeses = sum(row[response] for row in contacted)
        counts.append(yeses)
        purchases = [
            sum(row[pos] for pos in purchase_positions)
            for row in contacted if all(row[pos] != "?" for pos in purchase_positions)
        ]
        days = [row[tenure] for row in contacted if row[tenure] != "?"]
        past_buys = f"{mean(purchases):.1f}" if purchases else "n/a"
        tenure_text = f"{mean(days):,.0f} d" if days else "n/a"
        print(f"{name:34} {yeses:6} {yeses / budget:9.1%} "
              f"{past_buys:>11} {tenure_text:>10}")

    print()
    for question, baseline in (
        ("Is it better than contacting the highest-income customers?", counts[1]),
        ("Does it find more responders than the current rule?", counts[2]),
    ):
        print(question)
        difference = counts[0] - baseline
        if difference:
            answer = "Yes" if difference > 0 else "No"
            direction = "more" if difference > 0 else "fewer"
            print(f"  {answer}, on recorded campaign response: {abs(difference)} "
                  f"{direction} yeses for the same {budget} contacts.")
        else:
            print(f"  They tied at {baseline} yeses for the same {budget} contacts.")

    print()
    print("* Per customer, past buys are the average recorded web, catalog and store")
    print("  purchases, and tenure is the average time already with the retailer.")
    print("  The file measures campaign response and past behavior. Future purchases,")
    print("  retention, and the extra sales caused by contacting people remain unknown.")


if __name__ == "__main__":
    main()
