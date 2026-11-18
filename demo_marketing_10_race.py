"""Compare three contact lists on campaign responses held out from training."""

from bisect import bisect_right
from pathlib import Path
from random import Random
from statistics import mean

import ezr


FOLDS = 5
CONTACT_FRACTION = 0.10
FEATURES = ("RECENCY", "ACCEPTEDCMPOVERALL", "MNTTOTAL", "CUSTOMER_DAYS+",
            "KIDHOME", "TEENHOME", "NUMCATALOGPURCHASES+")
PURCHASES = ("NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+")


def percentile(reference, value):
    """Use the training distribution so spending and acceptances get equal weight."""
    return bisect_right(reference, value) / len(reference) if value != "?" else 0


def compare(rows, columns):
    response = columns["RESPONSE+"]
    income = columns["INCOME"]
    spend = columns["MNTTOTAL"]
    accepts = columns["ACCEPTEDCMPOVERALL"]
    feature_indices = [columns[name] for name in FEATURES]

    def predictors(row):
        return [row[index] for index in feature_indices]

    # Recast historical fields marked '+' as inputs. Only response is a target.
    model_header = [name.rstrip("+-") for name in FEATURES] + ["RESPONSE+"]
    Random(2026).shuffle(rows)
    picks = {name: [] for name in ("Highest income", "Spending + past yeses",
                                  "Response model")}
    ezr.the.Leaf = 40
    for fold in range(FOLDS):
        test = rows[fold::FOLDS]
        train = [row for index, row in enumerate(rows) if index % FOLDS != fold]
        training = ezr.Tbl([model_header] + [
            predictors(row) + [row[response]] for row in train
        ])
        rank = ezr.ranker(training)
        spending = sorted(row[spend] for row in train if row[spend] != "?")
        acceptances = sorted(row[accepts] for row in train if row[accepts] != "?")
        budget = max(1, round(len(test) * CONTACT_FRACTION))
        scores = (
            lambda row: row[income] if row[income] != "?" else float("-inf"),
            lambda row: (percentile(spending, row[spend])
                         + percentile(acceptances, row[accepts])),
            lambda row: -rank(predictors(row)),
        )
        # Stable sorting breaks ties in the same seeded, outcome-blind order.
        for selected, score in zip(picks.values(), scores):
            selected.extend(sorted(test, key=score, reverse=True)[:budget])
    return picks


def main():
    source = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    records = ezr.csv(str(source))
    columns = {name: index for index, name in enumerate(next(records))}
    response = columns["RESPONSE+"]
    rows = [row for row in records if row[response] in (0, 1)]
    picks = compare(rows, columns)
    contacts = len(picks["Response model"])
    responders = {name: sum(row[response] for row in selected)
                  for name, selected in picks.items()}

    print(f"Campaign contact test | {contacts:,} of {len(rows):,} customers per list")
    print("We split customers into five groups and gave each list the same budget")
    print("in each group. The model trained on the other four groups before scoring")
    print("each group. Then we checked who said yes.")
    print("For the current rule, we assumed equal weight for spending rank and past")
    print("campaign acceptance rank.")
    print()
    print(f"{'Contact list':<24} {'Said yes':>8} {'Yes rate':>9} "
          f"{'Past buys*':>11} {'Tenure*':>10}")
    purchase_indices = [columns[name] for name in PURCHASES]
    tenure = columns["CUSTOMER_DAYS+"]
    for name, selected in picks.items():
        buys = mean(sum(row[index] for index in purchase_indices) for row in selected
                    if all(row[index] != "?" for index in purchase_indices))
        days = mean(row[tenure] for row in selected if row[tenure] != "?")
        print(f"{name:<24} {responders[name]:>8} {responders[name] / contacts:>9.1%} "
              f"{buys:>11.1f} {days:>10.0f}")
    print("* Average historical purchases across web, catalog and store, and")
    print("  average days as a customer. The data measures neither future purchases")
    print("  nor future retention, and cannot show the extra sales caused by contact.")
    print()
    for question, baseline in (
        ("Is this better than contacting the richest customers?", "Highest income"),
        ("Does this find more responders than spending and past yeses?",
         "Spending + past yeses"),
    ):
        difference = responders["Response model"] - responders[baseline]
        if difference > 0:
            answer = f"Yes. The model found {difference} more people who said yes."
        elif difference < 0:
            answer = f"No. The model found {-difference} fewer people who said yes."
        else:
            answer = "They tied on the number of people who said yes."
        print(question)
        print(answer)


if __name__ == "__main__":
    main()
