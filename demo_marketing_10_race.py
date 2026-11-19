"""Compare three ways to allocate a fixed marketing contact budget."""

from bisect import bisect_left, bisect_right
from itertools import chain
from pathlib import Path
from random import Random
from statistics import mean

import ezr


FOLDS = 5
CONTACT_SHARE = 0.10
SEED = 42
DATA = Path(__file__).with_name("data") / "Marketing_Analytics.csv"


def percentile(reference, value):
    """Return a midrank percentile against the training customers."""
    if value == "?":
        return 0.0
    return (bisect_left(reference, value) + bisect_right(reference, value)) / (
        2 * len(reference)
    )


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    index = {name: position for position, name in enumerate(header)}
    income = index["INCOME"]
    spend = index["MNTTOTAL"]
    accepts = index["ACCEPTEDCMPOVERALL"]
    response = index["RESPONSE+"]
    tenure = index["CUSTOMER_DAYS+"]

    # Use recorded shopping activity and past campaign history to predict
    # response. Keep the campaign outcome and other goal columns out of scoring,
    # except that past purchase counts and web visits are available predictors.
    predictors = [
        "INCOME", "RECENCY", "MNTTOTAL", "MNTWINES",
        "NUMDEALSPURCHASES+", "NUMWEBPURCHASES+",
        "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+", "NUMWEBVISITSMONTH+",
        "ACCEPTEDCMP1", "ACCEPTEDCMP2", "ACCEPTEDCMP3", "ACCEPTEDCMP4",
        "ACCEPTEDCMP5", "ACCEPTEDCMPOVERALL",
    ]
    feature_indices = [index[name] for name in predictors]
    model_header = [name.rstrip("+") for name in predictors] + ["RESPONSE+"]

    def features(row):
        return [row[position] for position in feature_indices]

    rows = [row for row in source if row[response] != "?"]
    Random(SEED).shuffle(rows)
    selected = {name: [] for name in ("Response model", "Richest first", "Current rule")}
    total = 0
    for fold in range(FOLDS):
        test = rows[fold::FOLDS]
        train = [row for j, row in enumerate(rows) if j % FOLDS != fold]
        training_table = ezr.Tbl(
            chain([model_header], (features(row) + [row[response]] for row in train))
        )
        rank = ezr.ranker(training_table)
        spend_reference = sorted(row[spend] for row in train if row[spend] != "?")
        accepts_reference = sorted(row[accepts] for row in train if row[accepts] != "?")

        def current_rule(row):
            return percentile(spend_reference, row[spend]) + percentile(
                accepts_reference, row[accepts]
            )

        budget = round(len(test) * CONTACT_SHARE)
        total += budget
        selected["Response model"].extend(sorted(test, key=lambda row: rank(features(row)))[:budget])
        selected["Richest first"].extend(
            sorted(test, key=lambda row: (row[income] != "?", row[income]), reverse=True)[:budget]
        )
        selected["Current rule"].extend(sorted(test, key=current_rule, reverse=True)[:budget])

    print(f"Historical comparison for Sam. Each strategy gets {total:,} contacts "
          f"(about {CONTACT_SHARE:.0%} of {len(rows):,} customers).")
    print("Each customer was scored using a model trained on other customers.")
    print("The current rule gives equal weight to past spending rank and past campaign yes rank.")
    print()
    print(f"{'Contact strategy':<20} {'Responders':>10} {'Response rate':>14} "
          f"{'Avg past spend':>15} {'Avg tenure (days)':>18}")
    responders = {}
    for name, contacts in selected.items():
        count = sum(row[response] == 1 for row in contacts)
        responders[name] = count
        past_spend = mean(row[spend] for row in contacts if row[spend] != "?")
        days = mean(row[tenure] for row in contacts if row[tenure] != "?")
        print(f"{name:<20} {count:>10,} {count / total:>14.1%} "
              f"{past_spend:>15,.0f} {days:>18,.0f}")

    print()
    for question, baseline in (
        ("Is this better than contacting the richest customers?", "Richest first"),
        ("Does this find more responders than your current rule?", "Current rule"),
    ):
        difference = responders["Response model"] - responders[baseline]
        print(question)
        if difference > 0:
            print(f"Yes for campaign response. The model found {difference} more responders "
                  "with the same contact budget.")
        elif difference < 0:
            print(f"No on this comparison. The model found {-difference} fewer responders "
                  "with the same contact budget.")
        else:
            print("The two strategies found the same number of responders.")

    print()
    print("Past spending and tenure describe who each strategy selects. "
          "The data does not show future purchases, retention, or how many responses "
          "the contact itself caused.")


if __name__ == "__main__":
    main()
