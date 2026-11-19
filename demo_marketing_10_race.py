"""Compare three targeting rules at the same contact budget."""
from collections import defaultdict
from pathlib import Path
from random import Random

import ezr


FOLDS = 5
CONTACT_SHARE = 0.20
RESPONSE = "RESPONSE+"


def ranks(rows, at):
    """Give tied values the same rank and put missing values last."""
    values = sorted(
        (row[at], index) for index, row in enumerate(rows) if row[at] != "?"
    )
    scores = [0] * len(rows)
    previous = None
    for rank, (value, index) in enumerate(values, 1):
        if value != previous:
            tied_rank = rank
            previous = value
        scores[index] = tied_rank
    return scores


def main():
    source = ezr.csv(str(Path(__file__).parent / "data/Marketing_Analytics.csv"))
    names = next(source)
    response, income, spend, accepts = map(
        names.index, (RESPONSE, "INCOME", "MNTTOTAL", "ACCEPTEDCMPOVERALL")
    )

    # The other goal-tagged fields describe history in this file.
    # Use explicit predictors and keep the latest campaign outcome hidden at scoring.
    excluded = {"Z_COSTCONTACT", "Z_REVENUE", "COMPLAIN-", "CUSTOMER_DAYS+"}
    features = [
        at for at, name in enumerate(names)
        if at != response and name not in excluded and not name.endswith("X")
    ]
    model_names = [names[at].rstrip("+-") for at in features] + [RESPONSE]
    groups = defaultdict(list)
    for row in source:
        if row[response] in (0, 1):
            groups[tuple(row[at] for at in features)].append(row)

    # Keep identical predictor profiles in the same fold.
    rng = Random(42)
    profiles = list(groups.values())
    rng.shuffle(profiles)
    folds = [[] for _ in range(FOLDS)]
    for group in profiles:
        min(folds, key=len).extend(group)

    results = defaultdict(list)
    ezr.the.Leaf = 40
    for held_out, test in enumerate(folds):
        training = ezr.Tbl(
            [model_names] + [
                [row[at] for at in features] + [row[response]]
                for index, fold in enumerate(folds) if index != held_out
                for row in fold
            ]
        )
        score = ezr.ranker(training)
        model = {}
        rng.shuffle(test)  # Shared tie-break order, independent of response.
        richest = ranks(test, income)
        current = [a + b for a, b in zip(ranks(test, spend), ranks(test, accepts))]
        for index, row in enumerate(test):
            model[index] = -score([row[at] for at in features] + ["?"])

        budget = max(1, round(len(test) * CONTACT_SHARE))
        for label, scores in (
            ("Highest income", richest),
            ("High spend and past yeses", current),
            ("Response model", model),
        ):
            selected = sorted(range(len(test)), key=scores.__getitem__, reverse=True)[:budget]
            results[label].extend(test[index] for index in selected)

    print("Campaign targeting at the same contact budget")
    print(f"Assumption: contact {CONTACT_SHARE:.0%} of customers. "
          "The current rule gives equal weight to spending rank and past yeses rank.")
    print("Each customer was scored using a model trained on four other groups.")
    print("We counted actual yeses to the latest recorded campaign.\n")
    print(f"{'Targeting rule':34} {'Contacts':>8} {'Yeses':>7} {'Yes rate':>9}")
    for label, rows in results.items():
        yes = sum(row[response] for row in rows)
        print(f"{label:34} {len(rows):8d} {yes:7d} {yes / len(rows):9.1%}")

    model_yes = sum(row[response] for row in results["Response model"])
    for label, question in (
        ("Highest income", "Does the model beat contacting the richest customers?"),
        ("High spend and past yeses", "Does the model find more responders than the current rule?"),
    ):
        difference = model_yes - sum(row[response] for row in results[label])
        verdict = (
            f"Yes, by {difference} extra yeses." if difference > 0 else
            f"No, it found {-difference} fewer yeses." if difference < 0 else
            "No, both found the same number of yeses."
        )
        print(f"\n{question} {verdict}")

    print("\nThese results measure campaign response. The file has no follow-up "
          "measure of purchases or retention after this campaign.")


if __name__ == "__main__":
    main()
