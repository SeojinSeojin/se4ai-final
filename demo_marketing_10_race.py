"""Replay two outreach decisions at the same contact budget as Sam's rules."""

from pathlib import Path
from random import Random
from statistics import median

import ezr
from demo_marketing_02_guess import CHANNELS, PROFILE, fit, guess
from demo_marketing_04_flow import TARGET
from demo_marketing_07_choose import INPUTS, RESPONSE


def compare(question, candidates, budget, advice, baseline, baseline_name, outcome, label):
    print(f"\n{question}")
    counts = []
    for name, score in (("Our advice", advice), (baseline_name, baseline)):
        contacted = sorted(candidates, key=score, reverse=True)[:budget]
        count = sum(outcome(row) for row in contacted)
        counts.append(count)
        print(f"  {name} — {count} of {budget} {label} ({count / budget:.1%}).")
    difference = counts[0] - counts[1]
    if difference:
        answer = "Yes" if difference > 0 else "No"
        direction = "more" if difference > 0 else "fewer"
        print(f"{answer}. In this replay, our list had {abs(difference)} {direction}.")
    else:
        print("They tied in this replay.")


def main():
    source = ezr.csv(str(Path(__file__).with_name("data") / "Marketing_Analytics.csv"))
    names = next(source)
    purchases = tuple(CHANNELS.values())
    tenure = "CUSTOMER_DAYS+"
    spending, accepts = "MNTTOTAL", "ACCEPTEDCMPOVERALL"
    required = ("INCOME", spending, accepts, tenure, RESPONSE, *purchases)
    customers = [dict(zip(names, row)) for row in source]
    eligible = [row for row in customers if row[RESPONSE] in (0, 1)
                and all(row[name] != "?" for name in required)]
    Random(42).shuffle(eligible)
    split = len(eligible) * 3 // 4
    history, candidates = eligible[:split], eligible[split:]
    if not history or not candidates:
        print("There are too few complete records to compare either contact rule.")
        return
    budget = max(1, len(candidates) // 10)

    def purchase_count(row):
        return sum(row[name] for name in purchases)

    min_purchases = median(map(purchase_count, history))
    min_days = median(row[tenure] for row in history)

    def qualified(row):
        return (row[RESPONSE] == 1 and purchase_count(row) >= min_purchases
                and row[tenure] >= min_days)

    def predictor(inputs, target, outcome):
        def profile(row):
            return [row[name] for name in inputs]

        table = fit([*inputs, target],
                    [profile(row) + [int(outcome(row))] for row in history],
                    inputs, (target,))
        # Round away floating-point drift so tied neighbor counts stay tied.
        return lambda row: round(guess(table, profile(row), table.y[0]), 10)

    response_score = predictor(INPUTS, RESPONSE, lambda row: row[RESPONSE])
    joint_score = predictor(PROFILE, TARGET, qualified)
    baseline = fit(names, ([row[name] for name in names] for row in history),
                   (spending, accepts), ())

    def current_rule(row):
        return sum(ezr.norm(col, row[col.txt]) for col in baseline.x)

    print(f"We used {len(history):,} past customer records to build the advice and "
          f"set it against both rules on the same {len(candidates):,} separate records.")
    print(f"Each rule gets {budget} calls or mailings (about 10% of that list). "
          "Ties follow the same shuffled list order.")
    print(f"{len(customers) - len(eligible):,} records lacked a usable comparison value.")

    compare("Is the advice better than contacting our richest customers?",
            candidates, budget, joint_score, lambda row: row["INCOME"],
            "Highest income first", qualified, "met all three goals")
    print(f"Meeting all three means saying yes to the last campaign, making at least "
          f"{min_purchases:g} store, web or catalog purchases in total, and having been "
          f"a customer for at least {min_days:g} days.")
    print("The purchase and tenure cutoffs are typical values (medians) from the "
          "past records. Recorded tenure is our stand-in for staying.")
    print("The advice looks at those three outcomes for the 25 closest past customers "
          "by age, income and numbers of children and teens at home.")

    compare("Does the advice beat our spending and past-acceptance rule for responses?",
            candidates, budget, response_score, current_rule,
            "Spending and earlier acceptances", lambda row: row[RESPONSE], "said yes")
    print("We gave spending and earlier acceptances equal weight after putting them "
          "on the same scale using the past records.")
    print("The advice uses last-campaign results from the 25 closest past customers "
          "by household profile, earlier acceptances, spending and time since last purchase.")
    print("\nThese are results from one historical split. A live test would measure "
          "whether calls or mailings generate extra sales, responses or retention.")


if __name__ == "__main__":
    main()
