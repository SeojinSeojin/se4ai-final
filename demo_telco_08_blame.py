"""Identify the strongest single churn signal and compare internet plans."""

from bisect import bisect_right
from collections import defaultdict
from math import log
from random import Random
from statistics import mean, quantiles

from demo_marketing_01_remember import read_moot
from demo_telco_01_remember import DATA, GROUPS, tenure_group
from demo_telco_05_blame import probability
from demo_telco_07_blame import CONTEXT, fit


def churn_groups(rows, field, cutoffs=()):
    groups = defaultdict(list)
    for row in rows:
        value = row[field]
        group = bisect_right(cutoffs, float(value)) if cutoffs and value is not None else value
        groups[group].append(row["churn"] == "Yes")
    return groups


def strongest_signal(rows):
    shuffled = rows.copy()
    Random(42).shuffle(shuffled)
    losses = {}
    for field in rows[0].keys() - {"customerID", "churn"}:
        loss = 0.0
        for fold in range(5):
            train = [row for i, row in enumerate(shuffled) if i % 5 != fold]
            test = shuffled[fold::5]
            cutoffs = ()
            if field == "tenure" or field[0].isupper():
                values = [float(row[field]) for row in train if row[field] is not None]
                if len(set(values)) > 4:
                    cutoffs = quantiles(values)
            groups = churn_groups(train, field, cutoffs)
            for group, outcomes in churn_groups(test, field, cutoffs).items():
                history = groups.get(group, ())
                rate = (sum(history) + 1) / (len(history) + 2)
                left = sum(outcomes)
                loss -= left * log(rate) + (len(outcomes) - left) * log(1 - rate)
        losses[field] = loss

    winner = min(losses, key=losses.get)
    print(f"Which single fact tells us the most? {GROUPS.get(winner, winner)}.")
    print("  It gave the most accurate churn probabilities on held-out accounts.")
    print("  We tested one account detail at a time, using four bands for numeric fields with many values.")
    for group, outcomes in sorted(churn_groups(rows, winner).items(),
                                  key=lambda item: mean(item[1]), reverse=True):
        label = str(group).replace("_", " ").capitalize()
        print(f"  {label}: {mean(outcomes):.1%} left ({sum(outcomes):,} of {len(outcomes):,}).")


def internet_comparison(rows):
    print("\nDoes faster internet reduce churn? Fiber customers left more often.")
    groups = churn_groups(rows, "internetService")
    for key, label in (("Fiber_optic", "Fiber"), ("DSL", "DSL"), ("No", "No internet")):
        outcomes = groups[key]
        print(f"  {label}: {mean(outcomes):.1%} left ({sum(outcomes):,} of {len(outcomes):,}).")

    # Compare subscribers only, with a common mix of customer characteristics.
    subscribers = [
        dict(row, tenure_band=tenure_group(int(row["tenure"])))
        for row in rows if row["internetService"] in ("DSL", "Fiber_optic")
        and all(row[field] is not None for field in (*CONTEXT, "tenure"))
    ]
    fiber = [row["internetService"] == "Fiber_optic" for row in subscribers]
    weights, scores = fit(subscribers, CONTEXT, [fiber])
    baseline = [score - weights[1] * has_fiber for score, has_fiber in zip(scores, fiber)]
    dsl_rate = mean(probability(score) for score in baseline)
    fiber_rate = mean(probability(score + weights[1]) for score in baseline)
    print("  With the same mix of contracts, tenure, billing and demographics,")
    print(f"  estimated churn was {fiber_rate:.1%} for fiber and {dsl_rate:.1%} for DSL.")
    print("  The data records plan type. It cannot show whether an upgrade would")
    print("  make a customer stay, so these results give little reason to fund")
    print("  fiber upgrades as a retention tactic.")


def main():
    rows = [row for row in read_moot(DATA) if row["churn"] in ("Yes", "No")]
    strongest_signal(rows)
    internet_comparison(rows)


if __name__ == "__main__":
    main()
