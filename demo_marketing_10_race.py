"""Compare three ways to spend the same contact budget on historical customers."""

from random import Random
from statistics import mean

import ezr
from demo_marketing_02_guess import CAMPAIGN_FEATURES, NEIGHBORS, fit
from demo_marketing_04_flow import TARGETS, score
from demo_marketing_07_choose import CONTACT_BUDGET


GROUPS = 5
METHODS = ("Similar-customer advice", "Highest income", "Spending and past yeses")


def main():
    source = ezr.csv("data/Marketing_Analytics.csv")
    names = next(source)
    income, spend, yeses = map(names.index, ("INCOME", "MNTTOTAL", "ACCEPTEDCMPOVERALL"))
    response, *channels, tenure = map(names.index, TARGETS)

    def purchases(row):
        return sum(row[at] for at in channels)

    rows = [row for row in source if row[response] in (0, 1)
            and all(row[at] != "?" for at in (*channels, tenure))]
    Random(42).shuffle(rows)
    selected = [[] for _ in METHODS]

    for group in range(GROUPS):
        candidates = rows[group::GROUPS]
        history = [row for i, row in enumerate(rows) if i % GROUPS != group]
        model = fit(names, history, CAMPAIGN_FEATURES, TARGETS)
        baseline = ezr.o(
            purchases=ezr.adds(map(purchases, history)),
            tenure=ezr.adds(row[tenure] for row in history),
        )
        profiles = fit(names, candidates, CAMPAIGN_FEATURES, ()).rows
        priorities = [score(model, profile, baseline) for profile in profiles]
        spend_scale, yes_scale = (
            ezr.adds(row[at] for row in history if row[at] != "?") for at in (spend, yeses)
        )

        richest = [row[income] if row[income] != "?" else float("-inf") for row in candidates]
        current = [
            ezr.norm(spend_scale, row[spend]) + ezr.norm(yes_scale, row[yeses])
            if row[spend] != "?" and row[yeses] != "?" else float("-inf")
            for row in candidates
        ]
        for contacts, scores in zip(selected, (priorities, richest, current)):
            ranked = sorted(zip(scores, candidates), key=lambda pair: (
                float("-inf") if pair[0] is None else pair[0]
            ), reverse=True)
            contacts.extend(row for _, row in ranked[:CONTACT_BUDGET])

    totals = [sum(row[response] for row in contacts) for contacts in selected]
    print(f"Historical campaign comparison across {len(rows):,} customers with known outcomes.")
    print(f"Each method got {CONTACT_BUDGET} contacts in each of {GROUPS} groups. "
          "The advice learned from customers outside the group it was ranking.")
    print(f"The advice uses the {NEIGHBORS} most similar customers. Response gets half the weight, "
          "with purchases and recorded time as a customer getting a quarter each.")
    print("For the current rule, total spend and earlier campaign yeses get equal weight "
          "after putting them on the same scale.")
    print(f"\n{'Contact rule':<25} {'Responded':>14} {'Avg purchases':>14} {'Avg days as customer':>21}")
    for method, contacts, replies in zip(METHODS, selected, totals):
        result = f"{replies}/{len(contacts)} ({replies / len(contacts):.0%})"
        print(f"{method:<25} {result:>14} {mean(map(purchases, contacts)):>14.1f} "
              f"{mean(row[tenure] for row in contacts):>21,.0f}")

    for question, comparison in zip((
        "Does the advice beat contacting the richest customers on replies?",
        "Does the advice find more responders than spending and past yeses?",
    ), totals[1:]):
        difference = totals[0] - comparison
        verdict = (f"Yes, {difference} more replies." if difference > 0 else
                   f"No, {-difference} fewer replies." if difference < 0 else
                   "They tied on replies.")
        print(f"\n{question} {verdict}")
    print("\nPurchases and time as a customer describe recorded history. "
          "A new campaign would be needed to measure extra purchases or future retention.")


if __name__ == "__main__":
    main()
