"""Compare three outreach rules at the same contact budget on held-out customers."""

from pathlib import Path
from random import Random
from statistics import mean, median

import ezr
from demo_marketing_02_guess import CAMPAIGN_FIELDS, predict
from demo_marketing_04_flow import INITIAL_HISTORY, RESPONSE_THRESHOLD, TARGETS
from demo_marketing_06_justify import CONTACT_LIMIT


def report(question, baseline_name, advice, baseline):
    print(f"\n{question}")
    print(f"  {'Contact list':<30} {'Said yes':>13} {'Avg. purchases':>16} {'Avg. days as customer':>23}")
    for name, outcomes in (("Similar-customer advice", advice), (baseline_name, baseline)):
        responses, purchases, tenure = zip(*outcomes)
        print(f"  {name:<30} {sum(responses):>5} / {len(outcomes):<5}"
              f" {mean(purchases):>16.1f} {mean(tenure):>23,.0f}")
    difference = sum(row[0] for row in advice) - sum(row[0] for row in baseline)
    if difference:
        direction = "more" if difference > 0 else "fewer"
        print(f"  The advice found {abs(difference)} {direction} responders at the same budget.")
    else:
        print("  The two lists found the same number of responders at the same budget.")


def main():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    source = ezr.Tbl(ezr.csv(str(path)))
    response, *channels, tenure = (source.names.index(name) for name in TARGETS)
    income, spend, past_yes = (source.names.index(name) for name in
                               ("INCOME", "MNTTOTAL", "ACCEPTEDCMPOVERALL"))
    required = (response, *channels, tenure, income, spend, past_yes)
    customers = [row for row in source.rows if all(row[i] != "?" for i in required)]
    Random(42).shuffle(customers)
    folds = 5
    if len(customers) < folds * CONTACT_LIMIT:
        print("Too few complete customer records to compare the lists at the same budget.")
        return

    inputs = CAMPAIGN_FIELDS.difference(TARGETS)
    advice, richest, current = [], [], []

    def outcomes(row):
        return row[response], sum(row[i] for i in channels), row[tenure]

    for fold in range(folds):
        candidates = customers[fold::folds]
        history = [row for i, row in enumerate(customers) if i % folds != fold]
        reference = [outcomes(row) for row in history[:INITIAL_HISTORY]]
        purchase_cutoff = median(row[1] for row in reference)
        tenure_cutoff = median(row[2] for row in reference)

        def advice_score(row):
            (chance, *purchases, days), _ = predict(source.names, history, row, inputs, TARGETS)
            orders = sum(purchases)
            qualifies = (chance >= RESPONSE_THRESHOLD and orders >= purchase_cutoff
                         and days >= tenure_cutoff)
            return qualifies, chance, orders, days

        for result, score in (
            (advice, advice_score),
            (richest, lambda row: row[income]),
            (current, lambda row: (row[past_yes], row[spend])),
        ):
            chosen = sorted(candidates, key=score, reverse=True)[:CONTACT_LIMIT]
            result.extend(outcomes(row) for row in chosen)

    print(f"Outreach comparison on {len(customers):,} customer records")
    print(f"Each rule gets {CONTACT_LIMIT} contacts in each of {folds} groups. "
          "The advice learns from customers outside the group being ranked.")
    print("The advice gives priority to customers whose peers meet all three targets, "
          "then ranks by estimated acceptance, purchases and time as customers.")
    print("We interpret the current rule as ranking by prior yeses first, then by total spend.")
    report("Is the advice better than contacting the richest customers?", "Highest income",
           advice, richest)
    report("Does it find more responders than Sam’s current rule?", "Past yeses and spending",
           advice, current)
    print("\nSaid yes counts acceptances of the recorded offer. Purchases and time as "
          "customers come from existing records. The comparison cannot measure "
          "extra purchases or future retention caused by outreach.")


if __name__ == "__main__":
    main()
