"""Compare three outreach rules on the same held-out campaign results."""

from random import Random
from statistics import mean

from demo_marketing_01_remember import (
    COMPLAINT, RESPONSE, TENURE, percentile_ranks, read_customers,
)
from demo_marketing_07_choose import rank_customers
from demo_marketing_09_spot import INCOME, SPENDING

PAST_ACCEPTANCES = "ACCEPTEDCMPOVERALL"
FOLDS = 5
CONTACT_SHARE = 0.10


def compare_rules(customers):
    selected = {"Similar customers": [], "Highest income": [], "Spending and past yeses": []}
    for fold in range(FOLDS):
        candidates = dict(customers[fold::FOLDS])
        history = [row for index, (_, row) in enumerate(customers) if index % FOLDS != fold]
        budget = max(1, int(len(candidates) * CONTACT_SHARE))
        spend_rank = percentile_ranks(row[SPENDING] for row in candidates.values())
        acceptance_rank = percentile_ranks(row[PAST_ACCEPTANCES] for row in candidates.values())

        def current_priority(record):
            row = candidates[record]
            return -(spend_rank[row[SPENDING]] + acceptance_rank[row[PAST_ACCEPTANCES]]), record

        similar = rank_customers(candidates, history)
        richest = sorted(candidates, key=lambda record: (-candidates[record][INCOME], record))
        current = sorted(candidates, key=current_priority)
        selected["Similar customers"].extend(row for _, row, _ in similar[:budget])
        selected["Highest income"].extend(candidates[record] for record in richest[:budget])
        selected["Spending and past yeses"].extend(candidates[record] for record in current[:budget])
    return selected


def average(rows, field):
    values = [row[field] for row in rows if row[field] is not None]
    return f"{mean(values):,.1f}" if values else "unknown"


def answer(responses, baseline):
    difference = responses["Similar customers"] - responses[baseline]
    if difference == 0:
        return "The two rules found the same number of responders."
    direction = "more" if difference > 0 else "fewer"
    return f"The similar-customer rule found {abs(difference)} {direction} responders."


def main():
    customers = [
        (record, row) for record, row in read_customers()
        if row[RESPONSE] in (0, 1)
        and all(row[field] is not None for field in (INCOME, SPENDING, PAST_ACCEPTANCES))
    ]
    if len(customers) < FOLDS:
        print("Too few customers have the records needed to compare the three rules.")
        return
    Random(7).shuffle(customers)
    selected = compare_rules(customers)
    responses = {rule: sum(row[RESPONSE] == 1 for row in rows)
                 for rule, rows in selected.items()}
    budget = len(selected["Similar customers"])

    print(f"Outreach backtest on {len(customers):,} customers with the required records")
    print(f"Each rule gets {budget} contacts, about 10% of the customers. We split the data")
    print("into five groups and rank each group with its campaign answers hidden.")
    print("The similar-customer rule uses answers from the other four groups and matches")
    print("on shopping, account and household history. The current rule weights spending")
    print("rank and past campaign acceptance rank equally.")
    print()
    print(f"{'Contact rule':<25} {'Said yes':>13} {'Avg purchases':>15}"
          f" {'Avg customer days':>18} {'Complaints':>12}")
    for rule, rows in selected.items():
        yes = responses[rule]
        rate = f"{yes}/{budget} ({yes / budget:.1%})"
        complaints = sum(row[COMPLAINT] == 1 for row in rows)
        known = sum(row[COMPLAINT] is not None for row in rows)
        print(f"{rule:<25} {rate:>13} {average(rows, 'purchases'):>15}"
              f" {average(rows, TENURE):>18} {f'{complaints}/{known}':>12}")

    print("\nIs this better than contacting the richest customers?")
    print(answer(responses, "Highest income"))
    print("\nDoes this beat our spending and past-acceptance rule on response?")
    print(answer(responses, "Spending and past yeses"))
    print("\nPurchases and customer days describe past shopping and tenure.")
    print("The backtest measures recorded campaign response. Future purchases,")
    print("retention and the extra sales caused by outreach are unmeasured.")


if __name__ == "__main__":
    main()
