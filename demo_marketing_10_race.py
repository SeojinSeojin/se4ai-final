"""Compare outreach rules at the same contact budget on held-out customers."""
from random import Random
from statistics import mean

from demo_marketing_01_remember import RESPONSE, TENURE, customers, purchases, summarize
from demo_marketing_07_choose import rank

INCOME = "INCOME"
SPEND = "MNTTOTAL"
PAST_YESES = "ACCEPTEDCMPOVERALL"


def main():
    profiles = {}
    for line, row in customers():
        response = row.pop(RESPONSE)
        if response not in (0, 1):
            continue
        key = tuple(row.items())
        profile = profiles.setdefault(key, (line, dict(row, purchases=purchases(row)), set()))
        profile[2].add(response)

    records = [(line, row, next(iter(responses)))
               for line, row, responses in profiles.values()
               if len(responses) == 1
               and all(row[column] is not None for column in (INCOME, SPEND, PAST_YESES))]
    Random(42).shuffle(records)
    split = len(records) * 4 // 5
    history = [dict(row, **{RESPONSE: response}) for _, row, response in records[:split]]
    pool = {line: row for line, row, _ in records[split:]}
    outcomes = {line: response for line, _, response in records[split:]}
    if not history or not pool:
        print("There are too few comparable records for a fair outreach comparison.")
        return

    budget = max(1, len(pool) // 10)
    spend_scale = max(row[SPEND] for row in pool.values()) or 1
    yes_scale = max(row[PAST_YESES] for row in pool.values()) or 1

    richest = sorted(pool, key=lambda line: (-pool[line][INCOME], line))
    current = sorted(pool, key=lambda line: (
        -(pool[line][SPEND] / spend_scale + pool[line][PAST_YESES] / yes_scale), line
    ))
    suggested = [line for _, line in rank(pool, history)]

    print("Sam's mail and phone budget")
    print(f"Each rule gets {budget} contacts from the same {len(pool)} held-out customers.")
    print("We counted matching profiles once and skipped conflicting responses and records")
    print("missing the fields needed for the comparisons.")
    print("The suggested list uses campaign results from other customers with similar")
    print("shopping frequency, purchase recency, tenure and past campaign responses.")
    print("The current rule gives equal weight to spending and past yeses after scaling")
    print("each by its highest value in the candidate pool.")
    print()
    print(f"{'Contact rule':<27} {'Said yes':>8}  {'Rate':>5}  {'Avg purchases':>13}  {'Avg tenure (days)':>17}")
    counts = []
    for label, ranking in (("Highest income", richest), ("Spending and past yeses", current),
                           ("Similar customers", suggested)):
        selected = ranking[:budget]
        count = sum(outcomes[line] == 1 for line in selected)
        counts.append(count)
        rows = [pool[line] for line in selected]
        purchase_mean = summarize(rows, lambda row: row["purchases"], ".1f", mean)
        tenure_mean = summarize(rows, lambda row: row[TENURE], ",.0f", mean)
        print(f"{label:<27} {count:>8}  {count / budget:>5.0%}  {purchase_mean:>13}  {tenure_mean:>17}")

    richest_count, current_count, suggested_count = counts
    for question, baseline in zip(
        ("Did it beat contacting the richest customers on response?",
         "Did it find more responders than the current rule?"), (richest_count, current_count)
    ):
        change = suggested_count - baseline
        verdict = f"Yes, {change} more" if change > 0 else (
            f"No, {-change} fewer" if change < 0 else "They tied on"
        )
        print(f"\n{question}\n{verdict} recorded yeses at the same budget.")
    print("\nPurchases and tenure describe the customers' history. Future buying and")
    print("retention would need to be measured in a new campaign.")


if __name__ == "__main__":
    main()
