"""Compare three ways to spend the same campaign contact budget."""

from random import Random
from statistics import mean, pstdev

from demo_marketing_01_remember import (
    COMPLAINT, FEATURES, RESPONSE, TENURE, load_customers, purchases,
)
from demo_marketing_02_guess import predict


def main():
    customers = load_customers()
    Random(42).shuffle(customers)
    split = len(customers) // 5
    history = customers[split:]
    candidates = [customer for customer in customers[:split]
                  if customer[RESPONSE] is not None]
    budget = max(1, len(candidates) // 5)

    past_campaigns = tuple(f"ACCEPTEDCMP{i}" for i in range(1, 6))
    rates = list(predict(history, candidates, (*FEATURES, *past_campaigns), RESPONSE))
    # Put spend and past acceptances on comparable scales using the training set.
    fields = ("MNTTOTAL", "ACCEPTEDCMPOVERALL")
    spend_and_acceptance = {}
    for field in fields:
        values = [row[field] for row in history if row[field] is not None]
        if values:
            spend_and_acceptance[field] = (mean(values), pstdev(values) or 1)

    def current_rule(index):
        row = candidates[index]
        return sum((row[field] - center) / scale for field, (center, scale)
                   in spend_and_acceptance.items() if row[field] is not None)

    def income_rule(index):
        income = candidates[index]["INCOME"]
        return income if income is not None else float("-inf")

    def shortlist(score):
        ranked = sorted(range(len(candidates)), key=score, reverse=True)
        return [candidates[index] for index in ranked[:budget]]

    def observed_yes(rows):
        return sum(row[RESPONSE] == 1 for row in rows)

    def recorded_average(rows, measure):
        values = [value for row in rows if (value := measure(row)) is not None]
        return f"{mean(values):,.1f}" if values else "unknown"

    advice = shortlist(rates.__getitem__)
    richest = shortlist(income_rule)
    current = shortlist(current_rule)
    print(f"Campaign budget test for Sam — {budget} contacts per list")
    print(f"We tested on {len(candidates)} shoppers whose campaign answers were hidden")
    print(f"when building the lists. The advice uses answers from {len(history):,} other")
    print("shoppers with similar shopping habits and past campaign activity.")
    print("Your current rule gives spending and past yeses equal weight after")
    print("adjusting for their different scales.")
    print()
    print(f"{'Contact list':<28} {'Said yes':>12} {'Avg. orders':>12} "
          f"{'Avg. tenure (days)':>19} {'Complained':>12}")
    for label, rows in (("Similar shoppers", advice), ("Highest income", richest),
                        ("Spend + past yeses", current)):
        yes = observed_yes(rows)
        complaints = recorded_average(rows, lambda row: (
            None if row[COMPLAINT] is None else 100 * (row[COMPLAINT] > 0)
        ))
        print(f"{label:<28} {yes:>4} ({yes / budget:>4.0%}) "
              f"{recorded_average(rows, purchases):>12} "
              f"{recorded_average(rows, lambda row: row[TENURE]):>19} "
              f"{complaints + '%' if complaints != 'unknown' else complaints:>12}")
    for question, baseline in (
        ("1. Is the advice better than contacting the richest shoppers?", richest),
        ("2. Does the advice find more responders than spending and past yeses?", current),
    ):
        difference = observed_yes(advice) - observed_yes(baseline)
        print(f"\n{question}")
        if difference:
            direction = "more" if difference > 0 else "fewer"
            answer = "Yes" if difference > 0 else "No"
            print(f"{answer}, on recorded replies. The advice found "
                  f"{abs(difference)} {direction} yeses for the same {budget} contacts.")
        else:
            print(f"It tied. Both lists found {observed_yes(advice)} yeses.")
    print("\nOrders, tenure and complaints describe past customer behavior.")
    print("Future buying, retention and the effect of making contact are unknown.")


if __name__ == "__main__":
    main()
