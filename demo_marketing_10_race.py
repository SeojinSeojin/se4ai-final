"""Compare three outreach lists at the same contact budget."""

from bisect import bisect_right
from random import Random

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import CALL_FIELDS, NEIGHBORS, RESPONSE, similar_customers
from demo_marketing_04_flow import TARGETS, outcomes
from demo_marketing_07_choose import RESPONSE_BUDGET
from demo_marketing_09_spot import INCOME, SPEND

PAST_YES = "ACCEPTEDCMPOVERALL"


def main():
    fields = (INCOME, SPEND, PAST_YES, *TARGETS)
    rows = [row for _, row in load_customers()
            if row[RESPONSE] in (0, 1) and all(row[name] is not None for name in fields)]
    Random(42).shuffle(rows)
    test_size = len(rows) // 4
    history = rows[test_size:test_size + RESPONSE_BUDGET]
    candidates = rows[:test_size]
    if not candidates or not history:
        print("There are too few complete records to compare the three contact lists.")
        return

    budget = max(1, len(candidates) // 10)
    spend_ranks = sorted(row[SPEND] for row in candidates)
    yes_ranks = sorted(row[PAST_YES] for row in candidates)

    def current_rule(row):
        return (bisect_right(spend_ranks, row[SPEND])
                + bisect_right(yes_ranks, row[PAST_YES]))

    def advice(row):
        peers = similar_customers(row, history, CALL_FIELDS, (RESPONSE,))
        return sum(peer[RESPONSE] for peer in peers) / len(peers) if peers else -1

    def shortlist(score):
        return sorted(candidates, key=score, reverse=True)[:budget]

    richest = shortlist(lambda row: row[INCOME])
    current = shortlist(current_rule)
    recommended = shortlist(advice)

    print(f"We replayed the last campaign with {len(candidates):,} customers held aside "
          f"and the same budget of {budget:,} contacts per list (about 10%).")
    print(f"The advice ranks customers by how often up to {NEIGHBORS} similar shoppers from "
          f"a separate sample of {len(history):,} said yes.")
    print("We modeled the current rule by giving equal weight to each customer's "
          "rank in total spending and rank in earlier campaign acceptances. "
          "Ties follow the shuffled customer order.")

    results = []
    for label, selected in (("Highest income", richest),
                            ("Spending and past yeses", current),
                            ("Similar-shopper advice", recommended)):
        response, orders, tenure = outcomes(selected)
        yes = sum(row[RESPONSE] == 1 for row in selected)
        results.append(yes)
        print(f"\n{label}: {yes} of {budget} said yes ({response:.1%}), "
              f"with {orders:.1f} past purchases and {tenure:,.0f} days "
              "as customers on average.")

    income_yes, current_yes, advice_yes = results
    for question, baseline in (
        ("Does the advice find more responders than contacting the richest customers?",
         income_yes),
        ("Does the advice find more responders than the spending and past-yes rule?",
         current_yes),
    ):
        gap = advice_yes - baseline
        answer = (f"Yes. The advice found {gap} more in this replay." if gap > 0 else
                  f"No. The advice found {-gap} fewer in this replay." if gap < 0 else
                  "They tied in this replay.")
        print(f"\n{question}\n{answer}")

    print("\nPurchases and customer tenure describe past behavior. A randomized mail "
          "or phone pilot would measure extra purchases and whether customers stay longer.")


if __name__ == "__main__":
    main()
