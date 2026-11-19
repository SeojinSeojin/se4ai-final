"""Compare three ways to fill the same campaign contact list."""

from random import Random

from demo_marketing_01_remember import load_customers
from demo_marketing_02_guess import OUTREACH, RESPONSE, predict_from_neighbors

SPENDING = "MNTTOTAL"
PAST_YES = "ACCEPTEDCMPOVERALL"


def main():
    customers = [(record, row) for record, row in load_customers()
                 if row.get(RESPONSE) in (0, 1)]
    Random(42).shuffle(customers)
    split = len(customers) // 5
    held_out, history = customers[:split], [row for _, row in customers[split:]]
    if not held_out:
        print("Both comparisons need more customers with recorded campaign responses.")
        return

    predict = predict_from_neighbors(history, OUTREACH, (RESPONSE,))
    spend_scale = max((row.get(SPENDING, 0) for row in history), default=0) or 1
    yes_scale = max((row.get(PAST_YES, 0) for row in history), default=0) or 1
    budget = max(1, len(held_out) // 5)

    rules = (
        ("Similar customers' response history", lambda row: predict(row)[0]),
        ("Highest income", lambda row: row.get("INCOME", float("-inf"))),
        ("Spending and past yeses",
         lambda row: row[SPENDING] / spend_scale + row[PAST_YES] / yes_scale
         if SPENDING in row and PAST_YES in row else float("-inf")),
    )

    print(f"We used {len(history):,} past records to estimate who would say yes, based on "
          "how 30 customers with similar household and shopping histories responded.")
    print(f"Each rule gets {budget} contacts from the same {len(held_out):,} randomly "
          "held-out customers. Their campaign answers were checked after ranking.")
    print("The current rule gives spending and past yeses equal weight after dividing "
          "each by its highest value in the training records. Missing baseline values "
          "rank last and CSV order breaks ties.")
    print()
    results = []
    for label, score in rules:
        selected = sorted(held_out, key=lambda item: (-score(item[1]), item[0]))[:budget]
        yes = int(sum(row[RESPONSE] for _, row in selected))
        results.append(yes)
        print(f"{label}: {yes} of {budget} said yes ({yes / budget:.1%}).")

    for question, baseline in zip(
        ("Is the advice better than calling the richest customers?",
         "Does the advice find more responders than spending and past yeses?"),
        results[1:],
    ):
        difference = results[0] - baseline
        print(f"\n{question}")
        if difference:
            answer = "Yes" if difference > 0 else "No"
            direction = "more" if difference > 0 else "fewer"
            print(f"{answer}. The advice found {abs(difference)} {direction} yeses "
                  f"per {budget} contacts in this check.")
        else:
            print("The two rules tied in this check.")

    print("\nThe comparison measures campaign yeses. Extra purchases and future retention "
          "would need follow-up data.")


if __name__ == "__main__":
    main()
