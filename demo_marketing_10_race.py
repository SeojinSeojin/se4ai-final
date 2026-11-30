"""Compare three outreach rankings at the same contact budget."""

import pandas as pd
from sklearn.model_selection import train_test_split

from demo_marketing_01_remember import CHANNELS, load_customers
from demo_marketing_04_flow import COUPON_SHARE, coupon_advice, fit_coupon_policy


def report(question, comparison, baseline, advice):
    print(f"\n{question}")
    for label, selected in [(comparison, baseline), ("Response model", advice)]:
        responses = int(selected["RESPONSE"].sum())
        print(f"  {label}: {responses} of {len(selected)} said yes "
              f"({selected['RESPONSE'].mean():.1%}).")
    difference = int(advice["RESPONSE"].sum() - baseline["RESPONSE"].sum())
    if difference:
        direction = "more" if difference > 0 else "fewer"
        answer = "Yes" if difference > 0 else "No"
        print(f"  {answer} on campaign response. The model found {abs(difference)} "
              f"{direction} responders at the same budget.")
    else:
        print("  Both lists found the same number of responders.")


def main():
    customers = load_customers().dropna(subset=["RESPONSE"])
    fields = CHANNELS + [
        "AGE", "INCOME", "KIDHOME", "TEENHOME", "RECENCY", "CUSTOMER_DAYS",
        "MNTTOTAL", "MNTWINES", "ACCEPTEDCMPOVERALL",
    ]
    learning, check = train_test_split(
        customers, test_size=0.25, random_state=42, stratify=customers["RESPONSE"]
    )
    policy = fit_coupon_policy(learning, fields)
    check = check.sort_index()
    _, chances = coupon_advice(policy, check[fields])

    budget = max(1, int(len(check) * COUPON_SHARE))
    advice = check.loc[pd.Series(chances, index=check.index).nlargest(budget).index]
    income = check["INCOME"].fillna(-float("inf"))
    richest = check.loc[income.nlargest(budget).index]
    # Equal weight for the two ranks keeps spending units from dominating.
    history = check[["MNTTOTAL", "ACCEPTEDCMPOVERALL"]]
    current_scores = history.rank(pct=True, na_option="bottom").mean(axis=1)
    current = check.loc[current_scores.nlargest(budget).index]

    print(f"We compared three lists of {budget} contacts each (about {COUPON_SHARE:.0%} "
          f"of {len(check):,} customers set aside for the check).")
    print("We trained the model on other customers and ranked the check group "
          "before comparing their recorded yes or no answers.")
    report("Would we do better than contacting the richest customers?",
           "Highest recorded income", richest, advice)
    for label, selected in [("Highest recorded income", richest), ("Response model", advice)]:
        print(f"  {label} averaged {selected[CHANNELS].sum(axis=1, min_count=len(CHANNELS)).mean():.1f} "
              f"past purchases and {selected['CUSTOMER_DAYS'].mean():,.0f} days as a customer.")

    report("Would we find more responders than with our current rule?",
           "Past spending and campaign yeses", current, advice)
    print("  We gave total past spending and the number of past campaign yeses "
          "equal weight by averaging their percentile ranks.")
    print("\nThe campaign results measure historical response. A live test would "
          "measure extra purchases and whether customers stay longer.")


if __name__ == "__main__":
    main()
