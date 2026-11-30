"""Compare outreach rankings with the same budget on held-out customers."""

from sklearn.model_selection import train_test_split

from demo_marketing_01_remember import CHANNELS, load_customers
from demo_marketing_04_flow import MAIL_SHARE, RESPONSE, coupon_advice, fit_coupon_rule
from demo_marketing_06_justify import MEASURES


def main():
    customers = load_customers()
    earlier = [name for name in customers if name.startswith("ACCEPTEDCMP")
               and name[-1].isdigit()]
    customers["earlier_accepts"] = customers[earlier].sum(axis=1, min_count=len(earlier))
    customers["purchases"] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))
    # Use a common pool where both baselines and the response can be measured.
    eligible = customers.dropna(subset=[RESPONSE, "INCOME", "MNTTOTAL", "earlier_accepts"])
    history, review = train_test_split(
        eligible, test_size=0.25, random_state=42, stratify=eligible[RESPONSE]
    )

    features = list(MEASURES)
    rule = fit_coupon_rule(history, features)
    chances, _ = coupon_advice(rule, review[features])
    budget = max(1, int(len(review) * MAIL_SHARE))

    # Give spending and earlier acceptances equal weight despite different units.
    current_score = review[["MNTTOTAL", "earlier_accepts"]].rank(pct=True).mean(axis=1)
    ranked = review.assign(predicted=chances, current=current_score).sort_index()
    advice = ranked.nlargest(budget, "predicted")
    richest = ranked.nlargest(budget, "INCOME")

    print(f"Each rule gets {budget:,} contacts (about {MAIL_SHARE:.0%} of the "
          f"{len(review):,} customers with complete comparison data set aside for this check).")
    print("The model learned from a separate group. It ranks customers using recent shopping, "
          "recorded spending, time as a customer, and earlier offer acceptances.")
    print("For the current rule, spending rank and earlier acceptance rank count equally.")

    comparisons = [
        ("1. Is the advice better than contacting the richest customers?",
         "Highest income", richest),
        ("2. Does the advice find more responders than the current rule?",
         "Spending and earlier acceptances", ranked.nlargest(budget, "current")),
    ]
    for question, label, baseline in comparisons:
        print(f"\n{question}")
        for name, group in [("Model advice", advice), (label, baseline)]:
            print(f"  {name} picked {int(group[RESPONSE].sum())} of {budget} who responded "
                  f"to the last campaign ({group[RESPONSE].mean():.1%}).")
        difference = int(advice[RESPONSE].sum() - baseline[RESPONSE].sum())
        if difference:
            direction = "more" if difference > 0 else "fewer"
            print(f"  The advice found {abs(difference)} {direction} responders "
                  "for the same budget in this check.")
        else:
            print("  Both rules found the same number of responders in this check.")

    print("\nCompared with the highest-income list, the model's list averaged "
          f"{advice['purchases'].mean():.1f} vs. {richest['purchases'].mean():.1f} "
          f"recorded purchases and {advice['CUSTOMER_DAYS+'].mean():,.0f} vs. "
          f"{richest['CUSTOMER_DAYS+'].mean():,.0f} days as a customer.")
    print("Those figures describe past shopping and tenure. The check measures past campaign "
          "response. Extra sales and future retention would need a follow-up campaign test.")


if __name__ == "__main__":
    main()
