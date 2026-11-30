"""Describe what distinguishes campaign nonresponders and frequent low buyers."""

from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from demo_marketing_01_remember import CHANNELS, load_customers
from demo_marketing_04_flow import RESPONSE, fit_coupon_rule

VISITS = "NUMWEBVISITSMONTH+"
PROFILE = {
    "INCOME": "Recorded income",
    "AGE": "Age in years",
    "KIDHOME": "Children at home (average count)",
    "TEENHOME": "Teenagers at home (average count)",
    "CUSTOMER_DAYS+": "Days as a customer",
    "RECENCY": "Days since the last purchase",
    "earlier_accepts": "Earlier campaigns accepted (out of five)",
}


def describe(customers, outcome, measures, comparison):
    train, test = train_test_split(
        customers, test_size=0.25, random_state=42, stratify=customers[outcome]
    )
    model, _ = fit_coupon_rule(train.rename(columns={outcome: RESPONSE}), list(measures))
    importance = permutation_importance(
        model, test[list(measures)], test[outcome], scoring="roc_auc",
        n_repeats=15, random_state=42,
    )
    groups = customers.groupby(outcome)
    means = groups[list(measures)].mean()
    count = groups.size()
    print(f"   Comparing {count[0]:,} vs {count[1]:,} customers ({comparison}).")
    print("   The most useful clues for telling the groups apart on held-out records "
          "are below. Each line gives the average for the first group, then the second.")
    for i in importance.importances_mean.argsort()[::-1][:3]:
        if importance.importances_mean[i] > 0:
            field = list(measures)[i]
            print(f"   {measures[field]}: {means.loc[0, field]:,.2f} vs "
                  f"{means.loc[1, field]:,.2f}.")


def main():
    customers = load_customers().drop(columns=["csv_line"])
    earlier = [name for name in customers
               if name.startswith("ACCEPTEDCMP") and name[-1].isdigit()]
    customers["earlier_accepts"] = customers[earlier].sum(axis=1, min_count=len(earlier))
    customers["purchases"] = customers[CHANNELS].sum(axis=1, min_count=len(CHANNELS))

    print("1. What do customers who ignored the last campaign have in common?")
    campaign = customers.dropna(subset=[RESPONSE])
    describe(campaign, RESPONSE, {
        **PROFILE, "purchases": "Recorded purchases across online, catalog and store",
        "MNTTOTAL": "Total recorded spending",
    }, "no recorded response vs responded")

    print("\n2. Why do some people visit the website a lot but hardly ever buy?")
    known = customers.dropna(subset=[VISITS, "purchases"])
    frequent_cutoff = known[VISITS].quantile(0.75)
    low_cutoff = known["purchases"].quantile(0.25)
    frequent = known.loc[known[VISITS].ge(frequent_cutoff)].drop(columns=[RESPONSE])
    frequent = frequent.assign(more_purchases=frequent["purchases"].gt(low_cutoff).astype(int))
    print(f"   Frequent visitors had at least {frequent_cutoff:g} website visits in a month. "
          f"Low buyers had {low_cutoff:g} or fewer recorded purchases across online, "
          "catalog and store. These cutoffs use the top and bottom quarters of the "
          "customer file, respectively, and include ties.")
    describe(frequent, "more_purchases", PROFILE,
             "low buyers vs other frequent visitors")
    online = frequent.groupby("more_purchases")[CHANNELS[0]].mean()
    print(f"   The two groups averaged {online[0]:.1f} vs {online[1]:.1f} online purchases.")
    print("   The purchase counts and monthly visits may cover different periods. "
          "The records show shopping patterns, but they cannot tell us why someone "
          "browsed or what stopped them from buying.")


if __name__ == "__main__":
    main()
