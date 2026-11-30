"""Explain two patterns in Sam's recorded customer behavior."""
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from demo_marketing_01_remember import CHANNELS, DATA, RESPONSE, TENURE
from demo_marketing_02_guess import SIGNUP_FIELDS

VISITS = "NUMWEBVISITSMONTH+"
WEB, CATALOG, STORE = CHANNELS
PAST_CAMPAIGNS = [f"ACCEPTEDCMP{i}" for i in range(1, 6)]
LABELS = dict(zip(
    SIGNUP_FIELDS + [TENURE, "RECENCY", "MNTTOTAL", *CHANNELS],
    ["Age", "Income", "Children at home", "Teenagers at home", "Days as a customer",
     "Days since last purchase", "Recorded spending", "Online purchases",
     "Catalog purchases", "Store purchases"],
))
LABELS["prior_offer"] = "Accepted at least one earlier campaign"


def print_profile(customers, group, features):
    """Find which traits help distinguish the two groups in held-out records."""
    train, test, train_group, test_group = train_test_split(
        customers, group, test_size=0.30, random_state=42, stratify=group
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        DecisionTreeClassifier(max_depth=3, min_samples_leaf=25, random_state=42),
    )
    model.fit(train[features], train_group)
    result = permutation_importance(
        model, test[features], test_group, scoring="roc_auc", n_repeats=20, random_state=42
    )
    print("  Traits that most helped distinguish the groups on held-out records.")
    print("  Averages for the first group vs. the comparison group:")
    importance = pd.Series(result.importances_mean, index=features)
    for field in importance[importance.gt(0)].nlargest(3).index:
        first, second = customers.loc[group, field].mean(), customers.loc[~group, field].mean()
        fmt = ".1%" if field == "prior_offer" else ",.1f"
        print(f"    {LABELS[field]} — {first:{fmt}} vs. {second:{fmt}}.")


def main():
    customers = pd.read_csv(DATA, na_values="?").drop_duplicates()
    customers["prior_offer"] = customers[PAST_CAMPAIGNS].max(axis=1, skipna=False)
    campaign = customers.loc[customers[RESPONSE].isin([0, 1])]
    ignored = campaign[RESPONSE].eq(0)
    print("What do customers who ignored our last campaign have in common?")
    print(f"  {ignored.sum():,} of {len(campaign):,} customers with a recorded outcome "
          "didn't respond. We compared them with the customers who did.")
    print_profile(campaign, ignored, SIGNUP_FIELDS + [
        TENURE, "RECENCY", "MNTTOTAL", *CHANNELS, "prior_offer"
    ])

    web = customers.dropna(subset=[VISITS, WEB])
    cutoff = web[VISITS].quantile(0.75)
    frequent = web.loc[web[VISITS].ge(cutoff)]
    few_orders = frequent[WEB].le(2)
    print("\nWhy do some people visit the website a lot but hardly ever buy?")
    print(f"  Frequent visitors made at least {cutoff:g} visits in the recorded month "
          "(the upper quarter cutoff, including ties).")
    print(f"  Of those {len(frequent):,} visitors, {few_orders.sum():,} "
          f"({few_orders.mean():.0%}) had at most two recorded online purchases. "
          "We compared them with frequent visitors who bought online more often.")
    print_profile(frequent, few_orders, SIGNUP_FIELDS + [TENURE, "RECENCY", CATALOG, STORE])
    offline = frequent[[CATALOG, STORE]].sum(axis=1, min_count=2)
    print("  These visitors also bought less by catalog and in stores. They averaged "
          f"{offline[few_orders].mean():.1f} purchases across those two channels combined, "
          f"compared with {offline[~few_orders].mean():.1f} for other frequent visitors.")
    print("  Visits cover one month and the purchase window is unspecified, so we can't "
          "calculate a conversion rate from these counts. The records show shopping "
          "patterns. They don't tell us what made someone leave without buying.")


if __name__ == "__main__":
    main()
