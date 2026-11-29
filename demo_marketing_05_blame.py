"""Describe who skipped the last offer and who browses without buying online."""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from demo_marketing_02_guess import CAMPAIGN, PROFILE, RESPONSE, SHOPPING


WEB, CATALOG, STORE = SHOPPING
VISITS = "NUMWEBVISITSMONTH+"
LABELS = dict(zip(PROFILE, ["Age", "Income", "Children at home", "Teenagers at home"]))
LABELS.update({
    WEB: "Online purchases",
    CATALOG: "Catalog purchases",
    STORE: "In-store purchases",
    "RECENCY": "Days since last purchase",
    "CUSTOMER_DAYS+": "Days as a customer",
    "MNTTOTAL": "Total spend",
    "ACCEPTEDCMPOVERALL": "Earlier offers accepted",
})


def describe_group(customers, target, features, group, comparison):
    """Rank clues on held-out rows and show the observed differences."""
    train, check = train_test_split(
        customers, test_size=0.25, random_state=42, stratify=target
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(min_samples_leaf=10, random_state=42),
    )
    model.fit(train[features], target.loc[train.index])
    outcomes = target.loc[check.index]
    scores = model.predict_proba(check[features])[:, 1]
    precision = average_precision_score(outcomes, scores)
    importance = permutation_importance(
        model, check[features], outcomes, scoring="average_precision",
        n_repeats=10, random_state=42,
    )

    print(f"{target.sum():,} of {len(customers):,} customers {group}.")
    print(f"On customers held out for checking, ranking quality was {precision:.1%} "
          f"(average precision, with {outcomes.mean():.1%} as the chance baseline).")
    clues = pd.Series(importance.importances_mean, index=features).nlargest(3)
    for feature, gain in clues.items():
        if gain <= 0:
            continue
        values = customers[feature]
        print(f"  {LABELS[feature]} averaged {values[target].mean():,.1f} among "
              f"customers who {group} and {values[~target].mean():,.1f} among those "
              f"who {comparison}.")


def main():
    path = Path(__file__).with_name("data") / "Marketing_Analytics.csv"
    customers = pd.read_csv(path, na_values="?")

    print("1. What did customers who ignored the last campaign have in common?")
    campaign = customers.dropna(subset=[RESPONSE])
    describe_group(campaign, campaign[RESPONSE].eq(0), CAMPAIGN,
                   "skipped the offer", "accepted it")

    print("\n2. Why do some frequent website visitors buy so little online?")
    observed = customers.dropna(subset=[VISITS, WEB])
    frequent = observed.loc[observed[VISITS].ge(observed[VISITS].quantile(0.75))]
    low = frequent[WEB].le(frequent[WEB].quantile(0.25))
    print(f"Frequent means at least {frequent[VISITS].min():g} website visits per "
          f"month. Low buying means at most {frequent.loc[low, WEB].max():g} "
          "recorded online purchases. These are the upper visit and lower purchase "
          "quartiles, including ties.")
    describe_group(frequent, low, PROFILE + [CATALOG, STORE, "RECENCY", "CUSTOMER_DAYS+"],
                   "bought little online", "bought more online")
    print("The low online buyers also bought less in stores and by catalog. "
          "That points to lighter shopping across channels.")
    print("The file records visits and purchases. Customer interviews or website "
          "checkout data would help explain what kept visitors from buying.")


if __name__ == "__main__":
    main()
