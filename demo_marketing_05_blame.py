"""Explain two customer behavior patterns using held-out customer records."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from demo_marketing_01_remember import CATALOG, DATA, RESPONSE, STORE, TENURE, WEB


VISITS = "NUMWEBVISITSMONTH+"
EARLIER = [f"ACCEPTEDCMP{i}" for i in range(1, 6)]
PROFILE = {
    "RECENCY": "Days since last purchase",
    TENURE: "Days as a customer",
    "INCOME": "Income",
    "AGE": "Age",
    "KIDHOME": "Young children at home",
    "TEENHOME": "Teenagers at home",
}
CHANNEL_LABELS = {
    CATALOG: "Catalog purchases",
    STORE: "In-store purchases",
}


def explain(customers, target, fields, group, comparison):
    train, test = train_test_split(
        customers, test_size=0.25, random_state=42, stratify=customers[target]
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"), RandomForestClassifier(random_state=42)
    )
    columns = list(fields)
    model.fit(train[columns], train[target])
    scores = model.predict_proba(test[columns])[:, 1]
    auc = roc_auc_score(test[target], scores)
    importance = permutation_importance(
        model, test[columns], test[target], scoring="roc_auc", n_repeats=8,
        random_state=42,
    )
    first = test.loc[test[target].eq(1)]
    second = test.loc[test[target].eq(0)]
    print(f"  The model ranked a customer from the first group above one from the "
          f"comparison group {auc:.0%} of the time on held-out records (ties count half).")
    print(f"  Biggest clues from the held-out comparison. {group} ({len(first):,}) "
          f"compared with {comparison} ({len(second):,}).")
    ranked = sorted(zip(importance.importances_mean, columns), reverse=True)
    for column in [name for gain, name in ranked if gain > 0][:3]:
        print(f"  {fields[column]} averaged {first[column].mean():,.1f} "
              f"versus {second[column].mean():,.1f}.")


def main():
    customers = pd.read_csv(DATA, na_values="?")

    print("What do customers who ignored the last campaign have in common?")
    campaign = customers.loc[customers[RESPONSE].isin([0, 1])].copy()
    campaign["Ignored"] = campaign[RESPONSE].eq(0).astype(int)
    campaign["Earlier offers"] = campaign[EARLIER].sum(axis=1, min_count=len(EARLIER))
    print(f"  {campaign['Ignored'].mean():.0%} had no recorded acceptance.")
    explain(
        campaign, "Ignored",
        {**PROFILE, **CHANNEL_LABELS, WEB: "Online purchases",
         "MNTWINES": "Recorded wine spend", "Earlier offers": "Earlier offers accepted"},
        "No recorded acceptance", "Accepted the offer",
    )

    print("\nWhy do some people visit the website a lot but hardly ever buy online?")
    shoppers = customers.dropna(subset=[VISITS, WEB])
    frequent = shoppers[VISITS].quantile(0.75)
    few = shoppers[WEB].quantile(0.25)
    visitors = shoppers.loc[shoppers[VISITS].ge(frequent)].copy()
    visitors["Few online purchases"] = visitors[WEB].le(few).astype(int)
    print(f"  Frequent visitors had at least {frequent:g} visits in the recorded month. "
          f"Light online buyers had {few:g} or fewer recorded online purchases.")
    print(f"  {visitors['Few online purchases'].mean():.0%} of frequent visitors met "
          "that light-buying definition.")
    explain(
        visitors, "Few online purchases", {**PROFILE, **CHANNEL_LABELS},
        "Light online buyers", "Frequent visitors who bought more online",
    )
    print("  These records show shopping patterns. They contain no browsing motives "
          "or visit-to-order history to explain why someone left without buying.")


if __name__ == "__main__":
    main()
