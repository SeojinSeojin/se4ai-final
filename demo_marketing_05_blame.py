"""Describe campaign nonacceptance and light shopping among frequent web visitors."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from demo_marketing_01_remember import CHANNELS, DATA, RESPONSE, SPEND, TENURE

VISITS = "NUMWEBVISITSMONTH+"
PROFILE = {
    "INCOME": "Reported income",
    "KIDHOME": "Children at home",
    "TEENHOME": "Teenagers at home",
    TENURE: "Days as a customer",
    "RECENCY": "Days since last purchase",
    "Prior offers accepted": "Earlier campaigns accepted",
}


def describe(customers, target, labels, groups):
    """Use held-out records to find and describe useful predictors."""
    features = customers[list(labels)]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.30, random_state=42, stratify=target
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(max_depth=5, min_samples_leaf=12, random_state=42),
    )
    model.fit(x_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(x_test)[:, 1])
    importance = permutation_importance(
        model, x_test, y_test, scoring="roc_auc", n_repeats=8, random_state=42
    )
    ranked = pd.Series(importance.importances_mean, index=features.columns)
    if auc <= 0.5 or not ranked.gt(0).any():
        print("  The model found no useful patterns in the records set aside for checking.")
        return
    print(f"  The model ranked a randomly chosen {groups[0]} above a randomly chosen "
          f"{groups[1]} about {auc:.0%} of the time in the records set aside for checking.")
    print(f"  Top clues, with averages for {groups[0]} vs. {groups[1]}:")
    for column in ranked[ranked.gt(0)].nlargest(3).index:
        focal = x_test.loc[y_test, column].mean()
        other = x_test.loc[~y_test, column].mean()
        print(f"    {labels[column]}: {focal:,.1f} vs. {other:,.1f}")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    previous = [
        col for col in customers if col.startswith("ACCEPTEDCMP") and col[-1].isdigit()
    ]
    customers["Prior offers accepted"] = customers[previous].sum(
        axis=1, min_count=len(previous)
    )

    print("What do customers who ignored the last campaign have in common?")
    campaign = customers.loc[customers[RESPONSE].isin([0, 1])]
    ignored = campaign[RESPONSE].eq(0)
    print(f"  {ignored.sum():,} of {len(campaign):,} customers ({ignored.mean():.1%}) "
          "had no recorded acceptance.")
    describe(campaign, ignored, {**PROFILE, SPEND: "Total spending"},
             ("non-accepter", "customer who accepted"))

    print("\nWhy do some people visit the website a lot but hardly ever buy?")
    shopping = customers.dropna(subset=[VISITS, *CHANNELS])
    purchases = shopping[CHANNELS].sum(axis=1)
    frequent_cutoff = shopping[VISITS].quantile(0.75, interpolation="higher")
    low_cutoff = purchases.quantile(0.25, interpolation="lower")
    frequent = shopping.loc[shopping[VISITS].ge(frequent_cutoff)]
    light = purchases.loc[frequent.index].le(low_cutoff)
    print(f"  Among {len(frequent):,} customers with at least {frequent_cutoff:g} "
          f"website visits in a month, {light.sum():,} made {low_cutoff:g} or fewer "
          "recorded purchases across the website, catalog and stores.")
    print("  These cutoffs come from the top quarter for visits and bottom quarter "
          "for purchases across all customers with complete counts, including ties.")
    print("  Average purchases for light shoppers vs. other frequent visitors:")
    for column, label in zip(CHANNELS, ["Online", "Catalog", "In store"]):
        print(f"    {label}: {frequent.loc[light, column].mean():.1f} vs. "
              f"{frequent.loc[~light, column].mean():.1f}")
    describe(frequent, light, PROFILE, ("light shopper", "other frequent visitor"))
    print("  These patterns describe who browses often and buys little. "
          "The records cannot show what stopped someone from buying.")


if __name__ == "__main__":
    main()
