"""Find customer profiles for campaign nonresponse and low purchase counts."""

from math import floor
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
VISITS = "NUMWEBVISITSMONTH+"
CHANNELS = {
    "NUMWEBPURCHASES+": "online",
    "NUMCATALOGPURCHASES+": "by catalog",
    "NUMSTOREPURCHASES+": "in store",
}
FREQUENT = 7
FEW_PURCHASES = 4
HOUSEHOLD = {
    "INCOME": "recorded income",
    "KIDHOME": "children at home",
    "TEENHOME": "teenagers at home",
    "AGE": "customer age",
    "CUSTOMER_DAYS+": "days as a customer",
}
CAMPAIGN = {
    **HOUSEHOLD,
    "RECENCY": "days since last purchase",
    "ACCEPTEDCMPOVERALL": "earlier campaign offers accepted",
    "MNTTOTAL": "recorded total spending",
    VISITS: "monthly website visits",
}


def read_data():
    customers = pd.read_csv(DATA, na_values="?")
    customers.columns = customers.columns.str.strip()
    customers = customers.loc[:, ~customers.columns.str.endswith("X")].copy()
    for name in customers.columns:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name], errors="raise")
    return customers


def describe_profiles(features, outcome, labels, outcome_text):
    """Find groups on training data and measure their rates on held-out rows."""
    train, test, y_train, y_test = train_test_split(
        features, outcome, test_size=0.3, random_state=42, stratify=outcome
    )
    model = DecisionTreeClassifier(max_depth=2, min_samples_leaf=0.10, random_state=42)
    model.fit(train, y_train)
    train_leaves = model.apply(train)
    test_leaves = model.apply(test)
    tree = model.tree_

    def leaf_rules(node=0, conditions=()):
        if tree.children_left[node] == tree.children_right[node]:
            yield node, conditions
            return
        column = features.columns[tree.feature[node]]
        label = labels[column]
        threshold = tree.threshold[node]
        if pd.api.types.is_integer_dtype(features[column]):
            threshold = floor(threshold)
        cutoff = f"{threshold:,.6f}".rstrip("0").rstrip(".")
        left = (*conditions, f"{label} at or below {cutoff}")
        right = (*conditions, f"{label} above {cutoff}")
        yield from leaf_rules(tree.children_left[node], left)
        yield from leaf_rules(tree.children_right[node], right)

    groups = sorted(
        leaf_rules(),
        key=lambda group: y_train[train_leaves == group[0]].mean(),
        reverse=True,
    )
    print(f"  In the {len(test):,} customers set aside for checking, "
          f"{y_test.mean():.1%} {outcome_text} overall.")
    found = False
    for node, conditions in groups:
        if not conditions or y_train[train_leaves == node].mean() <= y_train.mean():
            continue
        observed = y_test[test_leaves == node]
        if len(observed) < 20 or observed.mean() <= y_test.mean():
            continue
        found = True
        print(f"  Among customers with {' and '.join(conditions)}, "
              f"{observed.sum():,} of {len(observed):,} ({observed.mean():.1%}) {outcome_text}.")
    if not found:
        print("  The model found no higher-rate group that held up in the check.")


def complete_profiles(cohort, features):
    complete = cohort.dropna(subset=list(features))
    if len(complete) != len(cohort):
        print(f"  Profiles use {len(complete):,} of {len(cohort):,} customers "
              "with all the required customer details.")
    return complete


def main():
    customers = read_data()

    print("1. What do customers who ignored the last campaign have in common?")
    campaign = customers[customers[RESPONSE].isin([0, 1])]
    ignored = campaign[RESPONSE].eq(0)
    print(f"  {ignored.sum():,} of {len(campaign):,} customers with a recorded response "
          f"flag ({ignored.mean():.1%}) did not accept the last offer.")
    profiles = complete_profiles(campaign, CAMPAIGN)
    describe_profiles(
        profiles[list(CAMPAIGN)], profiles[RESPONSE].eq(0), CAMPAIGN, "did not accept"
    )
    print("  Use these groups to plan a small outreach test. The records do not show "
          "whether a customer saw the offer or whether a different contact would work.")

    print("\n2. Why do some customers visit the website often but rarely buy?")
    frequent = customers.loc[customers[VISITS].ge(FREQUENT)].dropna(subset=list(CHANNELS))
    purchases = frequent[list(CHANNELS)].sum(axis=1)
    low = purchases.le(FEW_PURCHASES)
    print(f"  Among {len(frequent):,} customers with at least {FREQUENT} website visits "
          f"per month and recorded purchase counts, {low.sum():,} ({low.mean():.1%}) "
          f"made at most {FEW_PURCHASES} purchases across web, catalog and stores combined.")
    for group, description in [(low, "Low-purchase customers"), (~low, "Other frequent visitors")]:
        averages = frequent.loc[group, list(CHANNELS)].mean()
        breakdown = ", ".join(f"{averages[column]:.1f} {label}" for column, label in CHANNELS.items())
        print(f"  {description} averaged {breakdown}.")
    web_features = {**HOUSEHOLD, VISITS: "monthly website visits"}
    profiles = complete_profiles(frequent, web_features)
    describe_profiles(
        profiles[list(web_features)], low.loc[profiles.index], web_features, "bought rarely"
    )
    print("  The records show who tends to buy less. They do not capture what people "
          "did during a visit or why they left without buying.")


if __name__ == "__main__":
    main()
