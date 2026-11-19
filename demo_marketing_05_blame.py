"""Describe campaign nonresponse and low online purchasing in the marketing CSV."""

from math import floor
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
VISITS = "NUMWEBVISITSMONTH+"
WEB_ORDERS = "NUMWEBPURCHASES+"
STORE_ORDERS = "NUMSTOREPURCHASES+"
CATALOG_ORDERS = "NUMCATALOGPURCHASES+"

CUSTOMER_FEATURES = {
    "INCOME": "recorded income",
    "KIDHOME": "young children at home",
    "TEENHOME": "teenagers at home",
    "AGE": "age in years",
    "CUSTOMER_DAYS+": "days as a customer",
    "RECENCY": "days since the last purchase",
}
CAMPAIGN_FEATURES = {
    **CUSTOMER_FEATURES,
    "MNTTOTAL": "total recorded spending",
    "NUMDEALSPURCHASES+": "purchases made on a deal",
    WEB_ORDERS: "recorded online purchases",
    STORE_ORDERS: "recorded store purchases",
    CATALOG_ORDERS: "recorded catalog purchases",
    VISITS: "website visits in the month",
    "ACCEPTEDCMPOVERALL": "earlier campaigns accepted",
}


def read_customers():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")].copy()
    for name in customers.columns:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name])
    return customers


def describe_segment(customers, outcome, features, outcome_label):
    train, check = train_test_split(
        customers.index, test_size=0.30, stratify=outcome, random_state=42
    )
    inputs = customers[list(features)]
    imputer = SimpleImputer(strategy="median")
    train_inputs = imputer.fit_transform(inputs.loc[train])
    check_inputs = imputer.transform(inputs.loc[check])

    tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=0.12, random_state=42)
    tree.fit(train_inputs, outcome.loc[train])

    # Choose the highest-rate group on training data before examining check results.
    train_leaves = tree.apply(train_inputs)
    rates = outcome.loc[train].groupby(train_leaves).mean()
    leaf = rates.idxmax()
    representative = train_inputs[train_leaves == leaf][:1]
    path = tree.decision_path(representative).indices
    rules = []
    for node in path[:-1]:
        column = tree.tree_.feature[node]
        threshold = tree.tree_.threshold[node]
        feature, label = list(features.items())[column]
        at_most = representative[0, column] <= threshold
        direction = "at most" if at_most else "over"
        if feature == "ACCEPTEDCMPOVERALL" and 0 <= threshold < 1:
            rules.append("no earlier campaigns accepted" if at_most else "some earlier campaigns accepted")
        else:
            cutoff = threshold if feature == "INCOME" else floor(threshold)
            rules.append(f"{label} of {direction} {cutoff:,g}")

    checked = outcome.loc[check]
    in_segment = checked[tree.apply(check_inputs) == leaf]
    if rules and len(in_segment):
        print(f"The clearest pattern the model found was {' and '.join(rules)}.")
        print(
            f"Among customers held aside to check the pattern, "
            f"{in_segment.sum():,} of {len(in_segment):,} ({in_segment.mean():.0%}) "
            f"{outcome_label}, compared with {checked.mean():.0%} overall."
        )
    else:
        print("The model did not identify a customer group it could check separately.")


def main():
    customers = read_customers()

    print("1. What do customers who ignored the last campaign have in common?")
    campaign = customers.dropna(subset=[RESPONSE])
    ignored = campaign[RESPONSE].eq(0)
    print(f"{ignored.sum():,} of {len(ignored):,} customers ({ignored.mean():.0%}) did not respond.")
    describe_segment(campaign, ignored, CAMPAIGN_FEATURES, "did not respond")

    print("\n2. Why do some people visit the website often but rarely buy online?")
    frequent = customers.dropna(subset=[VISITS, WEB_ORDERS])
    frequent = frequent.loc[frequent[VISITS].ge(7)]
    few_orders = frequent[WEB_ORDERS].le(2)
    print(
        f"Of {len(frequent):,} customers with seven or more website visits in the month, "
        f"{few_orders.sum():,} ({few_orders.mean():.0%}) had two or fewer recorded online purchases."
    )
    describe_segment(frequent, few_orders, CUSTOMER_FEATURES, "made two or fewer online purchases")
    for column, channel in [(STORE_ORDERS, "store"), (CATALOG_ORDERS, "catalog")]:
        low = frequent.loc[few_orders, column].mean()
        other = frequent.loc[~few_orders, column].mean()
        print(
            f"Frequent visitors who rarely bought online averaged {low:.1f} {channel} "
            f"purchases, compared with {other:.1f} for other frequent visitors."
        )
    print(
        "On average, these frequent visitors bought less across all three channels. "
        "The records cannot tell us what happened "
        "during individual visits or why someone decided against buying."
    )


if __name__ == "__main__":
    main()
