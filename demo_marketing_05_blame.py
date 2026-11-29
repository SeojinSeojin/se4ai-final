"""Describe campaign nonresponse and low online purchasing among frequent visitors."""

from math import floor
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
VISITS = "NUMWEBVISITSMONTH+"
WEB_ORDERS = "NUMWEBPURCHASES+"
FREQUENT_VISITS = 7
FEW_WEB_ORDERS = 2

CUSTOMER_PROFILE = {
    "INCOME": "reported income",
    "KIDHOME": "number of young children at home",
    "TEENHOME": "number of teens at home",
    "RECENCY": "days since last purchase",
    "CUSTOMER_DAYS+": "days as a customer",
}
CAMPAIGN_HISTORY = {
    **CUSTOMER_PROFILE,
    "ACCEPTEDCMPOVERALL": "number of earlier campaigns accepted",
    "NUMWEBPURCHASES+": "number of online orders",
    "NUMSTOREPURCHASES+": "number of store purchases",
    "NUMCATALOGPURCHASES+": "number of catalog purchases",
    "MNTTOTAL": "total recorded spend",
}


def leaf_rules(tree, node=0, conditions=()):
    """Yield each leaf and the conditions a customer must meet to reach it."""
    left = tree.children_left[node]
    if left == -1:
        yield node, conditions
        return

    right = tree.children_right[node]
    column = tree.feature[node]
    cutoff = tree.threshold[node]
    yield from leaf_rules(tree, left, (*conditions, (column, True, cutoff)))
    yield from leaf_rules(tree, right, (*conditions, (column, False, cutoff)))


def describe_group(customers, target, labels, outcome):
    # Use explicit uppercase MOOT columns, including useful '+' columns.
    # The outcome and its components never enter the predictors.
    features = customers[list(labels)]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.35, stratify=target, random_state=42
    )

    # Learn fill values and choose the group on training records only.
    imputer = SimpleImputer(strategy="median")
    train = imputer.fit_transform(x_train)
    test = imputer.transform(x_test)
    model = DecisionTreeClassifier(max_depth=2, min_samples_leaf=0.12, random_state=42)
    model.fit(train, y_train)
    train_leaves = model.apply(train)
    rules = dict(leaf_rules(model.tree_))
    best_leaf = max(
        rules,
        key=lambda leaf: (y_train[train_leaves == leaf].mean(), (train_leaves == leaf).sum()),
    )

    if not rules[best_leaf]:
        print("The model found no customer profile to highlight.")
        return

    in_group = model.apply(test) == best_leaf
    group = y_test[in_group]
    others = y_test[~in_group]
    print("The clearest group the model found had:")
    for column, lower, cutoff in rules[best_leaf]:
        name = features.columns[column]
        values = features[name].dropna()
        if (values % 1 == 0).all():
            cutoff = floor(cutoff)
        comparison = "at most" if lower else "more than"
        formatted_cutoff = f"{cutoff:,.2f}".rstrip("0").rstrip(".")
        print(f"  - {labels[name]} {comparison} {formatted_cutoff}")

    if group.empty or others.empty:
        print("There were too few records to check this group on separate customers.")
        return

    print(
        f"On the customers held aside for checking, {group.sum()} of {len(group)} "
        f"({group.mean():.0%}) in this group {outcome}, compared with "
        f"{others.sum()} of {len(others)} ({others.mean():.0%}) outside it."
    )
    if group.mean() <= others.mean():
        print("The higher rate seen during training did not hold up in this check.")
    auc = roc_auc_score(y_test, model.predict_proba(test)[:, 1])
    print(
        f"Across the check group, the model's ability to rank customers scored "
        f"{auc:.2f} (0.50 is chance and 1.00 is perfect)."
    )


def main():
    customers = pd.read_csv(DATA, na_values="?")

    print("1. What do customers who ignored the last campaign have in common?")
    campaign = customers[customers[RESPONSE].isin([0, 1])]
    ignored = campaign[RESPONSE].eq(0)
    print(f"{ignored.sum():,} of {len(ignored):,} customers ({ignored.mean():.0%}) did not respond.")
    describe_group(campaign, ignored, CAMPAIGN_HISTORY, "did not respond")

    print("\n2. Why do some people visit the website a lot but hardly ever buy?")
    frequent = customers.loc[
        customers[VISITS].ge(FREQUENT_VISITS) & customers[WEB_ORDERS].notna()
    ]
    few_orders = frequent[WEB_ORDERS].le(FEW_WEB_ORDERS)
    print(
        f"Among {len(frequent):,} customers with at least {FREQUENT_VISITS} web visits "
        f"in the recorded month, {few_orders.sum():,} ({few_orders.mean():.0%}) had "
        f"{FEW_WEB_ORDERS} or fewer recorded online orders."
    )
    describe_group(frequent, few_orders, CUSTOMER_PROFILE, "had few online orders")

    channel_orders = frequent[["NUMSTOREPURCHASES+", "NUMCATALOGPURCHASES+"]]
    for column, channel in zip(channel_orders, ["in-store", "catalog"]):
        low_average = channel_orders.loc[few_orders, column].mean()
        other_average = channel_orders.loc[~few_orders, column].mean()
        print(
            f"Frequent visitors with few online orders averaged {low_average:.1f} "
            f"{channel} purchases versus {other_average:.1f} for other frequent visitors."
        )

    print(
        "This group also bought less in stores and through the catalog, which points "
        "to lower purchasing overall. The file records monthly visits and separate purchase counts, so it cannot "
        "tell us which visits led to orders or why someone left without buying. "
        "The profiles describe patterns in purchase and response history. They cannot "
        "show whether contacting these customers would change their behavior."
    )


if __name__ == "__main__":
    main()
