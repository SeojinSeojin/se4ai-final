"""Describe campaign nonresponse and low online purchasing with shallow trees."""

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
VISITS = "NUMWEBVISITSMONTH+"
WEB_ORDERS = "NUMWEBPURCHASES+"
FREQUENT_VISITS = 7
FEW_ORDERS = 1

SHOPPING_FEATURES = {
    "RECENCY": "days since last purchase",
    "CUSTOMER_DAYS+": "days as a customer",
    "KIDHOME": "young children at home",
    "TEENHOME": "teenagers at home",
    "NUMDEALSPURCHASES+": "purchases made with a deal",
    "NUMSTOREPURCHASES+": "in-store purchases",
    "NUMCATALOGPURCHASES+": "catalog purchases",
}
CAMPAIGN_FEATURES = {
    **SHOPPING_FEATURES,
    "ACCEPTEDCMPOVERALL": "earlier campaign acceptances",
    WEB_ORDERS: "online purchases",
    VISITS: "monthly website visits",
}


def load_customers():
    data = pd.read_csv(DATA, na_values="?")
    data = data.loc[:, ~data.columns.str.endswith("X")]
    for name in data.columns:
        if name[0].isupper():
            data[name] = pd.to_numeric(data[name], errors="raise")
    return data


def learned_segment(customers, outcome, features, outcome_label):
    """Pick a readable segment on training data and measure it on unseen rows."""
    train_x, test_x, train_y, test_y = train_test_split(
        customers[list(features)], outcome, test_size=0.30,
        random_state=42, stratify=outcome,
    )
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    train_values = imputer.fit_transform(train_x)
    test_values = imputer.transform(test_x)
    model = DecisionTreeClassifier(max_depth=2, min_samples_leaf=0.10, random_state=42)
    model.fit(train_values, train_y)

    train_leaves = model.apply(train_values)
    rates = train_y.groupby(train_leaves).mean()
    leaf = rates.idxmax()
    test_in_segment = model.apply(test_values) == leaf
    tree = model.tree_
    if tree.node_count == 1:
        print("The model found no clear subgroup.")
        return

    path_nodes = set(model.decision_path(train_values[train_leaves == leaf][:1]).indices)
    conditions = []
    node = 0
    feature_names = list(features.values())
    while node != leaf:
        left = tree.children_left[node]
        goes_left = left in path_nodes
        cutoff = int(tree.threshold[node])
        name = feature_names[tree.feature[node]]
        if goes_left and cutoff == 0:
            condition = f"no {name}"
        elif goes_left:
            condition = f"{name} of {cutoff:,} or fewer"
        else:
            condition = f"{name} of {cutoff + 1:,} or more"
        conditions.append(condition)
        node = left if goes_left else tree.children_right[node]

    segment = test_y[test_in_segment]
    rest = test_y[~test_in_segment]
    print(f"Group the model flagged: {' and '.join(conditions)}.")
    if segment.empty or rest.empty:
        print("The held-out sample had too few customers to compare both groups.")
        return

    print(
        f"In the held-out sample, {segment.mean():.0%} {outcome_label} "
        f"in this group ({segment.sum()} of {len(segment)}), compared with "
        f"{rest.mean():.0%} among the other customers ({rest.sum()} of {len(rest)})."
    )


def main():
    data = load_customers()
    campaign = data.loc[data[RESPONSE].isin([0, 1])]
    ignored = campaign[RESPONSE].eq(0)

    print("1. What do customers who ignored the last campaign have in common?")
    print(f"{ignored.sum():,} of {len(campaign):,} customers ({ignored.mean():.0%}) did not respond.")
    learned_segment(campaign, ignored, CAMPAIGN_FEATURES, "did not respond")

    print("\n2. Why do some people visit the website a lot but hardly ever buy?")
    frequent = data.loc[data[VISITS].ge(FREQUENT_VISITS) & data[WEB_ORDERS].notna()]
    buys_little = frequent[WEB_ORDERS].le(FEW_ORDERS)
    print(
        f"Of {len(frequent):,} customers with at least {FREQUENT_VISITS} website visits "
        f"in a month, {buys_little.sum():,} ({buys_little.mean():.0%}) had "
        f"{FEW_ORDERS} or fewer recorded online purchases."
    )
    learned_segment(frequent, buys_little, SHOPPING_FEATURES, "had few online purchases")

    print("Typical purchases (median) for frequent visitors:")
    for name in ("NUMSTOREPURCHASES+", "NUMCATALOGPURCHASES+"):
        low = frequent.loc[buys_little, name].median()
        other = frequent.loc[~buys_little, name].median()
        print(f"  {SHOPPING_FEATURES[name].capitalize()}: {low:g} for low online buyers, {other:g} for the rest.")
    print(
        "Frequent visitors who rarely bought online also tended to buy less in stores "
        "and through the catalog. Their website visits alone are a weak sign of buying intent."
    )
    print(
        "These are shopping patterns. Visit counts and purchase counts may cover "
        "different periods, and the data cannot tell us what visitors came to do "
        "or what stopped them from buying."
    )


if __name__ == "__main__":
    main()
