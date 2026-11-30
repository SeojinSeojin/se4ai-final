"""Explain last-campaign nonresponse and frequent browsing with few web orders."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
RESPONSE = "RESPONSE+"
VISITS = "NUMWEBVISITSMONTH+"
WEB_ORDERS = "NUMWEBPURCHASES+"
COMMON_FIELDS = {
    "INCOME": "household income",
    "KIDHOME": "children at home",
    "TEENHOME": "teens at home",
    "AGE": "age",
}
CAMPAIGN_FIELDS = {
    **COMMON_FIELDS,
    "RECENCY": "days since last purchase",
    "CUSTOMER_DAYS+": "days as a customer",
    "prior_acceptances": "earlier campaigns accepted",
}


def load_customers():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")].copy()
    for name in customers:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name])
    prior_flags = [f"ACCEPTEDCMP{number}" for number in range(1, 6)]
    customers["prior_acceptances"] = customers[prior_flags].sum(
        axis=1, min_count=len(prior_flags)
    )
    return customers


def describe_segments(customers, outcome, fields, outcome_label):
    """Learn short rules, then count the outcomes on customers held out of training."""
    features = customers[list(fields)]
    train_x, test_x, train_y, test_y = train_test_split(
        features, outcome, test_size=0.30, stratify=outcome, random_state=42
    )
    imputer = SimpleImputer(strategy="median", keep_empty_features=True)
    train_values = imputer.fit_transform(train_x)
    test_values = imputer.transform(test_x)
    model = DecisionTreeClassifier(
        max_depth=2, min_samples_leaf=0.08, class_weight="balanced", random_state=42
    )
    model.fit(train_values, train_y)
    leaves = model.apply(test_values)
    paths = model.decision_path(test_values)
    names = list(fields)
    print(f"  In the separate check group, {test_y.mean():.1%} {outcome_label} "
          f"({test_y.sum():,}/{len(test_y):,}).")
    segments = []
    for leaf in np.unique(leaves):
        members = leaves == leaf
        rate = test_y.to_numpy()[members].mean()
        example = np.flatnonzero(members)[0]
        conditions = []
        for node in paths[example].indices:
            if node == leaf:
                continue
            feature = model.tree_.feature[node]
            threshold = model.tree_.threshold[node]
            name = names[feature]
            below = test_values[example, feature] <= threshold
            if name == "prior_acceptances" and threshold == 0.5:
                conditions.append("no earlier offers accepted" if below else "an earlier offer accepted")
            elif name == "KIDHOME" and threshold == 0.5:
                conditions.append("no children at home" if below else "children at home")
            else:
                operator = "at most" if below else "above"
                if name != "INCOME":
                    threshold = np.floor(threshold)
                cutoff = f"{threshold:,.2f}".rstrip("0").rstrip(".")
                conditions.append(f"{fields[name]} {operator} {cutoff}")
        description = " and ".join(conditions) or "all customers"
        segments.append((rate, int(members.sum()), description))

    for rate, size, description in sorted(segments, reverse=True):
        print(f"  {rate:5.1%} {outcome_label} among {size:3,} customers with {description}.")
    score = balanced_accuracy_score(test_y, model.predict(test_values))
    print(f"  Giving both outcomes equal weight, the rules got {score:.1%} right "
          "(50% for always guessing the same outcome).")


def main():
    customers = load_customers()
    campaign = customers.loc[customers[RESPONSE].isin([0, 1])]
    ignored = campaign[RESPONSE].eq(0)
    print("1. What do customers who ignored the last campaign have in common?")
    print(f"  {ignored.sum():,} of {len(campaign):,} customers ({ignored.mean():.1%}) "
          "did not accept the last offer.")
    describe_segments(campaign, ignored, CAMPAIGN_FIELDS, "did not accept")
    print("  For a limited mail or phone budget, start a small outreach test in the "
          "groups with higher acceptance rates before scaling up.")

    web = customers.dropna(subset=[VISITS, WEB_ORDERS])
    frequent = web.loc[web[VISITS].ge(7)]
    few_orders = frequent[WEB_ORDERS].le(2)
    print("\n2. Why do some people visit the website often but rarely buy online?")
    print("  Here, frequent means at least 7 visits in a month. Few means 2 or "
          "fewer web orders in the recorded purchase history.")
    print(f"  {few_orders.sum():,} of {len(frequent):,} frequent visitors "
          f"({few_orders.mean():.1%}) had few web orders.")
    describe_segments(frequent, few_orders, COMMON_FIELDS, "had few web orders")
    other_orders = frequent[["NUMSTOREPURCHASES+", "NUMCATALOGPURCHASES+"]].sum(
        axis=1, min_count=2
    )
    print(f"  Frequent visitors with few web orders had a median of "
          f"{other_orders[few_orders].median():g} store and catalog orders combined, "
          f"versus {other_orders[~few_orders].median():g} for other frequent visitors.")
    print("  Visits alone are a weak reason to spend on outreach. These patterns "
          "show who tends to buy less online. The records do not say what they "
          "came to do or where they stopped. The file gives monthly visits "
          "and does not specify a matching window for orders.")


if __name__ == "__main__":
    main()
