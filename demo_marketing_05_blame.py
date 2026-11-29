"""Describe two customer groups using shallow decision trees and held-out checks."""

from math import floor
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


PURCHASES = ["NUMWEBPURCHASES", "NUMCATALOGPURCHASES", "NUMSTOREPURCHASES"]
PAST_CAMPAIGNS = [f"ACCEPTEDCMP{i}" for i in range(1, 6)]
PROFILE = {
    "INCOME": "reported income",
    "KIDHOME": "number of children at home",
    "TEENHOME": "number of teens at home",
    "RECENCY": "days since last purchase",
    "CUSTOMER_DAYS": "days as a customer",
}
CAMPAIGN_PROFILE = {
    **PROFILE,
    "PAST_ACCEPTANCES": "number of earlier campaigns accepted",
    "MNTTOTAL": "total recorded product spending",
    "NUMWEBVISITSMONTH": "monthly website visits",
}


def load_customers():
    path = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
    customers = pd.read_csv(path, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")].copy()
    customers.columns = customers.columns.str.rstrip("+-")
    for name in customers.columns:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name], errors="raise")
    customers["PAST_ACCEPTANCES"] = customers[PAST_CAMPAIGNS].sum(
        axis=1, min_count=len(PAST_CAMPAIGNS)
    )
    return customers


def describe_pattern(customers, outcome, profile, event):
    """Choose the highest-rate leaf on training data and report its test rate."""
    train, test, y_train, y_test = train_test_split(
        customers[list(profile)], outcome, test_size=0.30, random_state=42,
        stratify=outcome,
    )
    imputer = SimpleImputer(strategy="median")
    train_values = imputer.fit_transform(train)
    test_values = imputer.transform(test)
    tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=0.10, random_state=42)
    tree.fit(train_values, y_train)

    train_leaves = tree.apply(train_values)
    rates = y_train.groupby(train_leaves).mean()
    leaf = rates.idxmax()
    node = 0
    bounds = {}
    path = tree.decision_path(train_values[train_leaves == leaf][:1]).indices
    while node != leaf:
        feature = train.columns[tree.tree_.feature[node]]
        threshold = tree.tree_.threshold[node]
        left = tree.tree_.children_left[node]
        goes_left = left in path
        bounds[feature, goes_left] = threshold
        node = left if goes_left else tree.tree_.children_right[node]

    conditions = []
    for (feature, at_most), threshold in bounds.items():
        if feature == "PAST_ACCEPTANCES" and at_most and 0 <= threshold < 1:
            conditions.append("no earlier campaign acceptances")
            continue
        if feature in {"CUSTOMER_DAYS", "RECENCY", "KIDHOME", "TEENHOME"}:
            threshold = floor(threshold)
        direction = "at most" if at_most else "above"
        conditions.append(f"{profile[feature]} {direction} {threshold:,.6g}")

    matches = tree.apply(test_values) == leaf
    if not conditions or not matches.any() or matches.all():
        print("  No customer profile could be checked on the reserved records.")
        return
    group, others = y_test[matches], y_test[~matches]
    print(f"  Profile: {' and '.join(conditions)}.")
    print(
        f"  In records set aside to check the pattern, "
        f"{group.sum()}/{len(group)} ({group.mean():.0%}) {event} in this group, "
        f"compared with {others.sum()}/{len(others)} ({others.mean():.0%}) "
        "among the other customers in the comparison."
    )
    if group.mean() <= others.mean():
        print("  The pattern did not hold up in the reserved records.")


def main():
    customers = load_customers()

    print("1. What do customers who ignored the last campaign have in common?")
    campaign = customers.dropna(subset=["RESPONSE"])
    ignored = campaign["RESPONSE"].eq(0)
    print(f"  {ignored.sum():,} of {len(campaign):,} customers ({ignored.mean():.0%}) did not respond.")
    describe_pattern(campaign, ignored, CAMPAIGN_PROFILE, "did not respond")

    print("\n2. Why do some frequent website visitors hardly ever buy?")
    shopping = customers.dropna(subset=["NUMWEBVISITSMONTH", *PURCHASES])
    visits = shopping["NUMWEBVISITSMONTH"]
    low_purchases = shopping[PURCHASES].sum(axis=1).le(6)
    frequent = visits.ge(7)
    print("  Here, frequent means 7 or more monthly visits. Few purchases means")
    print("  6 or fewer recorded orders across the website, catalog and stores.")
    print(
        f"  {low_purchases[frequent].sum():,}/{frequent.sum():,} frequent visitors "
        f"({low_purchases[frequent].mean():.0%}) bought this little, compared with "
        f"{low_purchases[~frequent].sum():,}/{(~frequent).sum():,} other visitors "
        f"({low_purchases[~frequent].mean():.0%})."
    )
    describe_pattern(
        shopping[frequent], low_purchases[frequent], PROFILE, "made few purchases"
    )
    print("  These records show who buys less. They do not record why someone browsed")
    print("  or connect individual visits to orders, so they cannot establish a cause.")


if __name__ == "__main__":
    main()
