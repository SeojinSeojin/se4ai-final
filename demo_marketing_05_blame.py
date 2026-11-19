"""Find customer profiles associated with two marketing outcomes."""

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "Marketing_Analytics.csv"
PURCHASES = ["NUMWEBPURCHASES+", "NUMCATALOGPURCHASES+", "NUMSTOREPURCHASES+"]
EARLIER_CAMPAIGNS = [f"ACCEPTEDCMP{i}" for i in range(1, 6)]
PROFILE = {
    "INCOME": "reported income",
    "KIDHOME": "number of children at home",
    "TEENHOME": "number of teenagers at home",
    "AGE": "age in years",
    "CUSTOMER_DAYS+": "days as a customer",
}


def describe_split(customers, outcome, features, event):
    """Choose one easy-to-read rule and measure both groups on held-out rows."""
    x_train, x_check, y_train, y_check = train_test_split(
        customers[list(features)], outcome, test_size=0.30,
        random_state=42, stratify=outcome,
    )
    imputer = SimpleImputer(strategy="median")
    tree = DecisionTreeClassifier(max_depth=1, min_samples_leaf=0.10, random_state=42)
    tree.fit(imputer.fit_transform(x_train), y_train)
    print(f"  In the check sample, {y_check.sum():,} of {len(y_check):,} customers "
          f"{event} ({y_check.mean():.1%}).")

    if tree.tree_.node_count == 1:
        print("  The model found no split large enough to report.")
        return

    column = x_train.columns[tree.tree_.feature[0]]
    threshold = tree.tree_.threshold[0]
    leaves = tree.apply(imputer.transform(x_check))
    groups = []
    for node, comparison in ((tree.tree_.children_left[0], "at most"),
                             (tree.tree_.children_right[0], "more than")):
        group = y_check[leaves == node]
        if not group.empty:
            groups.append((group.mean(), comparison, group))

    for rate, comparison, group in sorted(groups, key=lambda item: item[0], reverse=True):
        if column == "Earlier acceptances" and threshold == 0.5:
            profile = ("Among customers who accepted no earlier campaigns"
                       if comparison == "at most"
                       else "Among customers who accepted at least one earlier campaign")
        else:
            profile = f"Among customers with {features[column]} of {comparison} {threshold:,.6g}"
        print(f"  {profile}, "
              f"{group.sum():,} of {len(group):,} {event} ({rate:.1%}).")
    if len(groups) == 2:
        gap = 100 * (max(rate for rate, _, _ in groups) - min(rate for rate, _, _ in groups))
        print(f"  The groups differed by {gap:.1f} percentage points.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    for column in customers:
        if column[0].isupper():
            customers[column] = pd.to_numeric(customers[column], errors="raise")

    campaign = customers.loc[customers["RESPONSE+"].isin([0, 1])].copy()
    campaign["Earlier acceptances"] = campaign[EARLIER_CAMPAIGNS].sum(
        axis=1, min_count=len(EARLIER_CAMPAIGNS)
    )
    ignored = campaign["RESPONSE+"].eq(0)
    print("What do customers who ignored the last campaign have in common?")
    print(f"  {ignored.sum():,} of {len(campaign):,} customers did not respond "
          f"({ignored.mean():.1%}).")
    describe_split(campaign, ignored, {
        **PROFILE,
        "RECENCY": "days since the most recent purchase",
        "Earlier acceptances": "number of earlier campaigns accepted",
    }, "did not respond")

    purchase_totals = customers[PURCHASES].sum(axis=1, min_count=len(PURCHASES))
    frequent = customers["NUMWEBVISITSMONTH+"].ge(7) & purchase_totals.notna()
    bought_little = purchase_totals[frequent].le(5)
    print("\nWhy do some frequent website visitors hardly ever buy?")
    print("  Frequent means at least 7 website visits in a month. Low purchase activity")
    print("  means 5 or fewer recorded purchases across web, catalog and stores.")
    print(f"  {bought_little.sum():,} of {frequent.sum():,} frequent visitors with complete "
          f"purchase counts met that definition ({bought_little.mean():.1%}).")
    describe_split(customers.loc[frequent], bought_little, PROFILE,
                   "made 5 or fewer purchases")
    print("  The CSV shows which customers buy less. It has no session or checkout")
    print("  details that would tell us what kept them from buying.")
    print("\nEach rule was chosen using 70% of eligible customers and checked on the")
    print("remaining 30%. The differences describe associations in this dataset.")


if __name__ == "__main__":
    main()
