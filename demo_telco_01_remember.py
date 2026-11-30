"""Summarize observed churn and describe customers who stayed."""

from pathlib import Path

import pandas as pd
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"


def label(value):
    """Format a category from the CSV for display."""
    return str(value).replace("_", " ")


def churn_groups(customers, churned):
    # Keep each group large enough to be useful for a limited-budget campaign.
    features = pd.DataFrame(index=customers.index)
    descriptions = {}
    for column, name in {
        "contract": "contract",
        "internetService": "internet service",
        "paymentMethod": "payment method",
        "techSupport": "tech support",
        "onlineSecurity": "online security",
    }.items():
        values = customers[column].fillna("Missing")
        for value in sorted(values.unique()):
            key = (column, value)
            features[key] = values.eq(value)
            descriptions[key] = (
                f"{name} is {label(value)}",
                f"{name} is other than {label(value)}",
            )

    # Tenure is stored as a symbolic column in this CSV. These explicit bands
    # interpret its labels as months for the business question.
    tenure = pd.to_numeric(customers["tenure"], errors="coerce")
    for months in (6, 12, 24):
        key = ("tenure", months)
        features[key] = tenure.le(months)
        later = f"more than {months} months with us"
        if tenure.isna().any():
            later += " or tenure unknown"
        descriptions[key] = (f"{months} months or less with us", later)

    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=0.05, random_state=0)
    tree.fit(features, churned)
    counts = churned.groupby(tree.apply(features)).agg(["size", "sum"])
    paths = {}

    def describe(node, conditions):
        left = tree.tree_.children_left[node]
        if left == -1:
            paths[node] = conditions
            return
        yes, no = descriptions[features.columns[tree.tree_.feature[node]]]
        describe(left, [*conditions, no])
        describe(tree.tree_.children_right[node], [*conditions, yes])

    describe(0, [])
    counts["rate"] = counts["sum"] / counts["size"]
    for node, row in counts.sort_values("rate", ascending=False).head(3).iterrows():
        group = "; ".join(paths[node]) or "All customers"
        print(f"- {group}: {row['rate']:.1%} churn "
              f"({row['sum']:,.0f} of {row['size']:,.0f} customers)")


def loyal_profile(stayed):
    tenure = pd.to_numeric(stayed["tenure"], errors="coerce").dropna()
    print(f"Among {len(stayed):,} customers who stayed, median tenure was "
          f"{tenure.median():g} months.")
    print("Most common choice for each item among customers with a recorded answer:")
    for column, name in {
        "contract": "Contract",
        "phoneService": "Phone service",
        "multipleLines": "Multiple phone lines",
        "internetService": "Internet service",
        "onlineSecurity": "Online security",
        "onlineBackup": "Online backup",
        "deviceProtection": "Device protection",
        "techSupport": "Tech support",
        "streamingTV": "Streaming TV",
        "streamingMovies": "Streaming movies",
    }.items():
        shares = stayed[column].value_counts(normalize=True)
        if shares.empty:
            print(f"- {name}: no recorded answers")
            continue
        most_common = shares[shares.eq(shares.iloc[0])]
        choices = ", ".join(label(value) for value in most_common.index)
        print(f"- {name}: {choices} ({shares.iloc[0]:.1%} each)" if len(most_common) > 1
              else f"- {name}: {choices} ({shares.iloc[0]:.1%})")
    print("These figures describe each service separately. Customers can have different combinations.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    churned = customers["churn"].eq("Yes")
    print("Which groups have the highest churn rates in this snapshot?")
    print(f"Overall, {churned.mean():.1%} churned "
          f"({churned.sum():,} of {len(customers):,} customers).")
    print("Highest observed rates among groups found in the data "
          "(each group covers at least 5% of customers):")
    churn_groups(customers, churned)
    print("These rates describe the supplied snapshot and can change over time.")
    print("\nWhat does a typical loyal customer look like?")
    loyal_profile(customers.loc[~churned])


if __name__ == "__main__":
    main()
