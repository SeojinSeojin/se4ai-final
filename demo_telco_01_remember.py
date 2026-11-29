"""Summarize churn and retained customers in the supplied telecom snapshot."""

from pathlib import Path

import pandas as pd
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
SERVICES = {
    "phoneService": "Phone service",
    "multipleLines": "Multiple phone lines",
    "internetService": "Internet service",
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}


def display(value):
    return str(value).replace("_", " ")


def show_churn(customers, churned):
    print("Which groups have the highest churn rates?")
    print(f"Across the supplied snapshot, {churned.sum():,} of {len(churned):,} "
          f"customers churned ({churned.mean():.1%}).")

    # Use a shallow tree to find a few readable, nonoverlapping groups.
    groups = customers[["contract", "internetService", "paymentMethod",
                        "onlineSecurity", "techSupport"]].rename(columns={
        "contract": "Contract",
        "internetService": "Internet",
        "paymentMethod": "Payment method",
        "onlineSecurity": "Online security",
        "techSupport": "Tech support",
    }).copy()
    groups["Tenure"] = pd.cut(
        customers["tenure"], [-1, 12, 24, float("inf")],
        labels=["0–12 months", "13–24 months", "25+ months"],
    )
    features = pd.get_dummies(groups.astype("string").fillna("Unknown"),
                              prefix_sep=" = ")
    model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=100, random_state=0)
    model.fit(features, churned)
    tree = model.tree_
    leaf_stats = churned.groupby(model.apply(features)).agg(["sum", "size", "mean"])
    descriptions = {}

    def describe(node, conditions):
        if tree.children_left[node] == tree.children_right[node]:
            descriptions[node] = ", ".join(conditions) or "All customers"
            return
        field, value = features.columns[tree.feature[node]].split(" = ", 1)
        descriptions_left = f"{field} is other than {display(value)}"
        descriptions_right = f"{field} is {display(value)}"
        describe(tree.children_left[node], [*conditions, descriptions_left])
        describe(tree.children_right[node], [*conditions, descriptions_right])

    describe(0, [])
    print("Highest-churn groups found in the snapshot (at least 100 customers each):")
    for node, row in leaf_stats.sort_values("mean", ascending=False).head(3).iterrows():
        print(f"  {row['mean']:.1%} ({row['sum']:,.0f} of {row['size']:,.0f}) — "
              f"{descriptions[node]}")
    print("These rates describe the supplied records. Use them to prioritize groups "
          "for review before committing retention funds.")


def show_loyal_profile(retained):
    print("\nWhat does a typical retained customer look like?")
    print(f"Here, retained means marked as still a customer in the snapshot "
          f"({len(retained):,} people).")
    tenure = retained["tenure"].dropna()
    print(f"  Tenure: {tenure.median():g} months at the median. The middle half "
          f"had {tenure.quantile(.25):g} to {tenure.quantile(.75):g} months.")
    print("  Most common contract and service choices, measured separately:")
    for column, label in {"contract": "Contract", **SERVICES}.items():
        shares = retained[column].value_counts(normalize=True)
        if not shares.empty:
            choice = shares.index[0]
            print(f"    {label}: {display(choice)} ({shares.iloc[0]:.1%})")


def main():
    customers = pd.read_csv(DATA, dtype="string", na_values=["?"])
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    # Tenure is stored under a lowercase header but represents months.
    numeric = [name for name in customers if name[0].isupper() or name == "tenure"]
    for name in numeric:
        customers[name] = pd.to_numeric(customers[name], errors="coerce")

    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    churned = customers["churn"].eq("Yes").astype(int)
    show_churn(customers, churned)
    show_loyal_profile(customers.loc[churned.eq(0)])


if __name__ == "__main__":
    main()
