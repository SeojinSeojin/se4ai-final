"""Describe churn in the supplied customer snapshot."""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
GROUP_FIELDS = {
    "contract": "Contract",
    "internetService": "Internet service",
    "paymentMethod": "Payment method",
    "onlineSecurity": "Online security",
    "techSupport": "Tech support",
}
ADD_ONS = {
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}


def show_value(value):
    return value if value == "DSL" else value.replace("_", " ").lower()


def show_churn_groups(customers):
    # Tenure is stored under a lowercase header but represents elapsed months.
    months = pd.to_numeric(customers["tenure"], errors="coerce")
    bands = pd.cut(
        months,
        [-float("inf"), 12, 24, 48, float("inf")],
        labels=["0–12 months", "13–24 months", "25–48 months", "49+ months"],
    )
    features = customers[list(GROUP_FIELDS)].rename(columns=GROUP_FIELDS)
    features["Tenure"] = bands
    features = features.astype("object").fillna("unknown")

    encoder = DictVectorizer()
    encoded = encoder.fit_transform(features.to_dict("records"))
    churned = customers["churn"].eq("Yes")
    tree = DecisionTreeClassifier(
        max_depth=3, max_leaf_nodes=6, min_samples_leaf=0.05, random_state=0
    ).fit(encoded, churned)

    def leaf_rules(node=0, conditions=()):
        split = tree.tree_
        left = split.children_left[node]
        if left == -1:
            yield node, ", ".join(conditions) or "All customers"
            return

        field, value = encoder.feature_names_[split.feature[node]].split("=", 1)
        yield from leaf_rules(left, (*conditions, f"{field} is other than {show_value(value)}"))
        yield from leaf_rules(
            split.children_right[node], (*conditions, f"{field} is {show_value(value)}")
        )

    rates = churned.groupby(tree.apply(encoded)).agg(["mean", "sum", "size"])
    rules = dict(leaf_rules())
    print("Which groups have the highest churn rates?")
    print(f"Overall, {churned.mean():.1%} churned ({churned.sum():,} of {len(customers):,}).")
    print("A decision tree found these groups. Rates are observed in this file.")
    for leaf in rates.sort_values("mean", ascending=False).head(3).itertuples():
        print(f"  {leaf.mean:.1%} ({leaf.sum:,} of {leaf.size:,}) — {rules[leaf.Index]}")


def show_common_value(label, values):
    counts = values.dropna().value_counts()
    if not counts.empty:
        share = counts.iloc[0] / counts.sum()
        modes = counts[counts.eq(counts.iloc[0])].index
        common = ", ".join(map(show_value, modes))
        suffix = " each" if len(modes) > 1 else ""
        print(f"  {label}: {common} ({share:.1%}{suffix}).")


def show_loyal_profile(customers):
    stayed = customers[customers["churn"].eq("No")]
    months = pd.to_numeric(stayed["tenure"], errors="coerce").dropna()
    print(f"\nWhat does a typical customer who stayed look like? ({len(stayed):,} customers)")
    show_common_value("Most common contract", stayed["contract"])
    if not months.empty:
        print(f"  Median tenure: {months.median():g} months.")
    show_common_value("Most common phone service status", stayed["phoneService"])
    show_common_value("Most common internet service", stayed["internetService"])

    internet = stayed[stayed["internetService"].isin(["DSL", "Fiber_optic"])]
    if not internet.empty:
        print("  Among customers who stayed and had internet, the share with each add-on:")
        for column, label in ADD_ONS.items():
            known = internet[column].dropna()
            if not known.empty:
                print(f"    {label}: {known.eq('Yes').mean():.1%}.")


def main():
    customers = pd.read_csv(DATA, dtype=str, na_values="?")
    customers = customers[customers["churn"].isin(["Yes", "No"])]
    print("Customer churn in the supplied snapshot\n")
    show_churn_groups(customers)
    show_loyal_profile(customers)


if __name__ == "__main__":
    main()
