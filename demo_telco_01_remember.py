"""Summarize observed churn and profile customers who stayed."""

from pathlib import Path

import pandas as pd
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_GROUP_SIZE = 100
SERVICES = {
    "phoneService": "Phone service",
    "multipleLines": "Multiple phone lines",
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}


def display(value):
    return str(value).replace("_", " ").replace("Month to month", "Month-to-month")


def main():
    customers = pd.read_csv(DATA, na_values=["?"])
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    churned = customers["churn"].eq("Yes")
    tenure = pd.to_numeric(customers["tenure"], errors="coerce")
    tenure_group = pd.cut(
        tenure, [-1, 6, 12, 24, 48, float("inf")],
        labels=["0–6 months", "7–12 months", "13–24 months", "25–48 months", "49+ months"],
    )

    print("1. Which groups have the highest churn rates in this snapshot?")
    print(f"Overall, {churned.sum():,} of {len(customers):,} customers left ({churned.mean():.1%}).")
    group_fields = {
        "Contract": customers["contract"],
        "Tenure": tenure_group,
        "Internet service": customers["internetService"],
        "Payment method": customers["paymentMethod"],
        **{label: customers[column] for column, label in SERVICES.items()},
    }
    groups = []
    for label, values in group_fields.items():
        counts = churned.groupby(values, observed=True).agg(["size", "sum", "mean"])
        for value, (size, left, rate) in counts.iterrows():
            if size >= MIN_GROUP_SIZE:
                groups.append((rate, label, display(value), int(left), int(size)))

    print(f"Highest rates among groups with at least {MIN_GROUP_SIZE} customers:")
    for rate, label, value, left, size in sorted(groups, reverse=True)[:6]:
        print(f"  {label}, {value}: {rate:.1%} ({left:,} of {size:,} left)")
    print("  These groups overlap. A customer can appear in more than one.")

    # Learn a short set of plain-language conditions for a combined segment.
    features = pd.DataFrame({
        "Month-to-month contract": customers["contract"].eq("Month_to_month"),
        "Tenure of 6 months or less": tenure.le(6),
        "Fiber optic internet": customers["internetService"].eq("Fiber_optic"),
        "Electronic check payment": customers["paymentMethod"].eq("Electronic_check"),
    })
    known = customers[["contract", "internetService", "paymentMethod"]].notna().all(axis=1)
    known &= tenure.notna()
    features = features.loc[known]
    outcomes = churned.loc[known]
    model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=MIN_GROUP_SIZE, random_state=0)
    model.fit(features, outcomes)
    leaf_ids = model.apply(features)
    leaves = outcomes.groupby(leaf_ids).agg(["size", "sum", "mean"])
    best_leaf = leaves["mean"].idxmax()
    size, left, rate = leaves.loc[best_leaf]
    example = features.loc[leaf_ids == best_leaf].iloc[[0]]
    conditions = []
    for node in model.decision_path(example).indices:
        feature_index = model.tree_.feature[node]
        if feature_index >= 0:
            label = features.columns[feature_index]
            has_feature = example.iloc[0, feature_index]
            conditions.append(label if has_feature else f"no {label.lower()}")
    if conditions:
        print(f"  Highest-churn combination found in this data: {', '.join(conditions)}.")
        print(f"  {rate:.1%} ({int(left):,} of {int(size):,} left in this snapshot).")

    stayed = customers.loc[~churned]
    contract = stayed["contract"].mode().iat[0]
    internet = stayed["internetService"].mode().iat[0]
    print("\n2. What does a typical customer who stayed look like?")
    print(f"Among {len(stayed):,} customers who stayed:")
    print(f"  Contract: {display(contract)} was most common "
          f"({stayed['contract'].dropna().eq(contract).mean():.1%}).")
    print(f"  Tenure: the median was {tenure.loc[stayed.index].median():g} months.")
    print(f"  Internet: {display(internet)} was most common "
          f"({stayed['internetService'].dropna().eq(internet).mean():.1%}).")
    for column, label in SERVICES.items():
        share = stayed[column].dropna().eq("Yes").mean()
        print(f"  {label}: {share:.1%} had it.")
    print("  Percentages for each item use customers with a recorded value for that item.")


if __name__ == "__main__":
    main()
