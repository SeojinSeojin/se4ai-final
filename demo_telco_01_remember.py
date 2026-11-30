"""Summarize observed churn and describe customers who stayed."""

import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from demo_marketing_01_remember import DATA, load_customers


TELCO_DATA = DATA.with_name("WA_Fn-UseC_-Telco-Customer-Churn.csv")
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


def churn_groups(customers):
    fields = customers[["contract", "internetService", "paymentMethod"]].rename(
        columns={"contract": "Contract", "internetService": "Internet", "paymentMethod": "Payment"}
    )
    fields["Tenure"] = pd.cut(
        customers["tenure"], [-1, 6, 12, 24, float("inf")],
        labels=["0–6 months", "7–12 months", "13–24 months", "25+ months"],
    )
    features = pd.get_dummies(fields.astype("string").fillna("Unknown"), prefix_sep=" = ")
    churned = customers["churn"].eq("Yes")
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=200, random_state=42)
    tree.fit(features, churned)
    leaves = tree.apply(features)
    paths = tree.decision_path(features)

    groups = []
    for leaf in set(leaves):
        members = leaves == leaf
        first = members.nonzero()[0][0]
        rules = []
        for node in paths[first].indices:
            if node == leaf:
                continue
            column = tree.tree_.feature[node]
            rule = features.columns[column].replace("_", " ").lower()
            if not features.iat[first, column]:
                rule = rule.replace(" = ", " is other than ")
            else:
                rule = rule.replace(" = ", " is ")
            rules.append(rule)
        groups.append((churned[members].sum(), members.sum(), ", ".join(rules) or "All customers"))

    print("Which groups have the highest churn rates in the available snapshot?")
    print(f"Overall, {churned.sum():,} of {len(customers):,} customers left ({churned.mean():.1%}).")
    print("Highest observed rates among the groups found, with at least 200 customers per group:")
    for left, total, description in sorted(groups, key=lambda group: group[0] / group[1], reverse=True)[:3]:
        print(f"  {left / total:.1%} ({left:,} of {total:,} left) — {description}")


def loyal_profile(stayed):
    print("\nWhat does a typical loyal customer look like?")
    print(f"Here, loyal means the {len(stayed):,} customers recorded as having stayed.")
    print(f"  Median time as a customer: {stayed['tenure'].median():g} months.")
    for column, label in [("contract", "Contract"), ("internetService", "Internet service")]:
        shares = stayed[column].replace("No", "No internet").value_counts(normalize=True)
        breakdown = ", ".join(
            f"{value.replace('_', ' ')} {share:.1%}" for value, share in shares.items()
        )
        print(f"  {label}: {breakdown}.")
    print("  Share of customers who stayed using each service (among known responses):")
    for column, label in SERVICES.items():
        share = stayed[column].dropna().eq("Yes").mean()
        print(f"    {label}: {share:.1%}")


def main():
    customers = load_customers(TELCO_DATA)
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    # Tenure is stored under a symbolic MOOT header but represents months.
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    churn_groups(customers)
    loyal_profile(customers.loc[customers["churn"].eq("No")])


if __name__ == "__main__":
    main()
