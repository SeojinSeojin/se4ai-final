"""Summarize observed churn and the customers who stayed in the telco CSV."""

from pathlib import Path

import pandas as pd
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
GROUPS = {
    "contract": "Contract",
    "tenure_group": "Time as a customer",
    "internetService": "Internet service",
    "paymentMethod": "Payment method",
    "paperlessBilling": "Paperless billing",
    "techSupport": "Tech support",
    "onlineSecurity": "Online security",
}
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


def readable(value):
    return value.replace("_", " ").replace("  ", " ")


def churn_summary(churn):
    return f"{churn.mean():.1%} ({churn.sum():,} of {len(churn):,})"


def highest_churn_segment(groups, churn, minimum):
    """Find the highest observed churn rate among mutually exclusive tree leaves."""
    indicators = pd.get_dummies(groups, prefix=GROUPS, prefix_sep=" = ")
    model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=minimum, random_state=0)
    model.fit(indicators, churn)
    leaves = model.apply(indicators)
    highest = churn.groupby(leaves).mean().idxmax()

    tree = model.tree_
    parents = {}
    for node in range(tree.node_count):
        if tree.children_left[node] != tree.children_right[node]:
            name = readable(indicators.columns[tree.feature[node]])
            label, value = name.split(" = ", 1)
            parents[tree.children_left[node]] = (node, f"{label} other than {value}")
            parents[tree.children_right[node]] = (node, f"{label} is {value}")

    conditions = []
    node = highest
    while node in parents:
        node, condition = parents[node]
        conditions.append(condition)
    return list(reversed(conditions)), churn[leaves == highest]


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    churn = customers["churn"].eq("Yes")
    # Tenure is recorded in months even though its source header is lowercase.
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    customers["tenure_group"] = pd.cut(
        customers["tenure"],
        bins=[-1, 12, 24, 48, float("inf")],
        labels=["0–12 months", "13–24 months", "25–48 months", "49+ months"],
    )
    groups = customers[list(GROUPS)].astype("string")
    minimum = max(1, (len(customers) + 19) // 20)

    print("1. Which groups have the highest churn rates?")
    print(f"Overall churn in the supplied customer snapshot is {churn_summary(churn)}.")
    ranked = []
    for field, label in GROUPS.items():
        for value, outcomes in churn.groupby(groups[field]):
            if len(outcomes) >= minimum:
                ranked.append((outcomes.mean(), len(outcomes), label, value, outcomes))
    ranked.sort(key=lambda row: (row[0], row[1]), reverse=True)
    print(f"Highest rates among the groups analyzed, each with at least {minimum:,} customers.")
    for _, _, label, value, outcomes in ranked[:5]:
        print(f"  - {label}, {readable(value)} — {churn_summary(outcomes)}")
    print("These groups overlap, so the same customer can appear more than once.")

    conditions, outcomes = highest_churn_segment(groups.fillna("Unknown"), churn, minimum)
    if conditions:
        print(f"Highest-churn combination found by a shallow decision tree — {churn_summary(outcomes)}.")
        print(f"  {', '.join(conditions)}.")
        print("The tree found this group in the same snapshot used to measure its churn.")

    retained = customers.loc[~churn]
    print(f"\n2. What does a typical loyal customer look like?")
    print(f"For this snapshot, loyal means one of the {len(retained):,} customers who stayed.")
    for field, label in [("contract", "Contract"), ("internetService", "Internet service")]:
        shares = retained[field].value_counts(normalize=True)
        print(f"  - {label} — {readable(shares.index[0])} is most common ({shares.iloc[0]:.1%}).")
    tenure = retained["tenure"]
    lower, upper = tenure.quantile([0.25, 0.75])
    print(f"  - Tenure — {tenure.median():g} months at the median, with the middle half at {lower:g}–{upper:g} months.")
    print("  - Share with each service among those with a recorded answer.")
    for field, label in SERVICES.items():
        answers = retained[field].dropna()
        print(f"      {label} — {answers.eq('Yes').mean():.1%}")
    print("Contract, tenure, and service figures summarize each trait separately.")


if __name__ == "__main__":
    main()
