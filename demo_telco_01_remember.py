"""Describe recorded churn and customers who stayed."""

import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from demo_marketing_01_remember import load_customers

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


def show_churn(customers):
    churn = customers["churn"].eq("Yes")
    complete = customers.dropna(subset=["tenure", "contract", "internetService", "paymentMethod"])
    features = pd.DataFrame({
        "tenure": complete["tenure"],
        "contract": complete["contract"].eq("Month_to_month"),
        "internet": complete["internetService"].eq("Fiber_optic"),
        "payment": complete["paymentMethod"].eq("Electronic_check"),
    })
    known = churn.loc[features.index]
    model = DecisionTreeClassifier(max_leaf_nodes=6, min_samples_leaf=150, random_state=42)
    model.fit(features, known)
    rates = known.groupby(model.apply(features)).agg(["mean", "sum", "size"])
    labels = {
        "contract": ("Fixed-term contract", "Month-to-month contract"),
        "internet": ("No fiber internet", "Fiber internet"),
        "payment": ("Other payment method", "Electronic check"),
    }
    rules = {}

    def describe_leaves(node, conditions, first_month=None, last_month=None):
        left, right = model.tree_.children_left[node], model.tree_.children_right[node]
        if left == right:
            if first_month is not None and last_month is not None:
                conditions = [*conditions, f"{first_month}–{last_month} months"]
            elif first_month is not None:
                conditions = [*conditions, f"{first_month} months or more"]
            elif last_month is not None:
                unit = "month" if last_month == 1 else "months"
                conditions = [*conditions, f"{last_month} {unit} or less"]
            rules[node] = ", ".join(conditions)
            return
        field = features.columns[model.tree_.feature[node]]
        if field == "tenure":
            cutoff = int(model.tree_.threshold[node])
            describe_leaves(left, conditions, first_month, cutoff)
            describe_leaves(right, conditions, cutoff + 1, last_month)
        else:
            low, high = labels[field]
            describe_leaves(left, [*conditions, low], first_month, last_month)
            describe_leaves(right, [*conditions, high], first_month, last_month)

    describe_leaves(0, [])
    print("1. Which groups have the highest churn rates?")
    print(f"   In this snapshot, {churn.mean():.1%} churned overall "
          f"({churn.sum():,} of {len(churn):,} customers).")
    print("   Highest observed rates among the groups found in this file "
          "(each group has at least 150 customers):")
    for node, row in rates.sort_values("mean", ascending=False).head(3).iterrows():
        print(f"   {rules[node]} — {row['mean']:.1%} churn "
              f"({row['sum']:,.0f} of {row['size']:,.0f}).")


def show_loyal(customers):
    stayed = customers.loc[customers["churn"].eq("No")]
    print(f"\n2. What does a typical loyal customer look like?")
    print(f"   Here, loyal means the {len(stayed):,} customers recorded as staying.")
    print(f"   Median time as a customer was {stayed['tenure'].median():g} months.")
    for field, label in [("contract", "contract"), ("internetService", "internet option")]:
        shares = stayed[field].value_counts(normalize=True)
        value = shares.index[0].replace("_", " ")
        print(f"   Most common {label} was {value} ({shares.iloc[0]:.1%}).")
    print("   Share of customers who stayed and had each service:")
    for field, label in SERVICES.items():
        share = stayed[field].dropna().eq("Yes").mean()
        print(f"   {label} — {share:.1%}.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    # The CSV labels tenure as symbolic, but its values record months.
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    show_churn(customers)
    show_loyal(customers)


if __name__ == "__main__":
    main()
