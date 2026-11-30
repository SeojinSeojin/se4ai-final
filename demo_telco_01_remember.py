"""Report observed churn groups and describe customers who stayed."""

import pandas as pd
from sklearn.tree import DecisionTreeClassifier

from demo_marketing_01_remember import load_customers


GROUPS = {
    "contract": ("Month_to_month", "month-to-month contract", "fixed-term contract"),
    "internetService": ("Fiber_optic", "fiber internet", "no fiber internet"),
    "techSupport": ("Yes", "has tech support", "no tech support"),
    "onlineSecurity": ("Yes", "has online security", "no online security"),
    "paymentMethod": ("Electronic_check", "pays by electronic check", "pays another way"),
}
SERVICES = {
    "phoneService": "Phone service",
    "internetService": "Internet service",
    "multipleLines": "Multiple phone lines",
    "onlineSecurity": "Online security",
    "techSupport": "Tech support",
}


def report_churn(customers, churn):
    features = pd.DataFrame({
        column: customers[column].eq(value)
        for column, (value, _, _) in GROUPS.items()
    })
    features["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    complete = customers[[*GROUPS, "tenure"]].notna().all(axis=1) & features.tenure.notna()
    features = features.loc[complete]
    outcomes = churn.loc[complete]
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=0.05, random_state=42)
    tree.fit(features, outcomes)

    leaves = tree.apply(features)
    paths = tree.decision_path(features)
    rates = outcomes.groupby(leaves).agg(["mean", "sum", "size"])
    print("Which groups had the highest churn in this snapshot?")
    print(f"Overall, {churn.sum():,} of {len(churn):,} customers left ({churn.mean():.1%}).")
    print(f"Highest observed rates among groups found in {len(features):,} complete records:")
    for leaf, rate in rates.sort_values("mean", ascending=False).head(3).iterrows():
        row = (leaves == leaf).argmax()
        conditions = []
        for node in paths[row].indices:
            if node == leaf:
                continue
            column = features.columns[tree.tree_.feature[node]]
            cutoff = tree.tree_.threshold[node]
            goes_left = features.iloc[row][column] <= cutoff
            if column == "tenure":
                bound = "up to" if goes_left else "more than"
                conditions.append(f"{bound} {int(cutoff)} months with us")
            else:
                conditions.append(GROUPS[column][2 if goes_left else 1])
        group = ", ".join(conditions) or "all customers in the analysis"
        print(f"  {rate['mean']:.1%} left ({rate['sum']:,.0f} of {rate['size']:,.0f}) — {group}")


def report_loyal(customers):
    print(f"\nWhat did a typical customer who stayed look like? ({len(customers):,} customers)")
    tenure = pd.to_numeric(customers["tenure"], errors="coerce")
    print(f"  Median time with us was {tenure.median():g} months.")
    contracts = customers["contract"].value_counts(normalize=True)
    contract_mix = ", ".join(
        f"{value.replace('_', ' ').lower()} ({share:.1%})"
        for value, share in contracts.items()
    )
    print(f"  Contract mix among customers with a recorded contract — {contract_mix}.")
    print("  Most common answer for each service detail:")
    for column, label in SERVICES.items():
        shares = customers[column].value_counts(normalize=True)
        value = shares.index[0].replace("_", " ")
        print(f"  {label} — {value} ({shares.iloc[0]:.1%} of customers with an answer).")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    churn = customers["churn"].eq("Yes")
    report_churn(customers, churn)
    report_loyal(customers.loc[~churn])


if __name__ == "__main__":
    main()
