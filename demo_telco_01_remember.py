"""Report observed churn groups and describe customers who stayed."""

from pathlib import Path

import pandas as pd
from sklearn.tree import DecisionTreeClassifier

DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
GROUP_FIELDS = {
    "contract": "Contract",
    "internetService": "Internet service",
    "paymentMethod": "Payment method",
    "techSupport": "Tech support",
    "onlineSecurity": "Online security",
}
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


def readable(value):
    return str(value).replace("_", " ")


def print_groups(customers):
    churn = customers["churn"].eq("Yes")
    categories = customers[list(GROUP_FIELDS)].fillna("Unknown").rename(columns=GROUP_FIELDS)
    indicators = pd.get_dummies(categories, prefix_sep=" is ")
    # Integer months make the tree's tenure cutoffs easy to describe.
    features = indicators.assign(tenure=customers["tenure"].fillna(-1))
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=100, random_state=42)
    tree.fit(features, churn)
    groups = churn.groupby(tree.apply(features)).agg(["mean", "sum", "size"])

    def describe(node, conditions):
        column = tree.tree_.feature[node]
        if column < 0:
            return {node: ", ".join(conditions) or "All customers"}
        field = features.columns[column]
        if field == "tenure":
            cutoff = int(tree.tree_.threshold[node])
            if cutoff < 0:
                left, right = "tenure unknown", "tenure known"
            else:
                left, right = f"tenure up to {cutoff} months", f"tenure over {cutoff} months"
                if customers["tenure"].isna().any():
                    left += " or unknown"
        else:
            left = readable(field.replace(" is ", " is not "))
            right = readable(field)
        return {
            **describe(tree.tree_.children_left[node], [*conditions, left]),
            **describe(tree.tree_.children_right[node], [*conditions, right]),
        }

    labels = describe(0, [])
    print("Which groups have the highest churn rates in this snapshot?")
    print(f"  Overall, {churn.sum():,} of {len(churn):,} customers left ({churn.mean():.1%}).")
    print("  Highest observed rates among groups found by a decision tree "
          "(at least 100 customers per group):")
    for node, (rate, count, total) in groups.sort_values("mean", ascending=False).head(3).iterrows():
        print(f"  {rate:.1%} ({int(count):,} of {int(total):,}) — {labels[node]}")
    print("  Churn by contract:")
    for contract, group in churn.groupby(categories["Contract"]):
        print(f"    {readable(contract)}: {group.mean():.1%} ({group.sum():,} of {len(group):,}).")


def print_loyal_profile(customers):
    stayed = customers.loc[customers["churn"].eq("No")]
    print("\nWhat does a typical loyal customer look like?")
    print(f"  Loyalty here means the customer stayed in this snapshot ({len(stayed):,} customers).")
    print(f"  Median time as a customer: {stayed['tenure'].median():g} months.")
    print("  Most common contract and service choices, shown individually:")
    for column, label in {"contract": "Contract", **SERVICES}.items():
        shares = stayed[column].value_counts(normalize=True)
        if not shares.empty:
            print(f"    {label}: {readable(shares.index[0])} ({shares.iloc[0]:.1%}).")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    # Tenure is measured in months despite its lowercase header.
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    print_groups(customers)
    print_loyal_profile(customers)


if __name__ == "__main__":
    main()
