"""Describe churn and retained customers in the Telco customer snapshot."""

from pathlib import Path

import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, _tree


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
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
GROUPS = {
    "contract": "Contract",
    "tenure_band": "Tenure",
    "internetService": "Internet service",
    "paymentMethod": "Payment method",
    "paperlessBilling": "Paperless billing",
    **SERVICES,
}


def describe_rate(churned, total):
    return f"{churned / total:.1%} ({churned:,} of {total:,})"


def customer_groups(customers, churned):
    categories = customers[list(GROUPS)].rename(columns=GROUPS)
    categories = categories.fillna("Unknown").apply(
        lambda column: column.str.replace("_", " ", regex=False)
    )

    def feature_label(feature, value):
        return f"{feature} = {value}"

    encoder = OneHotEncoder(feature_name_combiner=feature_label)
    encoded = encoder.fit_transform(categories)
    minimum_size = 100
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=minimum_size, random_state=0)
    tree.fit(encoded, churned)
    names = encoder.get_feature_names_out()
    paths = {}

    def collect_paths(node, conditions):
        index = tree.tree_.feature[node]
        if index == _tree.TREE_UNDEFINED:
            paths[node] = conditions
            return
        label, value = names[index].split(" = ", 1)
        collect_paths(tree.tree_.children_left[node], [*conditions, f"{label} other than {value}"])
        collect_paths(tree.tree_.children_right[node], [*conditions, f"{label} is {value}"])

    collect_paths(0, [])
    rates = churned.groupby(tree.apply(encoded)).agg(["sum", "size"])
    rates["rate"] = rates["sum"] / rates["size"]
    print(f"Highest observed churn groups in a shallow decision tree (at least {minimum_size} customers each)")
    for node, row in rates.sort_values("rate", ascending=False).head(3).iterrows():
        conditions = "; ".join(paths[node]) or "All customers"
        print(f"  {describe_rate(int(row['sum']), int(row['size']))} — {conditions}")


def loyal_profile(retained):
    print("\nWhat a typical retained customer looks like")
    print(f"  Retained means recorded as still a customer in this snapshot ({len(retained):,} customers).")
    contracts = retained["contract"].value_counts()
    contract = contracts.idxmax()
    print(f"  Most common contract is {contract.replace('_', ' ').lower()} "
          f"({contracts.max() / contracts.sum():.1%} of known contracts).")

    tenure = retained["tenure"].dropna()
    lower, upper = tenure.quantile([0.25, 0.75])
    print(f"  Median tenure is {tenure.median():g} months, with the middle half "
          f"between {lower:g} and {upper:g} months.")

    internet = retained["internetService"].value_counts()
    print("  Internet service mix: " + ", ".join(
        f"{'no internet' if name == 'No' else name.replace('_', ' ')} "
        f"{count / internet.sum():.1%}" for name, count in internet.items()
    ) + ".")
    print("  Share with each service among retained customers with known service status:")
    for column, label in SERVICES.items():
        known = retained[column].dropna()
        if not known.empty:
            print(f"    {label}: {known.eq('Yes').mean():.1%}")


def main():
    customers = pd.read_csv(DATA, dtype="string", na_values=["?"])
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    # The source encodes tenure as a symbolic column, with values in months.
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    customers["tenure_band"] = pd.cut(
        customers["tenure"], [-1, 12, 24, 48, float("inf")],
        labels=["0–12 months", "13–24 months", "25–48 months", "49+ months"],
    ).astype("string")
    churned = customers["churn"].eq("Yes").astype(int)

    print("Which customer groups have the highest churn rates?")
    print(f"  Overall snapshot churn: {describe_rate(churned.sum(), len(churned))}.")
    customer_groups(customers, churned)
    print("  These are rates from the supplied snapshot. The same records were used")
    print("  to find the groups and calculate their rates.")
    loyal_profile(customers.loc[churned.eq(0)])


if __name__ == "__main__":
    main()
