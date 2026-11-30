"""Describe observed churn and the customers who stayed in the supplied snapshot."""

from pathlib import Path

import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, _tree


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"

SEGMENT_FIELDS = {
    "contract": "Contract",
    "tenure_band": "Tenure",
    "internetService": "Internet service",
    "paymentMethod": "Payment method",
    "techSupport": "Tech support",
    "onlineSecurity": "Online security",
}

ADD_ONS = {
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}


def load_customers():
    customers = pd.read_csv(DATA, dtype=str, na_values=["?"])
    customers = customers.loc[:, ~customers.columns.str.endswith("X")].copy()
    for column in customers:
        values = customers[column].str.strip().replace("", pd.NA)
        if column[0].isupper():
            customers[column] = pd.to_numeric(values, errors="coerce")
        else:
            customers[column] = values.str.replace("_", " ", regex=False)
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes")
    # Tenure is symbolic in this MOOT header, but its values represent months.
    customers["tenure_months"] = pd.to_numeric(customers["tenure"], errors="coerce")
    customers["tenure_band"] = pd.cut(
        customers["tenure_months"],
        bins=[-1, 12, 24, 48, float("inf")],
        labels=["0–12 months", "13–24 months", "25–48 months", "49+ months"],
    ).astype(object)
    return customers


def ranked_rates(groups):
    rates = groups.agg(["sum", "size", "mean"])
    return rates.sort_values(["mean", "size"], ascending=False)


def print_rate(label, rate):
    print(f"  {label} — {rate['mean']:.1%} ({int(rate['sum']):,} of {int(rate['size']):,} left)")


def print_churn_groups(customers):
    churn = customers["left"]
    print("1. Which groups have the highest churn rates?")
    print(f"   In this data snapshot, {churn.sum():,} of {len(churn):,} customers left "
          f"({churn.mean():.1%}).")
    print("   Highest observed rate for each customer characteristic (at least 100 customers):")
    leaders = []
    for column, label in SEGMENT_FIELDS.items():
        rates = ranked_rates(customers.groupby(column)["left"])
        eligible = rates.loc[rates["size"] >= 100]
        if not eligible.empty:
            group = eligible.index[0]
            leaders.append((f"{label}: {group}", eligible.iloc[0]))
    for label, rate in sorted(leaders, key=lambda item: item[1]["mean"], reverse=True):
        print_rate(label, rate)

    # A small tree searches for overlapping characteristics that define distinct groups.
    values = customers[list(SEGMENT_FIELDS)].fillna("Unknown")
    encoder = OneHotEncoder(sparse_output=False)
    features = encoder.fit_transform(values)
    labels = [
        (SEGMENT_FIELDS[column], category)
        for column, categories in zip(values.columns, encoder.categories_)
        for category in categories
    ]
    model = DecisionTreeClassifier(max_depth=3, min_samples_leaf=100, random_state=0)
    model.fit(features, churn)
    tree = model.tree_
    paths = {}

    def describe_leaves(node, conditions):
        feature = tree.feature[node]
        if feature == _tree.TREE_UNDEFINED:
            paths[node] = ", ".join(conditions) or "All customers"
            return
        label, category = labels[feature]
        describe_leaves(tree.children_left[node], [*conditions, f"{label} is other than {category}"])
        describe_leaves(tree.children_right[node], [*conditions, f"{label} is {category}"])

    describe_leaves(0, [])
    rates = ranked_rates(churn.groupby(model.apply(features)))
    print("   Highest-churn combinations found by a small decision tree:")
    for leaf, rate in rates.head(3).iterrows():
        print_rate(paths[leaf], rate)
    print("   These rates describe the customers in the file. The file has no reporting date.")


def print_loyal_profile(customers):
    stayed = customers.loc[~customers["left"]]
    print(f"\n2. What does a typical loyal customer look like?")
    print(f"   Here, loyal means one of the {len(stayed):,} customers who stayed in this snapshot.")
    print("   Contracts among customers who stayed:")
    print_distribution(stayed["contract"])
    tenure = stayed["tenure_months"].dropna()
    low, high = tenure.quantile([0.25, 0.75])
    print(f"   Median tenure was {tenure.median():g} months. "
          f"The middle half had been customers for {low:g}–{high:g} months.")
    print(f"   {stayed['phoneService'].dropna().eq('Yes').mean():.1%} had phone service.")
    print("   Internet service among customers who stayed:")
    print_distribution(stayed["internetService"].replace("No", "No internet service"))
    internet = stayed.loc[stayed["internetService"].isin(["DSL", "Fiber optic"])]
    print("   Add-ons among those with internet service:")
    for column, label in ADD_ONS.items():
        share = internet[column].dropna().eq("Yes").mean()
        print(f"     {label} — {share:.1%} subscribed")


def print_distribution(values):
    for value, share in values.value_counts(normalize=True).items():
        print(f"     {value} — {share:.1%}")


def main():
    customers = load_customers()
    print_churn_groups(customers)
    print_loyal_profile(customers)


if __name__ == "__main__":
    main()
