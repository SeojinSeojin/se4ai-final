"""Describe churn and retained customers in the Telco data snapshot."""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SEGMENTS = {
    "contract": "Contract",
    "tenure_band": "Time with us",
    "internetService": "Internet service",
    "paymentMethod": "Payment method",
    "techSupport": "Tech support",
    "onlineSecurity": "Online security",
    "paperlessBilling": "Paperless billing",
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
MIN_GROUP = 100


def readable(value):
    return {
        "Month_to_month": "Month-to-month",
        "One_year": "One year",
        "Two_year": "Two years",
        "Fiber_optic": "Fiber optic",
    }.get(value, str(value).replace("_", " "))


def churn_summary(group):
    lost = int(group["left"].sum())
    return f"{lost / len(group):.1%} ({lost:,} of {len(group):,} customers left)"


def show_churn(customers):
    print("1. Where is churn highest in this snapshot?")
    print(f"Overall churn: {churn_summary(customers)}.")
    print(f"Highest rates across these customer categories, with at least {MIN_GROUP} customers per group:")

    ranked = []
    for column, label in SEGMENTS.items():
        for value, group in customers.groupby(column, observed=True):
            if len(group) >= MIN_GROUP:
                ranked.append((group["left"].mean(), label, readable(value), group))
    for _, label, value, group in sorted(ranked, key=lambda row: -row[0])[:6]:
        print(f"  {label}, {value}: {churn_summary(group)}.")
    print("Customers can appear in more than one of these groups.")

    # Fit a shallow tree to discover combinations with high observed churn.
    features = customers[list(SEGMENTS)].astype("object").fillna("Unknown")
    features = features.rename(columns=SEGMENTS).apply(lambda col: col.map(readable))
    vectorizer = DictVectorizer()
    encoded = vectorizer.fit_transform(features.to_dict("records"))
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=MIN_GROUP, random_state=0)
    tree.fit(encoded, customers["left"])

    leaves = customers.groupby(tree.apply(encoded))
    leaf_id, highest = max(leaves, key=lambda item: item[1]["left"].mean())
    position = customers.index.get_loc(highest.index[0])
    path = tree.decision_path(encoded[position : position + 1])
    example = features.iloc[position]
    names = vectorizer.get_feature_names_out()
    conditions = []
    for node in path.indices:
        if node == leaf_id:
            continue
        feature = tree.tree_.feature[node]
        column, value = names[feature].split("=", 1)
        relation = "is" if example[column] == value else "is other than"
        conditions.append(f"{column.lower()} {relation} {value}")
    if conditions:
        print(f"Highest-churn combination found: {' and '.join(conditions)}.")
        print(f"  Observed churn: {churn_summary(highest)}. A group of this size could be a starting point for a limited outreach budget.")
    print("These rates describe the supplied records and do not establish what caused churn.")


def show_loyal(customers):
    stayed = customers.loc[~customers["left"]]
    print("\n2. What does a typical loyal customer look like?")
    print(f"Here, loyal means one of the {len(stayed):,} customers recorded as staying.")
    tenure = stayed["tenure"]
    print(f"  Tenure: {tenure.median():g} months (median).")
    for column in ("contract", "internetService"):
        shares = stayed[column].value_counts(normalize=True)
        label = SEGMENTS[column]
        print(f"  {label}: {readable(shares.index[0])} is most common ({shares.iloc[0]:.1%}).")
        if column == "contract":
            breakdown = ", ".join(f"{readable(value)} {share:.1%}" for value, share in shares.items())
            print(f"    Contract breakdown: {breakdown}.")
    print("  Share with each service among retained customers with a recorded answer:")
    for column, label in SERVICES.items():
        known = stayed[column].dropna()
        print(f"    {label}: {known.eq('Yes').mean():.1%}.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes")
    # The source names tenure as a symbolic column but records months as numbers.
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    customers["tenure_band"] = pd.cut(
        customers["tenure"],
        bins=[-1, 12, 24, 48, float("inf")],
        labels=["0–12 months", "13–24 months", "25–48 months", "49+ months"],
    )
    show_churn(customers)
    show_loyal(customers)


if __name__ == "__main__":
    main()
