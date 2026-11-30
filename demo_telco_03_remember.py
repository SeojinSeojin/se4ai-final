"""Answer two customer retention questions from the local Telco CSV."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
LOW_RISK = 0.05


def compare_phone_lines(customers):
    print("1. Are customers with more phone lines less likely to leave?")
    groups = customers.groupby("multipleLines")["left"].agg(["sum", "count", "mean"])
    for value, label in [
        ("Yes", "Multiple lines"),
        ("No", "One line"),
        ("No_phone_service", "No phone service"),
    ]:
        row = groups.loc[value]
        print(f"   {label}: {row['mean']:.1%} left ({row['sum']:,.0f} of {row['count']:,.0f}).")

    gap = 100 * (groups.loc["Yes", "mean"] - groups.loc["No", "mean"])
    if gap:
        direction = "higher" if gap > 0 else "lower"
        answer = "No" if gap > 0 else "Yes, in this sample"
        print(f"   {answer}. The rate was {abs(gap):.1f} percentage points {direction} with multiple lines.")
    else:
        print("   The two groups had the same departure rate.")
    print("   The file records departures and does not say whether customers switched providers.")
    print("   This comparison alone cannot tell us what would happen if a customer added a line.")


def find_low_priority(customers):
    print("\n2. Which low-paying customers are the lowest priority for retention offers?")
    paying = customers.dropna(subset=["MonthlyCharges-"])
    train, check = train_test_split(
        paying, test_size=0.30, random_state=42, stratify=paying["left"]
    )
    cutoff = train["MonthlyCharges-"].quantile(0.25)
    train = train[train["MonthlyCharges-"] <= cutoff]
    check = check[check["MonthlyCharges-"] <= cutoff]
    print(f"   Low-paying means ${cutoff:,.2f} a month or less (roughly the lowest quarter).")

    encoder = ColumnTransformer(
        [
            ("contract", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["contract"]),
            ("internet", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["internetService"]),
            ("tenure", SimpleImputer(strategy="median"), ["months"]),
        ],
        verbose_feature_names_out=False,
    )
    model = make_pipeline(
        encoder, DecisionTreeClassifier(max_depth=4, min_samples_leaf=75, random_state=42)
    )
    model.fit(train, train["left"])
    tree = model[-1]
    train_leaves = tree.apply(encoder.transform(train))
    rates = train.groupby(train_leaves)["left"].mean()
    leaf = rates.idxmin()

    check_leaves = tree.apply(encoder.transform(check))
    segment = check.loc[check_leaves == leaf, "left"]
    if segment.empty:
        print("   No customers matched the lowest-risk profile in the held-out sample.")
        return

    features = encoder.get_feature_names_out()
    conditions = []
    min_months = max_months = None
    node = 0
    path = tree.decision_path(encoder.transform(train[train_leaves == leaf].iloc[:1]))
    while node != leaf:
        left = tree.tree_.children_left[node]
        go_left = bool(path[0, left])
        feature = features[tree.tree_.feature[node]]
        if feature == "months":
            threshold = int(tree.tree_.threshold[node])
            if go_left:
                max_months = threshold
            else:
                min_months = threshold + 1
        else:
            field, value = feature.split("_", 1)
            label = {
                "Month_to_month": "a month-to-month contract",
                "One_year": "a one-year contract",
                "Two_year": "a two-year contract",
                "No": "internet service",
                "DSL": "DSL internet",
                "Fiber_optic": "fiber-optic internet",
            }[value]
            has_feature = go_left if field == "internetService" and value == "No" else not go_left
            conditions.append(f"{'have' if has_feature else 'do not have'} {label}")
        node = left if go_left else tree.tree_.children_right[node]

    if min_months is not None and max_months is not None:
        conditions.insert(0, f"have been customers for {min_months} to {max_months} months")
    elif min_months is not None:
        conditions.insert(0, f"have been customers for at least {min_months} months")
    elif max_months is not None:
        conditions.insert(0, f"have been customers for at most {max_months} months")

    profile = " and ".join(conditions) if conditions else "meet the monthly bill cutoff"
    recommendation = (
        "Give lowest priority to low-paying customers who"
        if rates[leaf] <= LOW_RISK and segment.mean() <= LOW_RISK
        else "The lowest-risk profile found was low-paying customers who"
    )
    print(f"   {recommendation} {profile}.")
    print(
        f"   In the held-out sample, {segment.sum():,} of {len(segment):,} left "
        f"({segment.mean():.1%}), compared with {check['left'].mean():.1%} of all "
        f"{len(check):,} low-paying customers in that sample."
    )


def main():
    customers = pd.read_csv(DATA, na_values=["?"])
    customers = customers.drop(columns=[name for name in customers if name.endswith("X")])
    customers = customers[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes")
    # MOOT marks tenure as symbolic. Interpret the recorded month counts for this analysis.
    customers["months"] = pd.to_numeric(customers["tenure"], errors="coerce")
    compare_phone_lines(customers)
    find_low_priority(customers)


if __name__ == "__main__":
    main()
