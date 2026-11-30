"""Answer two retention questions using the telco customer snapshot."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "MonthlyCharges-"
PLAN_FIELDS = ["contract", "internetService"]


def report_lines(customers):
    print("Are customers with more phone lines less likely to switch?")
    rates = {}
    for value, label in [("No", "One line"), ("Yes", "Multiple lines")]:
        left = customers.loc[customers["multipleLines"].eq(value), "left"]
        rates[value] = left.mean()
        print(f"  {label}: {left.sum():,} of {len(left):,} left ({left.mean():.1%}).")

    difference = 100 * (rates["Yes"] - rates["No"])
    if difference == 0:
        print("  Both groups had the same observed churn rate.")
    else:
        direction = "higher" if difference > 0 else "lower"
        answer = "No" if difference > 0 else "Yes"
        print(f"  {answer}. The observed rate was {abs(difference):.1f} percentage points "
              f"{direction} for customers with multiple lines.")
    print("  This comparison covers phone subscribers and measures an association.")


def report_promotion_priority(customers):
    billed_customers = customers.dropna(subset=[MONTHLY])
    train, test = train_test_split(
        billed_customers,
        test_size=0.30,
        random_state=42,
        stratify=billed_customers["left"],
    )
    cutoff = train[MONTHLY].quantile(0.25)
    train = train.loc[train[MONTHLY].le(cutoff)]
    test = test.loc[test[MONTHLY].le(cutoff)]

    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    train_plans = encoder.fit_transform(train[PLAN_FIELDS].fillna("Unknown"))
    test_plans = encoder.transform(test[PLAN_FIELDS].fillna("Unknown"))
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=75, random_state=42)
    tree.fit(train_plans, train["left"])

    leaves = pd.DataFrame({"leaf": tree.apply(train_plans), "left": train["left"]})
    rates = leaves.groupby("leaf")["left"].agg(["mean", "size"])
    best_leaf = rates.sort_values(["mean", "size"], ascending=[True, False]).index[0]

    feature_values = [
        (field, value)
        for field, values in zip(PLAN_FIELDS, encoder.categories_)
        for value in values
    ]
    allowed = dict(zip(PLAN_FIELDS, map(set, encoder.categories_)))
    train_leaves = leaves["leaf"].to_numpy()
    example = train_plans[train_leaves == best_leaf][0]
    print("\nWhich customers pay little and rarely leave?")
    print(f"  Lowest priority for promotions: customers paying ${cutoff:.2f} a month or less")
    matching = tree.apply(test_plans) == best_leaf
    for node in tree.decision_path(example.reshape(1, -1)).indices:
        feature = tree.tree_.feature[node]
        if feature >= 0:
            field, value = feature_values[feature]
            if example[feature] > tree.tree_.threshold[node]:
                allowed[field].intersection_update({value})
            else:
                allowed[field].discard(value)

    for field, label, categories in zip(
        PLAN_FIELDS, ["Contract", "Internet service"], encoder.categories_
    ):
        if len(allowed[field]) < len(categories):
            matching &= test[field].fillna("Unknown").isin(allowed[field]).to_numpy()
            values = [value.lower().replace("_", " ") for value in sorted(allowed[field])]
            if field == "internetService":
                values = ["none" if value == "no" else value for value in values]
            print(f"    {label}: {' or '.join(values)}.")

    held_out = test.loc[matching, "left"]
    if len(held_out):
        print(f"  In a separate test sample, {held_out.sum():,} of {len(held_out):,} "
              f"customers matching this rule left ({held_out.mean():.1%}).")
    print(f"  Across all {len(test):,} low-paying customers in that sample, "
          f"{test['left'].mean():.1%} left.")
    print("  The price cutoff is the bottom quarter of monthly bills in the training sample.")


def main():
    columns = ["multipleLines", "churn", MONTHLY, *PLAN_FIELDS]
    customers = pd.read_csv(DATA, usecols=columns, na_values="?")
    customers[MONTHLY] = pd.to_numeric(customers[MONTHLY], errors="coerce")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes")
    report_lines(customers)
    report_promotion_priority(customers)


if __name__ == "__main__":
    main()
