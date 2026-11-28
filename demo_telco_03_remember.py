"""Answer two retention questions using the local telco churn data."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
CHARGE = "MonthlyCharges-"
CONTRACT_MONTHS = {"Month_to_month": 0, "One_year": 12, "Two_year": 24}
CONTRACT_LABELS = {0: "month-to-month", 12: "one-year", 24: "two-year"}


def churn_summary(left):
    return f"{left.mean():.1%} ({left.sum():,} of {len(left):,} customers)"


def compare_lines(customers):
    one_line = customers.loc[customers["multipleLines"].eq("No"), "left"]
    multiple_lines = customers.loc[customers["multipleLines"].eq("Yes"), "left"]
    print("Are customers with multiple phone lines less likely to leave?")
    print("No. In these records, customers with multiple lines left more often.")
    print(f"  One phone line: {churn_summary(one_line)}")
    print(f"  Multiple phone lines: {churn_summary(multiple_lines)}")
    print(f"  Difference: {100 * (multiple_lines.mean() - one_line.mean()):.1f} percentage points.")
    print("This comparison excludes customers without phone service. "
          "It shows an association and cannot establish that adding a line changes churn.")


def find_low_priority_group(customers):
    profiles = pd.DataFrame({
        "contract_months": customers["contract"].map(CONTRACT_MONTHS),
        "has_internet": customers["internetService"].map({"No": 0, "DSL": 1, "Fiber_optic": 1}),
        "monthly_charge": pd.to_numeric(customers[CHARGE], errors="coerce"),
        "left": customers["left"],
    }).dropna()
    train, check = train_test_split(
        profiles, test_size=0.30, random_state=42, stratify=profiles["left"]
    )
    cutoff = train["monthly_charge"].quantile(0.25)
    train = train.loc[train["monthly_charge"].le(cutoff)]
    check = check.loc[check["monthly_charge"].le(cutoff)]

    features = ["contract_months", "has_internet"]
    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=80, random_state=42)
    tree.fit(train[features], train["left"])
    train_rates = train["left"].groupby(tree.apply(train[features])).mean()
    lowest_leaf = train_rates.idxmin()
    selected = check.loc[tree.apply(check[features]) == lowest_leaf, "left"]

    # Translate the selected leaf into contract and internet combinations.
    combinations = pd.MultiIndex.from_product(
        [CONTRACT_MONTHS.values(), [0, 1]], names=features
    ).to_frame(index=False)
    rules = combinations.loc[tree.apply(combinations) == lowest_leaf]

    print("\nWhich customers should be lowest priority for promotions?")
    print(f"Start with customers paying ${cutoff:.2f} per month or less "
          "(the lowest-priced quarter in the training data) who match:")
    for months, options in rules.groupby("contract_months")["has_internet"]:
        if len(options) == 2:
            internet = "with or without"
        else:
            internet = "with" if options.iloc[0] else "without"
        print(f"  {CONTRACT_LABELS[months].capitalize()} plan {internet} internet service")
    print(f"In a separate sample, this group had {churn_summary(selected)} churn,")
    print(f"compared with {churn_summary(check['left'])} among all low-paying customers.")
    print("The groups were learned from contract term and internet service. "
          "The separate sample was used to check the result.")


def main():
    customers = pd.read_csv(DATA, na_values="?", dtype={"customerID": str})
    customers["left"] = customers["churn"].map({"No": 0, "Yes": 1})
    customers = customers.dropna(subset=["left"])
    compare_lines(customers)
    find_low_priority_group(customers)


if __name__ == "__main__":
    main()
