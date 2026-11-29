"""Answer two customer retention questions from the historical Telco CSV."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY_BILL = "MonthlyCharges-"
CONTRACT_LABELS = {
    "Month_to_month": "month-to-month",
    "One_year": "one-year",
    "Two_year": "two-year",
}


def churn_summary(group):
    left = int(group["left"].sum())
    return f"{left / len(group):.1%} left ({left:,} of {len(group):,})"


def compare_phone_lines(customers):
    print("1. Are customers with more lines less likely to switch?")
    one_line = customers[customers["multipleLines"].eq("No")]
    multiple = customers[customers["multipleLines"].eq("Yes")]
    no_phone = customers[customers["multipleLines"].eq("No_phone_service")]
    gap = 100 * (multiple["left"].mean() - one_line["left"].mean())
    print(f"   One phone line: {churn_summary(one_line)}.")
    print(f"   Multiple phone lines: {churn_summary(multiple)}.")
    print(f"   No phone service: {churn_summary(no_phone)}.")
    direction = "higher" if gap >= 0 else "lower"
    answer = "No" if gap >= 0 else "Yes"
    print(f"   {answer}. Customers with multiple lines had a {abs(gap):.1f} percentage point "
          f"{direction} departure rate in this dataset.")
    print("   This comparison measures an association. Other differences between customers may explain it.")


def find_low_priority(customers):
    print("\n2. Which customers should be lowest priority for promotions?")
    # Contract type is easy for staff to check and yields an actionable rule.
    eligible = customers.dropna(subset=[MONTHLY_BILL, "contract"])
    train, check = train_test_split(
        eligible, test_size=0.30, random_state=42, stratify=eligible["left"]
    )
    cutoff = train[MONTHLY_BILL].quantile(0.25)
    train = train[train[MONTHLY_BILL].le(cutoff)]
    check = check[check[MONTHLY_BILL].le(cutoff)]

    encoder = OneHotEncoder(handle_unknown="ignore")
    train_features = encoder.fit_transform(train[["contract"]])
    tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=50, random_state=42)
    tree.fit(train_features, train["left"])

    contracts = pd.DataFrame({"contract": encoder.categories_[0]})
    contract_features = encoder.transform(contracts)
    lowest_risk_leaf = tree.apply(contract_features)[tree.predict_proba(contract_features)[:, 1].argmin()]
    selected = contracts.loc[tree.apply(contract_features) == lowest_risk_leaf, "contract"]
    check_selected = check[check["contract"].isin(selected)]
    check_other = check[~check["contract"].isin(selected)]
    labels = " or ".join(CONTRACT_LABELS.get(contract, contract) for contract in selected)

    print(f"   Start with customers on {labels} contracts who pay ${cutoff:,.2f} a month or less.")
    print("   The bill cutoff is the bottom-quarter threshold in the training sample.")
    print(f"   In a separate set of customers, {churn_summary(check_selected)} in this group.")
    print(f"   Among other customers below the same bill cutoff, {churn_summary(check_other)}.")


def main():
    customers = pd.read_csv(DATA, na_values=["?"], skipinitialspace=True)
    customers = customers.loc[:, ~customers.columns.str.endswith("X")].copy()
    customers[MONTHLY_BILL] = pd.to_numeric(customers[MONTHLY_BILL], errors="coerce")
    customers = customers[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes")
    compare_phone_lines(customers)
    find_low_priority(customers)


if __name__ == "__main__":
    main()
