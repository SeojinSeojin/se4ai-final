"""Report historical churn by phone line count and screen low-bill accounts."""

from pathlib import Path

import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
LOW_BILL = 35
RARE_CHURN = 0.05
CONTRACTS = {
    "Month_to_month": "month-to-month",
    "One_year": "one-year",
    "Two_year": "two-year",
}


def phone_line_report(customers):
    phone = customers.loc[
        customers["phoneService"].eq("Yes")
        & customers["multipleLines"].isin(["No", "Yes"])
    ]
    # Rows represent line groups and columns represent churn outcomes.
    counts = confusion_matrix(phone["multipleLines"], phone["churn"], labels=["No", "Yes"])
    totals = counts.sum(axis=1)
    rates = counts[:, 1] / totals
    difference = 100 * (rates[1] - rates[0])
    print("1. Are customers with more phone lines less likely to leave?")
    for index, label in enumerate(["One line", "Multiple lines"]):
        print(f"   {label}: {counts[index, 1]:,} of {totals[index]:,} left ({rates[index]:.1%}).")
    if difference > 0:
        print(f"   No. Multiple-line customers left {difference:.1f} percentage points more often.")
    elif difference < 0:
        print(f"   Yes. Multiple-line customers left {-difference:.1f} percentage points less often.")
    else:
        print("   Both groups left at the same rate.")
    print("   This comparison covers phone subscribers and shows a historical association.")


def promotion_report(customers):
    print("\n2. Which low-paying customers are lowest priority for promotions?")
    print(f"   Low-paying means billed at most ${LOW_BILL} per month.")
    print(f"   We look for groups with a churn rate below {RARE_CHURN:.0%}.")
    low_bill = customers.loc[
        customers["MonthlyCharges-"].le(LOW_BILL)
        & customers["contract"].isin(CONTRACTS)
    ].copy()
    train, check = train_test_split(low_bill, test_size=0.4, random_state=42)
    encoder = OneHotEncoder(handle_unknown="ignore")
    train_contract = encoder.fit_transform(train[["contract"]])
    tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=50, random_state=42)
    tree.fit(train_contract, train["churn"].eq("Yes"))

    check["group"] = tree.apply(encoder.transform(check[["contract"]]))
    train_groups = tree.apply(train_contract)
    train_rates = train["churn"].eq("Yes").groupby(train_groups).mean()
    leaf_by_contract = tree.apply(encoder.transform(pd.DataFrame({"contract": list(CONTRACTS)})))
    candidates = []
    for group, accounts in check.groupby("group"):
        if train_rates.loc[group] >= RARE_CHURN:
            continue
        left = int(accounts["churn"].eq("Yes").sum())
        total = len(accounts)
        upper = binomtest(left, total, alternative="less").proportion_ci().high
        if upper < RARE_CHURN:
            names = [CONTRACTS[key] for key, leaf in zip(CONTRACTS, leaf_by_contract) if leaf == group]
            candidates.append((left / total, names, left, total, upper))

    print("   The figures below come from customers held out when fitting the model.")
    if not candidates:
        print("   No group met the churn cutoff with enough evidence.")
    for rate, names, left, total, upper in sorted(candidates):
        print(f"   {' or '.join(names).capitalize()} contracts: {left:,} of {total:,} left "
              f"({rate:.1%}). The 95% upper estimate is {upper:.1%}.")
    if candidates:
        print("   Put these low-bill accounts last in the retention promotion queue.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    phone_line_report(customers)
    promotion_report(customers)


if __name__ == "__main__":
    main()
