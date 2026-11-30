"""Compare churn by phone lines and find low-priority promotion groups."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from demo_marketing_01_remember import load_customers


def show_line_churn(customers):
    print("1. Are customers with more phone lines less likely to leave?")
    line_groups = {"No": "One phone line", "Yes": "Multiple phone lines",
                   "No_phone_service": "No phone service"}
    rates = customers.groupby("multipleLines")["left"].agg(["mean", "sum", "size"])
    single, multiple = rates.loc[["No", "Yes"], "mean"]
    answer = "Yes" if multiple < single else "No"
    print(f"   {answer}. Multiple-line customers had a "
          f"{100 * abs(multiple - single):.1f} percentage point "
          f"{'lower' if multiple < single else 'higher'} recorded churn rate.")
    for group, label in line_groups.items():
        rate, count, size = rates.loc[group]
        print(f"   {label} — {rate:.1%} left ({count:,.0f} of {size:,.0f}).")
    print("   The comparison reflects recorded departures and does not identify why people left.")


def show_low_priority(customers):
    bill = "MonthlyCharges-"
    cutoff = customers[bill].quantile(0.25)
    low_bills = customers.loc[customers[bill].le(cutoff)].copy()
    low_bills["Time as a customer"] = pd.to_numeric(low_bills["tenure"], errors="coerce")
    contracts = {1: "month-to-month", 12: "one-year", 24: "two-year"}
    low_bills["Contract length"] = low_bills["contract"].map(
        {"Month_to_month": 1, "One_year": 12, "Two_year": 24}
    )
    fields = ["Time as a customer", "Contract length"]
    eligible = low_bills.dropna(subset=fields)
    train, test = train_test_split(
        eligible, test_size=0.30, random_state=42, stratify=eligible["left"]
    )
    model = DecisionTreeClassifier(max_leaf_nodes=5, min_samples_leaf=150, random_state=42)
    model.fit(train[fields], train["left"])
    train_leaves = model.apply(train[fields])
    leaf = train["left"].groupby(train_leaves).mean().idxmin()
    example = train.loc[train_leaves == leaf, fields].iloc[[0]]
    bounds = {}
    contract_lengths = list(contracts)
    for node in model.decision_path(example).indices:
        if node == leaf:
            continue
        field = fields[model.tree_.feature[node]]
        threshold = model.tree_.threshold[node]
        at_most = example[field].iloc[0] <= threshold
        if field == "Contract length":
            contract_lengths = [
                length for length in contract_lengths if (length <= threshold) == at_most
            ]
        else:
            side = "at most" if at_most else "at least"
            bounds[side] = int(threshold) + (not at_most)

    conditions = []
    if len(contract_lengths) < len(contracts):
        labels = " or ".join(contracts[length] for length in contract_lengths)
        conditions.append(f"a {labels} contract")
    conditions.extend(f"{side} {months} months with us" for side, months in bounds.items())

    checked = test.loc[model.apply(test[fields]) == leaf, "left"]
    print("\n2. Who should be last in line for retention promotions?")
    print(f"   Low bills are ${cutoff:,.2f} a month or less, the cutoff for the bottom quarter.")
    print("   Put customers with low bills and " + " and ".join(conditions) + " last.")
    print(f"   In a separate set of records, {checked.sum():,} of {len(checked):,} "
          f"in this group left ({checked.mean():.1%}), compared with "
          f"{test['left'].mean():.1%} across low-bill customers in that set.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes")
    show_line_churn(customers)
    show_low_priority(customers)


if __name__ == "__main__":
    main()
