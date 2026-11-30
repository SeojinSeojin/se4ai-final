"""Compare churn by phone lines and find low-priority retention accounts."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from demo_marketing_01_remember import load_customers


def report_lines(customers):
    print("Are customers with more phone lines less likely to leave?")
    labels = {"No": "One line", "Yes": "Multiple lines", "No_phone_service": "No phone service"}
    rates = customers.groupby("multipleLines")["left"].agg(["mean", "sum", "size"])
    for value, label in labels.items():
        rate = rates.loc[value]
        print(f"  {label}: {rate['mean']:.1%} left ({rate['sum']:,.0f} of {rate['size']:,.0f}).")
    gap = 100 * (rates.loc["Yes", "mean"] - rates.loc["No", "mean"])
    direction = "higher" if gap >= 0 else "lower"
    answer = "No." if gap >= 0 else "Yes, in this snapshot."
    print(f"  {answer} Multiple-line customers had {abs(gap):.1f} percentage points {direction} churn "
          "than single-line customers. These are observed rates.")


def report_low_priority(customers):
    bill = "MonthlyCharges-"
    cutoff = customers[bill].quantile(0.25)
    low = customers.loc[customers[bill].le(cutoff)].dropna(subset=["contract"]).copy()
    low["months"] = pd.to_numeric(low["tenure"], errors="coerce")
    low = low.dropna(subset=["months"])
    features = low[["months"]].assign(**{
        "on a fixed-term contract": low["contract"].isin(["One_year", "Two_year"])
    })
    train, check = train_test_split(low.index, test_size=0.35, random_state=42,
                                    stratify=low["left"])
    tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=0.15, random_state=42)
    tree.fit(features.loc[train], low.loc[train, "left"])
    training_leaves = tree.apply(features.loc[train])
    leaf = low.loc[train, "left"].groupby(training_leaves).mean().idxmin()
    group = low.loc[tree.apply(features) == leaf]
    validation = group.loc[group.index.isin(check), "left"]

    print("\nWhich low-paying customers are lowest priority for retention promotions?")
    print(f"  Low-paying means a monthly bill of ${cutoff:.2f} or less "
          "(the bottom quarter of recorded bills, including ties).")
    row = features.loc[[group.index[0]]]
    conditions = []
    for node in tree.decision_path(row).indices:
        if node == leaf:
            continue
        column = features.columns[tree.tree_.feature[node]]
        threshold = tree.tree_.threshold[node]
        below = row.iloc[0][column] <= threshold
        if column == "months":
            conditions.append(f"{'at most' if below else 'more than'} {int(threshold)} months with us")
        else:
            conditions.append("a month-to-month contract" if below else "a fixed-term contract")
    profile = " and ".join(conditions) or "any contract or tenure"
    print(f"  Look for low-paying customers with {profile}.")
    print(f"  In the records held back from model training, {validation.sum():,} of "
          f"{len(validation):,} matching customers left ({validation.mean():.1%}), "
          f"versus {customers['left'].mean():.1%} across the full file.")
    current = group.loc[~group["left"]].sort_values([bill, "customerID"])
    print(f"  {len(current):,} matching customers were recorded as staying. "
          "Here are up to five with the lowest bills:")
    for _, customer in current.head().iterrows():
        print(f"    {customer['customerID']} | ${customer[bill]:.2f}/month")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes")
    report_lines(customers)
    report_low_priority(customers)


if __name__ == "__main__":
    main()
