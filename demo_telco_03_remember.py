"""Compare churn by phone line status and identify a low-priority group."""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from demo_marketing_01_remember import load_customers
from demo_telco_01_remember import TELCO_DATA


def line_churn(customers):
    print("Are customers with more phone lines less likely to leave?")
    rates = {}
    for status, label in [
        ("No", "One phone line"),
        ("Yes", "Multiple phone lines"),
        ("No_phone_service", "No phone service"),
    ]:
        left = customers.loc[customers["multipleLines"].eq(status), "churn"].eq("Yes")
        rates[status] = left.mean()
        print(f"  {label}: {left.mean():.1%} ({left.sum():,} of {len(left):,} left).")

    gap = 100 * (rates["Yes"] - rates["No"])
    direction = "higher" if gap > 0 else "lower"
    if gap:
        print(f"Multiple-line customers had {abs(gap):.1f} percentage points {direction} churn.")
    else:
        print("One-line and multiple-line customers had the same churn rate.")
    print("These figures describe past churn. Other differences between the groups may explain the gap.")


def low_priority(customers):
    cutoff = customers["MonthlyCharges"].quantile(0.25)
    cheap = customers.loc[customers["MonthlyCharges"].le(cutoff)].copy()
    # Use contract type alone to keep the outreach rule easy to apply.
    contracts = cheap["contract"].fillna("Unknown")
    features = pd.get_dummies(contracts)
    left = cheap["churn"].eq("Yes")
    train, check = train_test_split(cheap.index, test_size=0.30, random_state=42, stratify=left)
    tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=100, random_state=42)
    tree.fit(features.loc[train], left.loc[train])
    risk = pd.Series(tree.predict_proba(features)[:, 1], index=cheap.index)
    group = cheap.loc[risk.eq(risk.min())]
    checked = left.loc[check.intersection(group.index)]
    contract_names = ", ".join(contracts.loc[group.index].unique()).replace("_", " ").lower()

    print("\nWhich customers should be last in line for retention promotions?")
    print(f"Start with {contract_names} contract customers who pay ${cutoff:.2f} per month or less.")
    print("That bill cutoff is the lowest quarter of monthly charges, including ties.")
    print(f"  {len(group):,} historical accounts fit this rule.")
    print(f"  In records set aside to check the rule, {checked.sum():,} of "
          f"{len(checked):,} left ({checked.mean():.1%}).")
    examples = group.loc[group["churn"].eq("No")].nsmallest(5, "MonthlyCharges")
    print("  Example accounts that stayed, starting with the lowest bills:")
    for account in examples.itertuples(index=False):
        print(f"    {account.customerID} (${account.MonthlyCharges:.2f}/month)")


def main():
    customers = load_customers(TELCO_DATA)
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    line_churn(customers)
    low_priority(customers)


if __name__ == "__main__":
    main()
