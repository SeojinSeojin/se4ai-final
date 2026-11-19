"""Compare churn by phone lines and identify a low-priority promotion segment."""

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from demo_marketing_01_remember import load_customers


def show_line_churn(customers):
    print("Are customers with more phone lines less likely to leave?")
    for value, label in [("No", "One phone line"), ("Yes", "Multiple phone lines")]:
        left = customers.loc[customers["multipleLines"].eq(value), "left"]
        print(f"- {label} had {left.mean():.1%} churn "
              f"({left.sum():,} of {len(left):,} customers left).")
    print("No. In these records, customers with multiple lines left more often.")
    print("The comparison covers customers with phone service and groups all multiple-line plans together.")


def show_low_priority(customers):
    print("\nWhich customers are lowest priority for retention promotions?")
    contract_months = {"Month_to_month": 1, "One_year": 12, "Two_year": 24}
    customers = customers.assign(contract_months=customers["contract"].map(contract_months))
    train, check = train_test_split(customers, test_size=0.3, random_state=42,
                                    stratify=customers["left"])
    cutoff = train["MonthlyCharges"].quantile(0.25)
    train = train.loc[train["MonthlyCharges"].le(cutoff)].dropna(subset=["contract_months"])
    check = check.loc[check["MonthlyCharges"].le(cutoff)].dropna(subset=["contract_months"])

    tree = DecisionTreeClassifier(max_depth=2, min_samples_leaf=100, random_state=42)
    tree.fit(train[["contract_months"]], train["left"])
    rates = train.groupby(tree.apply(train[["contract_months"]]))["left"].mean()
    best_leaf = rates.idxmin()
    plans = train.loc[tree.apply(train[["contract_months"]]) == best_leaf, "contract"]
    plan_names = {"Month_to_month": "month-to-month", "One_year": "one-year",
                  "Two_year": "two-year"}
    contracts = " or ".join(plan_names[plan] for plan in plans.unique())
    left = check.loc[tree.apply(check[["contract_months"]]) == best_leaf, "left"]

    print(f"Give lowest priority to customers on {contracts} contracts "
          f"who pay ${cutoff:.2f} a month or less.")
    print("That bill cutoff marks the lowest quarter of monthly bills in the records used to find the group.")
    print(f"In a separate set of records, {left.sum():,} of {len(left):,} customers "
          f"in this group left ({left.mean():.1%}), versus {check['left'].mean():.1%} "
          "across low-bill customers with a known contract.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    customers = customers.assign(left=customers["churn"].eq("Yes"))
    show_line_churn(customers)
    show_low_priority(customers)


if __name__ == "__main__":
    main()
