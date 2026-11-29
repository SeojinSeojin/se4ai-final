"""Compare churn by phone line count and find a low-priority promotion group."""

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from demo_marketing_01_remember import load_customers
from demo_telco_01_remember import readable


BILL = "MonthlyCharges-"
CONTRACT_MONTHS = {"Month_to_month": 1, "One_year": 12, "Two_year": 24}


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes")

    print("1. Are customers with multiple phone lines less likely to leave?")
    rates = customers.groupby("multipleLines")["left"].mean()
    if rates["Yes"] < rates["No"]:
        print("Yes. Customers with multiple lines left less often in these records.")
    elif rates["Yes"] > rates["No"]:
        print("No. Customers with multiple lines left more often in these records.")
    else:
        print("No. The two groups left at the same rate in these records.")
    for value, label in (("Yes", "Multiple lines"), ("No", "One line"),
                         ("No_phone_service", "No phone service")):
        left = customers.loc[customers["multipleLines"].eq(value), "left"]
        print(f"  {label}: {left.mean():.1%} ({left.sum():,} of {len(left):,} left)")
    print("These figures compare recorded groups. Other differences, such as contract "
          "length, could account for the gap.")

    print("\n2. Which low-paying customers are the lowest priority for retention offers?")
    customers["contract_months"] = customers["contract"].map(CONTRACT_MONTHS)
    known = customers.dropna(subset=[BILL, "contract_months"])
    train, test = train_test_split(
        known, test_size=0.25, random_state=42, stratify=known["left"]
    )
    cutoff = train[BILL].quantile(0.25)
    train = train.loc[train[BILL].le(cutoff)]
    test = test.loc[test[BILL].le(cutoff)]

    features = ["contract_months"]
    model = DecisionTreeClassifier(max_depth=2, min_samples_leaf=0.10, random_state=42)
    model.fit(train[features], train["left"])
    leaf = train.groupby(model.apply(train[features]))["left"].mean().idxmin()
    left = test.loc[model.apply(test[features]) == leaf, "left"]
    contracts = known[["contract", *features]].drop_duplicates()
    selected = contracts.loc[model.apply(contracts[features]) == leaf, "contract"]
    labels = ", ".join(readable(contract).lower().replace(" year", "-year")
                       for contract in selected)
    print(f"Put customers on {labels} contracts who pay ${cutoff:,.2f} a month "
          "or less at the bottom of the retention-offer list.")
    print("The bill cutoff is the lowest-quarter threshold in the records used "
          "to find the group.")
    print(f"In a separate check, {left.sum():,} of {len(left):,} customers in this "
          f"group left ({left.mean():.1%}), versus {test['left'].mean():.1%} "
          f"across all {len(test):,} low-bill customers checked.")


if __name__ == "__main__":
    main()
