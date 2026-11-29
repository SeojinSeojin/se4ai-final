"""Summarize the highest monthly bills and churn by household group."""

from pathlib import Path

import pandas as pd
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILL = "MonthlyCharges-"
HOUSEHOLD = ["partner", "dependents"]
ADD_ONS = {
    "onlineSecurity": "online security",
    "onlineBackup": "online backup",
    "deviceProtection": "device protection",
    "techSupport": "tech support",
    "streamingTV": "streaming TV",
    "streamingMovies": "streaming movies",
}


def describe_services(customer):
    phone = {"Yes": "phone", "No": "no phone service"}.get(
        customer["phoneService"], "phone service unknown"
    )
    if customer["phoneService"] == "Yes":
        lines = {"Yes": "multiple lines", "No": "single line"}.get(
            customer["multipleLines"], "line count unknown"
        )
        phone = f"{phone} ({lines})"
    internet = {
        "DSL": "DSL internet",
        "Fiber_optic": "fiber-optic internet",
        "No": "no internet service",
    }.get(customer["internetService"], "internet service unknown")
    services = [phone, internet]
    services.extend(label for column, label in ADD_ONS.items() if customer[column] == "Yes")
    unknown = [label for column, label in ADD_ONS.items() if pd.isna(customer[column])]
    if unknown:
        services.append(f"unknown add-on status for {', '.join(unknown)}")
    return ", ".join(services)


def print_highest_bills(customers):
    print("Which customers pay the highest monthly bills?")
    highest = customers.dropna(subset=[BILL]).nlargest(10, BILL, keep="all")
    if highest.empty:
        print("No monthly bills are recorded.")
        return
    print("Top 10 by monthly charge, including anyone tied at the cutoff.")
    for customer in highest.to_dict("records"):
        print(f"  {customer['customerID']} | ${customer[BILL]:,.2f}/month | "
              f"{describe_services(customer)}")


def print_household_churn(customers):
    print("\nHow does churn differ by partner and dependent status?")
    cohort = customers[HOUSEHOLD + ["churn"]].dropna()
    cohort = cohort.loc[cohort.isin(["Yes", "No"]).all(axis=1)]
    excluded = len(customers) - len(cohort)
    if excluded:
        print(f"Excluded {excluded:,} customers without a known household status or churn outcome.")
    if cohort.empty:
        print("No customers have complete household and churn records.")
        return

    # A depth-two tree can split on both yes/no household fields.
    features = cohort[HOUSEHOLD].eq("Yes")
    outcome = cohort["churn"].eq("Yes")
    model = DecisionTreeClassifier(max_depth=2, random_state=0).fit(features, outcome)
    probabilities = model.predict_proba(features)
    churn_class = list(model.classes_).index(True) if True in model.classes_ else None
    results = cohort.assign(
        churned=outcome,
        estimated_risk=probabilities[:, churn_class] if churn_class is not None else 0.0,
    )
    groups = results.groupby(HOUSEHOLD).agg(
        customers=("churned", "size"),
        churned=("churned", "sum"),
        estimated_risk=("estimated_risk", "mean"),
    )
    groups["observed_rate"] = groups["churned"] / groups["customers"]
    groups = groups.sort_values("observed_rate", ascending=False)
    print("  Partner | Dependents | Observed churn | Estimated risk from household status")
    for (partner, dependents), row in groups.iterrows():
        print(f"  {partner:7} | {dependents:10} | {row.observed_rate:5.1%} "
              f"({row.churned:,.0f} of {row.customers:,.0f}) | {row.estimated_risk:.1%}")

    if len(groups) > 1:
        high, low = groups.iloc[0], groups.iloc[-1]
        gap = 100 * (high.observed_rate - low.observed_rate)
        if gap:
            print(f"The highest and lowest observed rates were {gap:.1f} percentage "
                  "points apart. The table is ordered from highest to lowest.")
    print("The estimates describe this customer history. Other factors, such as "
          "contract type and tenure, may contribute to the differences.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers[BILL] = pd.to_numeric(customers[BILL], errors="coerce")
    print_highest_bills(customers)
    print_household_churn(customers)


if __name__ == "__main__":
    main()
