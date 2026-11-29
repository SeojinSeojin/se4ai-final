"""Answer two retention questions using the Telco customer snapshot."""

from pathlib import Path

import pandas as pd
from scipy.stats import binomtest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY_BILL = "MonthlyCharges-"
CONTRACT_NAMES = {
    "Month_to_month": "month-to-month",
    "One_year": "one-year",
    "Two_year": "two-year",
}


def churn_summary(group):
    left = int(group["left"].sum())
    return f"{left / len(group):.1%} ({left:,} of {len(group):,})"


def compare_lines(customers):
    phone = customers.loc[
        customers["phoneService"].eq("Yes") & customers["multipleLines"].isin(["No", "Yes"])
    ]
    single = phone.loc[phone["multipleLines"].eq("No")]
    multiple = phone.loc[phone["multipleLines"].eq("Yes")]

    print("Are customers with more lines less likely to switch?")
    print(f"  No. In this snapshot, {churn_summary(single)} of single-line customers left.")
    print(f"  Among customers with multiple lines, {churn_summary(multiple)} left.")

    # Standardize both predictions to the same mix of observed customer characteristics.
    categories = ["multipleLines", "contract", "internetService"]
    features = categories + ["tenure"]
    complete = phone.dropna(subset=features)
    model = make_pipeline(
        ColumnTransformer([
            ("categories", OneHotEncoder(handle_unknown="ignore"), categories),
            ("tenure", StandardScaler(), ["tenure"]),
        ]),
        LogisticRegression(max_iter=1000),
    )
    model.fit(complete[features], complete["left"])
    single_rate, multiple_rate = (
        model.predict_proba(complete[features].assign(multipleLines=lines))[:, 1].mean()
        for lines in ("No", "Yes")
    )
    lower_risk_group = "multiple-line" if multiple_rate < single_rate else "single-line"
    print("  Customers without phone service are excluded. The data records one line")
    print("  versus multiple lines and whether the customer left.")
    print("  Comparing the same mix of contract terms, internet services, and time")
    print(f"  as a customer, the model estimates {single_rate:.1%} for one line and")
    print(f"  {multiple_rate:.1%} for multiple lines. The {lower_risk_group} group has")
    print("  the lower adjusted estimate. These comparisons measure association only.")


def identify_low_priority(customers):
    billed = customers.dropna(subset=[MONTHLY_BILL])
    cutoff = billed[MONTHLY_BILL].quantile(0.25)
    low_bill = billed.loc[billed[MONTHLY_BILL].le(cutoff)]
    groups = list(low_bill.groupby("contract"))

    print("\nWhich low-paying customers are the lowest priority for promotions?")
    print(f"  Low-paying means a monthly bill of ${cutoff:.2f} or less, the bottom quarter cutoff.")
    contract, lowest = min(groups, key=lambda item: item[1]["left"].mean())
    left = int(lowest["left"].sum())
    interval = binomtest(left, len(lowest)).proportion_ci(method="wilson")
    print(f"  Put customers on {CONTRACT_NAMES[contract]} contracts who meet that bill")
    print(f"  cutoff last for retention promotions. In this group, {churn_summary(lowest)} left")
    print(f"  (95% confidence interval {interval.low:.1%} to {interval.high:.1%}).")
    print("  Churn among other customers with similarly low bills:")
    for other_contract, group in groups:
        if other_contract != contract:
            print(f"    {CONTRACT_NAMES[other_contract].capitalize()} contracts: {churn_summary(group)}")
    print(f"  Across all customers, {churn_summary(customers)} left.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes")
    compare_lines(customers)
    identify_low_priority(customers)


if __name__ == "__main__":
    main()
