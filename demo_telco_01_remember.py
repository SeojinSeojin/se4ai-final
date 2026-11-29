"""Summarize observed churn and describe customers who stayed."""

import pandas as pd

from demo_marketing_01_remember import load_customers
from demo_marketing_05_blame import describe_pattern


GROUPS = {
    "contract": "Contract",
    "tenure_band": "Time as a customer",
    "internetService": "Internet",
    "techSupport": "Tech support",
    "onlineSecurity": "Online security",
    "paymentMethod": "Payment",
}
SERVICES = {
    "phoneService": "Phone service",
    "multipleLines": "Multiple phone lines",
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}


def readable(value):
    return value.replace("_", " ").replace("Month to month", "Month-to-month")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes")
    # The source header treats tenure as symbolic. Convert it explicitly for time summaries.
    customers["months"] = pd.to_numeric(customers["tenure"], errors="coerce")
    customers["tenure_band"] = pd.cut(
        customers["months"], [-1, 12, 24, 48, float("inf")],
        labels=["0–12 months", "13–24 months", "25–48 months", "49+ months"],
    )

    print("1. Which groups have the highest churn rates?")
    print(f"In this snapshot, {customers['left'].sum():,} of {len(customers):,} "
          f"customers left ({customers['left'].mean():.1%}).")
    print("Highest observed rates across the contract, tenure, service and payment groups below.")
    print("Customers can appear in more than one group.")
    rates = pd.concat(
        [customers.groupby(column, observed=True)["left"].agg(["sum", "size", "mean"])
         .rename(index=lambda value: f"{label} — {readable(value)}")
         for column, label in GROUPS.items()]
    )
    for name, churned, count, rate in rates.sort_values("mean", ascending=False).head(6).itertuples():
        print(f"  {name}: {rate:.1%} ({churned:,} of {count:,} left)")

    known_tenure = customers.dropna(subset=["months"])
    print("\nChecking where churn is concentrated by time as a customer:")
    describe_pattern(known_tenure, known_tenure["left"], {"months": "months as a customer"}, "left")

    stayed = customers.loc[~customers["left"]]
    print("\n2. What does a typical customer who stayed look like?")
    print(f"Among {len(stayed):,} customers who stayed, median tenure was "
          f"{stayed['months'].median():g} months.")
    for column, label in (("contract", "Contracts"), ("internetService", "Internet")):
        shares = stayed[column].value_counts(normalize=True)
        details = ", ".join(
            f"{'no internet' if value == 'No' else readable(value)} ({share:.0%})"
            for value, share in shares.items()
        )
        print(f"  {label}: {details}.")
    print("  Share of customers who stayed with each service:")
    for column, label in SERVICES.items():
        share = stayed[column].dropna().eq("Yes").mean()
        print(f"    {label}: {share:.0%}")


if __name__ == "__main__":
    main()
