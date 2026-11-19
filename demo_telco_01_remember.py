"""Summarize observed churn and describe customers who stayed."""
from pathlib import Path

import pandas as pd

from demo_marketing_05_blame import show_pattern


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
SERVICES = {
    "phoneService": "Phone service",
    "multipleLines": "Multiple phone lines",
    "internetService": "Internet service",
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}


def readable(value):
    return value.replace("_", " ")


def main():
    columns = ["churn", "contract", "tenure", *SERVICES]
    customers = pd.read_csv(DATA, usecols=columns, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    # Tenure is marked symbolic in this file but its values represent months.
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    customers["left"] = customers["churn"].eq("Yes")

    print("1. Which groups have the highest churn rates in this dataset?")
    print(f"Overall, {customers['left'].sum():,} of {len(customers):,} customers "
          f"left ({customers['left'].mean():.1%}).")
    tenure_band = pd.cut(
        customers["tenure"], [-1, 12, 24, float("inf")],
        labels=["0–12 months", "13–24 months", "25+ months"],
    )
    groups = customers.groupby(
        ["contract", tenure_band, "internetService"], observed=True
    )["left"].agg(rate="mean", churned="sum", total="size")
    leaders = groups.loc[groups["total"].ge(100)].sort_values(
        ["rate", "total"], ascending=False
    ).head(5)
    print("Highest observed rates among groups of at least 100 customers "
          "with known contract, tenure and internet service:")
    for (contract, tenure, internet), row in leaders.iterrows():
        print(f"  {readable(contract).capitalize()}, {tenure}, "
              f"{readable(internet)} — {row.rate:.1%} "
              f"({row.churned:,.0f} of {row.total:,.0f} left)")
    print("\nTenure check using a decision tree:")
    show_pattern(customers, "left", {"tenure": "customer tenure in months"}, "left")

    print("\n2. What does a typical loyal customer look like?")
    stayed = customers.loc[~customers["left"]]
    print(f"Here, loyal means the customer stayed in this snapshot "
          f"({len(stayed):,} customers).")
    print(f"  Typical tenure (median) — {stayed['tenure'].median():g} months")
    print("  Most common contract and service choices, among known answers:")
    for column, label in {"contract": "Contract", **SERVICES}.items():
        shares = stayed[column].value_counts(normalize=True)
        if not shares.empty:
            print(f"  {label} — {readable(shares.index[0])} ({shares.iloc[0]:.1%})")


if __name__ == "__main__":
    main()
