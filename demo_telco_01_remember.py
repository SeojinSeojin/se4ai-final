"""Summarize observed churn and describe customers who stayed."""

import pandas as pd
from sklearn.impute import SimpleImputer

from demo_marketing_01_remember import DATA as MARKETING_DATA
from demo_marketing_03_certify import compare


DATA = MARKETING_DATA.with_name("WA_Fn-UseC_-Telco-Customer-Churn.csv")
MIN_GROUP_SIZE = 100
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
GROUPS = {
    "contract": "Contract",
    "Tenure band": "Time as a customer",
    "paymentMethod": "Payment method",
    "paperlessBilling": "Paperless billing",
    "SeniorCitizen": "Senior citizen",
    "gender": "Gender",
    "partner": "Has a partner",
    "dependents": "Has dependents",
    **SERVICES,
}


def display(value):
    return str(value).replace("_", " ")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["Left"] = customers["churn"].eq("Yes").astype(int)
    # The file marks tenure as symbolic, but its values represent months.
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    customers["Tenure band"] = pd.cut(
        customers["tenure"], [-1, 12, 24, 48, float("inf")],
        labels=["0–12 months", "13–24 months", "25–48 months", "49+ months"],
    )
    customers["SeniorCitizen"] = customers["SeniorCitizen"].map({0: "No", 1: "Yes"})

    print("Which customer groups had the highest churn in the supplied snapshot?")
    print(f"Overall, {customers['Left'].sum():,} of {len(customers):,} customers "
          f"left ({customers['Left'].mean():.1%}).")
    segments = []
    for field, label in GROUPS.items():
        counts = customers.groupby(field, observed=True)["Left"].agg(["sum", "size"])
        for value, (left, total) in counts.iterrows():
            if total >= MIN_GROUP_SIZE:
                segments.append((left / total, total, left, label, display(value)))

    print(f"Top five groups with at least {MIN_GROUP_SIZE} customers. Groups can overlap.")
    for rate, total, left, label, value in sorted(segments, reverse=True)[:5]:
        print(f"  {label} — {value}: {rate:.1%} ({left:,} of {total:,} left).")

    monthly = customers.loc[customers["contract"].eq("Month_to_month"), ["Left"]]
    fixed = customers.loc[customers["contract"].isin(["One_year", "Two_year"]), ["Left"]]
    if not monthly.empty and not fixed.empty:
        print("\nMonth-to-month customers compared with one- and two-year contract customers")
        compare(monthly, fixed, ["Churn rate"], rates=True)

    stayed = customers.loc[customers["Left"].eq(0)]
    print("\nWhat does a typical loyal customer look like?")
    print(f"Here, loyal means the {len(stayed):,} customers who stayed in this snapshot.")
    print(f"  Median time as a customer: {stayed['tenure'].median():g} months.")
    print("  Most common contract and service choices among customers with known values")
    for field, label in {"contract": "Contract", **SERVICES}.items():
        known = stayed[[field]].dropna()
        if not known.empty:
            most_common = SimpleImputer(strategy="most_frequent").fit(known).statistics_[0]
            share = known[field].eq(most_common).mean()
            print(f"    {label} — {display(most_common)} ({share:.1%}).")


if __name__ == "__main__":
    main()
