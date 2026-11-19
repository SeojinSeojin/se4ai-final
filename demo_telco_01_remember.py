"""Describe observed churn and customers who stayed in the Telco snapshot."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier, DummyRegressor


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_GROUP_SIZE = 100
GROUP_LABELS = {
    "contract": "Contract",
    "tenureGroup": "Time with us",
    "internetService": "Internet service",
    "paymentMethod": "Payment method",
    "paperlessBilling": "Paperless billing",
    "gender": "Gender",
    "SeniorCitizen": "Senior citizen",
    "partner": "Partner",
    "dependents": "Dependents",
    "phoneService": "Phone service",
    "multipleLines": "Multiple phone lines",
    "onlineSecurity": "Online security",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "techSupport": "Tech support",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}
INTERNET_ADD_ONS = (
    "onlineSecurity", "onlineBackup", "deviceProtection", "techSupport",
    "streamingTV", "streamingMovies",
)


def load_customers():
    customers = pd.read_csv(DATA, dtype=str, na_values=["?"], skipinitialspace=True)
    customers = customers.loc[:, ~customers.columns.str.endswith("X")].copy()
    for name in customers.columns:
        if name[0].isupper() or name == "tenure":
            # Tenure is recorded in months despite its lowercase MOOT header.
            customers[name] = pd.to_numeric(customers[name], errors="coerce")
        else:
            customers[name] = customers[name].str.strip().replace("", np.nan)
    return customers.loc[customers["churn"].isin(["Yes", "No"])].copy()


def display_value(column, value):
    if column == "SeniorCitizen":
        return {0: "No", 1: "Yes"}.get(value, str(value))
    return str(value).replace("_", " ")


def print_churn_groups(customers):
    customers["left"] = customers["churn"].eq("Yes")
    customers["tenureGroup"] = pd.cut(
        customers["tenure"],
        bins=[-1, 12, 24, 48, np.inf],
        labels=["0–12 months", "13–24 months", "25–48 months", "49+ months"],
    )
    groups = []
    for column, label in GROUP_LABELS.items():
        summary = customers.groupby(column, observed=True)["left"].agg(["sum", "size"])
        for value, (left, size) in summary.iterrows():
            if size >= MIN_GROUP_SIZE:
                groups.append((left / size, size, left, label, display_value(column, value)))

    print("Which groups had the highest churn in this snapshot?")
    left = customers["left"]
    print(f"Overall, {left.mean():.1%} left ({left.sum():,} of {len(left):,} customers).")
    print(f"Highest observed rates among groups with at least {MIN_GROUP_SIZE} customers:")
    for rate, size, count, label, value in sorted(groups, reverse=True)[:5]:
        print(f"  {label} — {value}: {rate:.1%} ({count:,} of {size:,} left)")
    print("Groups can overlap, so the same customer can appear in several rows.")


def print_most_common(customers, column):
    values = customers[column].dropna()
    if values.empty:
        print(f"  {GROUP_LABELS[column]} — no recorded values")
        return
    # A constant model learns the most common answer for this profile item.
    model = DummyClassifier(strategy="most_frequent")
    model.fit(np.zeros((len(values), 1)), values)
    typical = model.predict([[0]])[0]
    print(f"  {GROUP_LABELS[column]} — {display_value(column, typical)} "
          f"({values.eq(typical).mean():.1%})")


def print_loyal_profile(loyal):
    print("\nWhat does a typical customer who stayed look like?")
    print(f"Here, ‘stayed’ means the customer was recorded as not having left "
          f"({len(loyal):,} customers).")
    print("Most common contract and services among customers with recorded answers:")
    for column in ("contract", "phoneService", "internetService"):
        print_most_common(loyal, column)

    tenure = loyal["tenure"].dropna()
    if not tenure.empty:
        model = DummyRegressor(strategy="median")
        model.fit(np.zeros((len(tenure), 1)), tenure)
        print(f"  Typical time with us — {model.predict([[0]])[0]:g} months (median)")

    print("Among those with phone service:")
    print_most_common(loyal.loc[loyal["phoneService"].eq("Yes")], "multipleLines")
    print("Among those with internet service:")
    has_internet = loyal["internetService"].notna() & loyal["internetService"].ne("No")
    for column in INTERNET_ADD_ONS:
        print_most_common(loyal.loc[has_internet], column)
    print("Each line describes one characteristic. Customers may have different combinations.")


def main():
    customers = load_customers()
    print_churn_groups(customers)
    print_loyal_profile(customers.loc[customers["churn"].eq("No")])


if __name__ == "__main__":
    main()
