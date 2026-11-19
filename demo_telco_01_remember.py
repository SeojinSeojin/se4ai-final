"""Summarize observed churn and the customers who stayed in the Telco CSV."""

from pathlib import Path

import pandas as pd
from sklearn.preprocessing import OneHotEncoder


DATA_PATH = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
MIN_GROUP_SIZE = 100
TENURE_BANDS = ["0–6 months", "7–12 months", "13–24 months",
                "25–48 months", "49+ months"]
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
    "tenure_band": "Tenure",
    **SERVICES,
    "gender": "Gender",
    "SeniorCitizen": "Senior citizen",
    "partner": "Has a partner",
    "dependents": "Has dependents",
    "paperlessBilling": "Paperless billing",
    "paymentMethod": "Payment method",
}


def read_snapshot():
    customers = pd.read_csv(DATA_PATH, dtype=str, na_values=["?"])
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    for header in customers:
        if header[0].isupper():
            customers[header] = pd.to_numeric(customers[header], errors="coerce")
    customers = customers.rename(columns=lambda header: header.rstrip("+-"))
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    # The CSV stores tenure as a symbolic column, but its values represent months.
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    customers["tenure_band"] = pd.cut(
        customers["tenure"], [-1, 6, 12, 24, 48, float("inf")], labels=TENURE_BANDS
    )
    customers["left"] = customers["churn"].eq("Yes")
    return customers


def display_value(column, value):
    if column == "SeniorCitizen":
        return {0: "No", 1: "Yes"}.get(value, str(value))
    if column == "internetService" and value == "No":
        return "No internet service"
    return str(value).replace("_", " ")


def churn_groups(customers, columns):
    totals = customers.groupby(columns, observed=True)["left"].agg(
        churned="sum", total="size"
    )
    totals = totals.loc[totals["total"] >= MIN_GROUP_SIZE].reset_index()
    totals["rate"] = totals["churned"] / totals["total"]
    totals["group"] = [
        " / ".join(f"{GROUPS[col]}: {display_value(col, value)}"
                   for col, value in zip(columns, row))
        for row in totals[columns].itertuples(index=False, name=None)
    ]
    return totals[["group", "churned", "total", "rate"]]


def print_highest(groups, limit):
    ranked = groups.sort_values(["rate", "total", "group"], ascending=[False, False, True])
    for row in ranked.head(limit).itertuples(index=False):
        print(f"  {row.group} — {row.rate:.1%} ({row.churned:,} of {row.total:,} left)")


def typical_category(customers, column):
    values = customers[[column]].dropna()
    if values.empty:
        return "No reported values"
    encoder = OneHotEncoder()
    indicators = encoder.fit_transform(values)
    shares = indicators.mean(axis=0).A1
    most_common = shares.argmax()
    value = display_value(column, encoder.categories_[0][most_common])
    return f"{value} ({shares[most_common]:.1%})"


def main():
    customers = read_snapshot()
    stayed = customers.loc[~customers["left"]]

    print("1. Which groups have the highest churn rates in this snapshot?")
    print(f"Overall, {customers['left'].mean():.1%} left "
          f"({customers['left'].sum():,} of {len(customers):,} customers).")
    print(f"Highest observed rates among groups of at least {MIN_GROUP_SIZE} customers.")
    print("Customers can appear in more than one group.")
    print("\nBy individual customer, service, or billing characteristic")
    print_highest(pd.concat([churn_groups(customers, [col]) for col in GROUPS]), 8)
    print("\nBy contract and time with the company")
    print_highest(churn_groups(customers, ["contract", "tenure_band"]), 5)

    print("\n2. What does a typical loyal customer look like?")
    print(f"Here, loyal means the customer stayed in this snapshot ({len(stayed):,} customers).")
    print(f"  Most common contract — {typical_category(stayed, 'contract')}")
    print(f"  Median time with the company — {stayed['tenure'].median():g} months")
    print("  Most common service choices among customers who stayed:")
    for column in ("phoneService", "internetService"):
        print(f"    {SERVICES[column]} — {typical_category(stayed, column)}")
    phone = stayed.loc[stayed["phoneService"].eq("Yes")]
    print(f"    {SERVICES['multipleLines']} among phone customers — "
          f"{typical_category(phone, 'multipleLines')}")
    internet = stayed.loc[stayed["internetService"].isin(["DSL", "Fiber_optic"])]
    print("  Most common add-on choices among internet customers who stayed:")
    for column in list(SERVICES)[3:]:
        print(f"    {SERVICES[column]} — {typical_category(internet, column)}")


if __name__ == "__main__":
    main()
