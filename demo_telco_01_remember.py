"""Summarize recorded churn and the customers who stayed."""
import pandas as pd
from sklearn.impute import SimpleImputer

from demo_marketing_01_remember import DATA as MARKETING_DATA

DATA = MARKETING_DATA.with_name("WA_Fn-UseC_-Telco-Customer-Churn.csv")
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
    "tenure_group": "Time as a customer",
    "paymentMethod": "Payment method",
    "paperlessBilling": "Paperless billing",
    "partner": "Partner",
    "dependents": "Dependents",
    "gender": "Gender",
    "SeniorCitizen": "Senior citizen",
    **SERVICES,
}


def display(value):
    return str(value).replace("_", " ")


def print_churn(customers):
    customers = customers.assign(
        tenure_group=pd.cut(
            customers["tenure"], [-1, 12, 24, 48, float("inf")],
            labels=["0–12 months", "13–24 months", "25–48 months", "49+ months"],
        )
    )
    ranked = []
    for field, label in GROUPS.items():
        counts = customers.groupby(field, observed=True)["left"].agg(["sum", "size"])
        for value, (left, total) in counts.iterrows():
            if total >= 100:
                ranked.append((left / total, left, total, label, value))

    print("Which groups have the highest churn rates in the supplied records?")
    print(f"  Overall, {customers['left'].sum():,} of {len(customers):,} customers "
          f"left ({customers['left'].mean():.1%}).")
    print("  The five highest rates among groups of at least 100 customers. "
          "A customer can appear in several groups.")
    for rate, left, total, label, value in sorted(ranked, reverse=True)[:5]:
        if label == "Senior citizen":
            value = "Yes" if value == 1 else "No"
        print(f"  {label} — {display(value)}. {rate:.1%} left ({left:,} of {total:,}).")


def print_loyal_profile(stayed):
    fields = ["contract", *SERVICES]
    typical = SimpleImputer(strategy="most_frequent").fit(stayed[fields]).statistics_
    tenure = SimpleImputer(strategy="median").fit(stayed[["tenure"]]).statistics_[0]

    print("\nWhat does a typical loyal customer look like?")
    print(f"  Here, loyal means recorded as having stayed ({len(stayed):,} customers).")
    print(f"  Median time as a customer is {tenure:g} months.")
    print("  Most common answer for each item, with its share among known answers.")
    for field, value in zip(fields, typical):
        label = "Contract" if field == "contract" else SERVICES[field]
        share = stayed[field].dropna().eq(value).mean()
        print(f"  {label} — {display(value)} ({share:.1%}).")


def main():
    customers = pd.read_csv(DATA, na_values="?").drop_duplicates()
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes")
    # The MOOT header marks tenure as symbolic. Its values represent months.
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    print_churn(customers)
    print_loyal_profile(customers.loc[~customers["left"]])


if __name__ == "__main__":
    main()
