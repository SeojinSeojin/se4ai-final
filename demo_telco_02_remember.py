"""Identify the highest monthly bills and compare churn by household."""

import pandas as pd

from demo_marketing_01_remember import load_customers
from demo_telco_01_remember import SERVICES


SERVICE_LABELS = {
    **SERVICES,
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}
HOUSEHOLD_LABELS = {
    (False, False): "No partner or dependents",
    (False, True): "Dependents only",
    (True, False): "Partner only",
    (True, True): "Partner and dependents",
}


def report_bills(customers):
    highest = customers.nlargest(10, "MonthlyCharges-", keep="all")
    print("Which customers have the highest monthly bills?")
    print("Top 10 recorded monthly bills across all accounts, including any ties.")
    for _, customer in highest.iterrows():
        services = [
            label for column, label in SERVICE_LABELS.items()
            if column != "internetService" and customer[column] == "Yes"
        ]
        internet = customer["internetService"]
        if isinstance(internet, str) and internet != "No":
            services.append(f"{internet.replace('_', ' ')} internet")
        unknown = [label for column, label in SERVICE_LABELS.items()
                   if pd.isna(customer[column])]
        details = ", ".join(services) or "No active services recorded"
        if unknown:
            details += f" (unknown: {', '.join(unknown)})"
        print(f"  {customer['customerID']} | ${customer['MonthlyCharges-']:.2f}/month | {details}")


def report_household_churn(customers):
    columns = ["partner", "dependents", "churn"]
    known = customers.loc[customers[columns].isin(["Yes", "No"]).all(axis=1), columns]
    features = known[columns[:2]].eq("Yes")
    churn = known["churn"].eq("Yes")

    print("\nHow does churn differ by partner and dependent status?")
    print("Share who left in this snapshot among customers with all three answers recorded.")
    groups = features.assign(churn=churn).groupby(columns[:2])
    rates = groups["churn"].agg(["sum", "size", "mean"])
    for household, rate in rates.iterrows():
        print(f"  {HOUSEHOLD_LABELS[household]} | "
              f"{rate['mean']:.1%} left ({rate['sum']:,.0f} of {rate['size']:,.0f})")
    highest = rates["mean"].idxmax()
    lowest = rates["mean"].idxmin()
    gap = 100 * (rates.loc[highest, "mean"] - rates.loc[lowest, "mean"])
    print(f"  {HOUSEHOLD_LABELS[highest]} had the highest observed churn. "
          f"The gap to the lowest group ({HOUSEHOLD_LABELS[lowest].lower()}) "
          f"was {gap:.1f} percentage points.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    report_bills(customers)
    report_household_churn(customers)


if __name__ == "__main__":
    main()
