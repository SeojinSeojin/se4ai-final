"""Report the highest monthly bills and observed churn by household group."""

from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
ADD_ONS = {
    "onlineSecurity": "online security",
    "onlineBackup": "online backup",
    "deviceProtection": "device protection",
    "techSupport": "tech support",
    "streamingTV": "streaming TV",
    "streamingMovies": "streaming movies",
}


def describe_services(customer):
    phone = customer["phoneService"]
    if phone == "Yes":
        lines = customer["multipleLines"]
        phone_description = {
            "Yes": "multiple phone lines",
            "No": "one phone line",
        }.get(lines, "phone service (line count unknown)")
    elif phone == "No":
        phone_description = "no phone service"
    else:
        phone_description = "phone service unknown"

    internet = customer["internetService"]
    internet_description = {
        "No": "no internet service",
        "DSL": "DSL internet",
        "Fiber_optic": "fiber-optic internet",
    }.get(internet, "internet service unknown")
    services = [phone_description, internet_description]
    services.extend(label for column, label in ADD_ONS.items() if customer[column] == "Yes")
    if customer[list(ADD_ONS)].isna().any():
        services.append("some add-on information missing")
    return ", ".join(services)


def report_bills(customers):
    print("Which customers pay the most each month?")
    print("The five highest monthly bills, including anyone tied for fifth")
    highest = customers.dropna(subset=["MonthlyCharges-"]).nlargest(
        5, "MonthlyCharges-", keep="all"
    )
    for _, customer in highest.iterrows():
        print(
            f"  {customer['customerID']} pays ${customer['MonthlyCharges-']:,.2f}/month"
            f" for {describe_services(customer)}."
        )


def report_churn(customers):
    print("\nHow does churn differ by partner and dependent status?")
    print("Share of customers in each group recorded as having left")
    columns = ["partner", "dependents", "churn"]
    known = customers[columns].isin(["Yes", "No"]).all(axis=1)
    rates = []
    for (partner, dependents), group in customers.loc[known].groupby(columns[:2]):
        # Fit a baseline for each group so its probability is the observed churn share.
        features = group[columns[:2]]
        left = group["churn"].eq("Yes")
        baseline = DummyClassifier(strategy="prior").fit(features, left)
        probabilities = baseline.predict_proba(features.iloc[:1])[0]
        rate = probabilities[baseline.classes_].sum()
        label = f"{'partner' if partner == 'Yes' else 'no partner'}, "
        label += "dependents" if dependents == "Yes" else "no dependents"
        rates.append((rate, label, int(left.sum()), len(group)))

    for rate, label, departed, total in sorted(rates, reverse=True):
        print(f"  {label.capitalize():25} {rate:5.1%} ({departed:,} of {total:,})")
    if len(rates) > 1:
        highest = max(rates)
        lowest = min(rates)
        gap = 100 * (highest[0] - lowest[0])
        print(f"Churn was highest for the {highest[1]} group and lowest for")
        print(f"the {lowest[1]} group, a gap of {gap:.1f} percentage points.")
    excluded = int((~known).sum())
    if excluded:
        print(f"Excluded {excluded:,} customers with missing or unrecognized group or churn values.")
    print("These figures describe past churn. They do not establish what caused it.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    # Initial capitalization marks numeric columns. The suffix stays in the header.
    for column in customers:
        if column[0].isupper() and not column.endswith("X"):
            customers[column] = pd.to_numeric(customers[column], errors="coerce")
    report_bills(customers)
    report_churn(customers)


if __name__ == "__main__":
    main()
