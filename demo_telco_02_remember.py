"""Report the highest monthly bills and churn by household status."""

from pathlib import Path

import pandas as pd
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY_CHARGES = "MonthlyCharges-"
ADD_ONS = {
    "onlineSecurity": "online security",
    "onlineBackup": "online backup",
    "deviceProtection": "device protection",
    "techSupport": "tech support",
    "streamingTV": "streaming TV",
    "streamingMovies": "streaming movies",
}
HOUSEHOLDS = {
    (False, False): "No partner, no dependents",
    (False, True): "No partner, with dependents",
    (True, False): "With partner, no dependents",
    (True, True): "With partner and dependents",
}


def describe_services(customer):
    phone = customer["phoneService"]
    if phone == "Yes":
        lines = customer["multipleLines"]
        phone_description = {
            "Yes": "phone with multiple lines",
            "No": "phone with one line",
        }.get(lines, "phone (line count unknown)")
    else:
        phone_description = "no phone service" if phone == "No" else "phone service unknown"

    internet = customer["internetService"]
    internet_description = {
        "DSL": "DSL internet",
        "Fiber_optic": "fiber-optic internet",
        "No": "no internet service",
    }.get(internet, "internet service unknown")
    active = [label for column, label in ADD_ONS.items() if customer[column] == "Yes"]
    unknown = [label for column, label in ADD_ONS.items() if pd.isna(customer[column])]
    services = [phone_description, internet_description]
    services.extend(active)
    if unknown:
        services.append("status unknown for " + ", ".join(unknown))
    return ", ".join(services)


def report_highest_bills(customers):
    print("Who pays the highest monthly bills?")
    highest = customers.nlargest(10, MONTHLY_CHARGES, keep="all")
    print("Top 10 accounts by monthly charge, including any ties at the cutoff.")
    for _, customer in highest.iterrows():
        print(
            f"  {customer['customerID']} | ${customer[MONTHLY_CHARGES]:.2f}/month | "
            f"{describe_services(customer)}"
        )


def report_churn(customers):
    print("\nHow does churn differ by partner and dependent status?")
    columns = ["partner", "dependents", "churn"]
    # Only use recognized answers. Do not count unknown outcomes as customers who stayed.
    answers = customers[columns].apply(lambda column: column.map({"No": False, "Yes": True}))
    known = answers.dropna().astype(bool)
    excluded = len(customers) - len(known)
    if excluded:
        print(f"  Omitted {excluded:,} accounts with incomplete household or churn information.")
    if known.empty:
        print("  No accounts have complete household and churn information.")
        return

    # Two binary features and depth two let the tree estimate a rate for each
    # household combination from the share of customers who left that group.
    features = columns[:2]
    model = DecisionTreeClassifier(max_depth=2, random_state=0)
    model.fit(known[features], known["churn"])
    cohorts = known.groupby(features)["churn"].agg(["sum", "size"])

    print("Share of customers in this dataset who left, by household group.")
    rates = {}
    for household, label in HOUSEHOLDS.items():
        if household not in cohorts.index:
            print(f"  {label}: no accounts with complete information")
            continue
        left, total = cohorts.loc[household]
        group = pd.DataFrame([household], columns=features)
        probabilities = model.predict_proba(group)[0]
        rate = probabilities[model.classes_].sum()
        rates[household] = rate
        print(f"  {label}: {rate:.1%} ({left:,} of {total:,} customers left)")

    if len(rates) > 1:
        highest = max(rates, key=rates.get)
        lowest = min(rates, key=rates.get)
        gap = (rates[highest] - rates[lowest]) * 100
        print(
            f"  Highest churn: {HOUSEHOLDS[highest].lower()}. "
            f"The rate was {gap:.1f} percentage points above the lowest group "
            f"({HOUSEHOLDS[lowest].lower()})."
        )
    print("  These figures describe past churn. Other customer differences may explain the gap.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers[MONTHLY_CHARGES] = pd.to_numeric(customers[MONTHLY_CHARGES], errors="coerce")
    report_highest_bills(customers)
    report_churn(customers)


if __name__ == "__main__":
    main()
