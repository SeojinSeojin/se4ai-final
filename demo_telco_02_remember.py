"""Summarize the highest monthly bills and churn by household group."""

from pathlib import Path

import pandas as pd
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY_BILL = "MonthlyCharges-"
ADD_ONS = {
    "onlineSecurity": "online security",
    "onlineBackup": "online backup",
    "deviceProtection": "device protection",
    "techSupport": "tech support",
    "streamingTV": "streaming TV",
    "streamingMovies": "streaming movies",
}


def describe_services(customer):
    phone = {"Yes": "phone service", "No": "no phone service"}
    internet = {"Fiber_optic": "fiber-optic internet", "DSL": "DSL internet",
                "No": "no internet service"}
    services = [
        phone.get(customer["phoneService"], "phone service unknown"),
        internet.get(customer["internetService"], "internet service unknown"),
    ]
    if customer["multipleLines"] == "Yes":
        services.append("multiple phone lines")
    elif pd.isna(customer["multipleLines"]):
        services.append("number of phone lines unknown")
    services.extend(label for column, label in ADD_ONS.items() if customer[column] == "Yes")
    unknown = [label for column, label in ADD_ONS.items() if pd.isna(customer[column])]
    if unknown:
        services.append("unknown status for " + ", ".join(unknown))
    return ", ".join(services)


def print_highest_bills(customers):
    print("Customers with the highest monthly bills (top five, including ties)")
    highest = customers.dropna(subset=[MONTHLY_BILL]).nlargest(5, MONTHLY_BILL, keep="all")
    for _, customer in highest.iterrows():
        print(f"  {customer['customerID']} | ${customer[MONTHLY_BILL]:,.2f}/month | "
              f"{describe_services(customer)}")


def print_household_churn(customers):
    household_columns = ["partner", "dependents"]
    known = customers.dropna(subset=[*household_columns, "churn"])
    # A depth-two tree can split on both household flags. With these two binary
    # inputs and no pruning, its fitted probabilities are historical group rates.
    features = known[household_columns].eq("Yes").astype(int)
    churned = known["churn"].eq("Yes").astype(int)
    model = DecisionTreeClassifier(max_depth=2, random_state=0).fit(features, churned)

    groups = known.groupby(household_columns)["churn"]
    counts = groups.size()
    departures = groups.agg(lambda values: values.eq("Yes").sum())
    group_features = counts.index.to_frame(index=False).eq("Yes").astype(int)
    probabilities = model.predict_proba(group_features)
    rates = probabilities[:, list(model.classes_).index(1)] if 1 in model.classes_ else [0] * len(counts)

    print("\nHow often customers left, by partner and dependents")
    for (partner, dependents), rate in zip(counts.index, rates):
        group = (partner, dependents)
        print(f"  Partner: {partner:<3} | Dependents: {dependents:<3} | "
              f"{rate:.1%} left ({departures[group]:,} of {counts[group]:,})")
    if len(counts) == 4:
        by_group = dict(zip(counts.index, rates))
        gap = 100 * (by_group["No", "No"] - by_group["Yes", "Yes"])
        print(f"  The churn rate for customers with neither was {gap:.1f} percentage points "
              "higher than for customers with both." if gap >= 0 else
              f"  The churn rate for customers with both was {-gap:.1f} percentage points "
              "higher than for customers with neither.")
    print("  These rates describe what happened in the dataset.")
    if len(known) < len(customers):
        print(f"  Excluded {len(customers) - len(known):,} customers with missing household or churn data.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers[MONTHLY_BILL] = pd.to_numeric(customers[MONTHLY_BILL], errors="coerce")
    print_highest_bills(customers)
    print_household_churn(customers)


if __name__ == "__main__":
    main()
