"""Report the highest telecom bills and observed churn by household group."""

from pathlib import Path

import pandas as pd
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "MonthlyCharges-"
ADD_ONS = {
    "onlineSecurity": "online security",
    "onlineBackup": "online backup",
    "deviceProtection": "device protection",
    "techSupport": "tech support",
    "streamingTV": "streaming TV",
    "streamingMovies": "streaming movies",
}


def report_bills(customers):
    print("Who pays the highest monthly bills?")
    highest = customers.dropna(subset=[MONTHLY]).nlargest(5, MONTHLY, keep="all")
    print("Top five monthly bills, including any ties at the cutoff.")
    for _, customer in highest.iterrows():
        phone = {
            "Yes": "phone service",
            "No": "no phone service",
        }.get(customer["phoneService"], "phone service unknown")
        if customer["multipleLines"] == "Yes":
            phone = "phone service with multiple lines"
        internet = customer["internetService"]
        if pd.isna(internet):
            internet = "internet service unknown"
        elif internet == "No":
            internet = "no internet service"
        else:
            internet = internet.replace("_", " ") + " internet"
        add_ons = [label for column, label in ADD_ONS.items() if customer[column] == "Yes"]
        services = ", ".join([phone, internet, *add_ons])
        print(f"  {customer['customerID']} pays ${customer[MONTHLY]:,.2f}/month — {services}.")


def report_churn(customers):
    print("\nHow does churn vary by partner and dependent status?")
    columns = ["partner", "dependents"]
    known = customers.dropna(subset=[*columns, "churn"])
    features = known[columns].eq("Yes")
    churned = known["churn"].eq("Yes")
    # With two binary inputs, a depth-two tree can separate all four groups.
    # Its churn probabilities summarize the observed rates in its leaves.
    tree = DecisionTreeClassifier(max_depth=2, random_state=0)
    tree.fit(features, churned)
    groups = known.groupby(columns)["churn"].agg(
        customers="size", departures=lambda values: values.eq("Yes").sum()
    )
    profiles = groups.index.to_frame(index=False).eq("Yes")
    groups["rate"] = tree.predict_proba(profiles)[:, list(tree.classes_).index(True)]
    for (partner, dependents), group in groups.iterrows():
        print(
            f"  Partner: {partner}, dependents: {dependents} — "
            f"{group.rate:.1%} left ({group.departures:,.0f} of {group.customers:,.0f})."
        )

    neither = groups.loc[("No", "No"), "rate"]
    both = groups.loc[("Yes", "Yes"), "rate"]
    print(
        f"Customers with neither a partner nor dependents left {neither:.1%} of the time, "
        f"compared with {both:.1%} for customers with both "
        f"({(neither - both) * 100:.1f} percentage points apart)."
    )
    print("These rates describe past customer departures. Other factors may explain the differences.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    report_bills(customers)
    report_churn(customers)


if __name__ == "__main__":
    main()
