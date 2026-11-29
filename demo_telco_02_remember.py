"""Answer two customer retention questions from the Telco churn snapshot."""

from pathlib import Path

import pandas as pd
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "MonthlyCharges-"
HOUSEHOLD = ["partner", "dependents"]
ADD_ONS = {
    "onlineSecurity": "online security",
    "onlineBackup": "online backup",
    "deviceProtection": "device protection",
    "techSupport": "tech support",
    "streamingTV": "streaming TV",
    "streamingMovies": "streaming movies",
}


def show_highest_bills(customers):
    print("Which customers have the highest monthly bills?")
    highest = customers.dropna(subset=[MONTHLY]).nlargest(5, MONTHLY, keep="all")
    if highest.empty:
        print("  No monthly bills are available.")
        return

    print("  Top five bills, including any ties at the cutoff:")
    for _, customer in highest.iterrows():
        phone = {"Yes": "phone", "No": "no phone"}.get(
            customer["phoneService"], "phone status unknown"
        )
        if customer["multipleLines"] == "Yes":
            phone += " (multiple lines)"
        internet = {
            "DSL": "DSL internet",
            "Fiber_optic": "fiber optic internet",
            "No": "no internet",
        }.get(customer["internetService"], "internet status unknown")
        add_ons = [label for field, label in ADD_ONS.items() if customer[field] == "Yes"]
        services = ", ".join([phone, internet, *add_ons])
        contract = str(customer["contract"]).replace("_", " ").lower()
        if pd.isna(customer["contract"]):
            contract = "unknown"
        print(f"  {customer['customerID']}  ${customer[MONTHLY]:,.2f}/month")
        print(f"    {services}. Contract: {contract}.")


def show_household_churn(customers):
    print("\nHow does churn differ by partner and dependent status?")
    known = customers[HOUSEHOLD + ["churn"]].isin(["Yes", "No"]).all(axis=1)
    sample = customers.loc[known]
    if sample.empty:
        print("  No customers have known household status and churn outcomes.")
        return

    features = sample[HOUSEHOLD].eq("Yes").astype(int)
    churned = sample["churn"].eq("Yes").astype(int)
    # With two binary predictors, depth two can represent all four groups.
    model = DecisionTreeClassifier(max_depth=2, random_state=0)
    model.fit(features, churned)
    print("  Rates reflect this customer snapshot. Churn means the customer left.")
    results = []
    for (partner, dependents), group in sample.groupby(HOUSEHOLD):
        group_features = features.loc[group.index[:1]]
        rate = 0.0
        if 1 in model.classes_:
            yes_index = list(model.classes_).index(1)
            rate = model.predict_proba(group_features)[0, yes_index]

        label = (
            ("Has a partner" if partner == "Yes" else "No partner")
            + (", has dependents" if dependents == "Yes" else ", no dependents")
        )
        left = int(churned.loc[group.index].sum())
        print(f"  {label}: {rate:.1%} churn ({left:,} of {len(group):,})")
        results.append((rate, label.lower()))

    if len(results) > 1:
        low, low_label = min(results)
        high, high_label = max(results)
        if high > low:
            print(
                f"  The highest rate ({high_label}) was "
                f"{100 * (high - low):.1f} percentage points above "
                f"the lowest ({low_label})."
            )
    if not known.all():
        print(f"  Excluded {(~known).sum():,} customers with unknown status or outcome.")
    print("  These group differences alone cannot establish what caused customers to leave.")


def main():
    customers = pd.read_csv(DATA, na_values=["?"], usecols=lambda name: not name.endswith("X"))
    customers[MONTHLY] = pd.to_numeric(customers[MONTHLY], errors="coerce")
    show_highest_bills(customers)
    show_household_churn(customers)


if __name__ == "__main__":
    main()
