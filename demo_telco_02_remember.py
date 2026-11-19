"""Report the highest monthly bills and historical churn by household group."""

from itertools import product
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
HOUSEHOLD_FIELDS = ["partner", "dependents"]
YES_NO = {"No": 0, "Yes": 1}


def read_customers():
    customers = pd.read_csv(DATA, dtype="string", na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    for column in customers.columns:
        if column[0].isupper():
            customers[column] = pd.to_numeric(customers[column], errors="coerce")
    return customers


def describe_services(customer):
    phone = {"Yes": "Phone service", "No": "No phone service"}
    phone_service = phone.get(customer["phoneService"], "Phone service unknown")
    if pd.notna(customer["multipleLines"]) and customer["multipleLines"] == "Yes":
        phone_service += " with multiple lines"

    internet = customer["internetService"]
    if pd.isna(internet):
        internet_service = "Internet service unknown"
    elif internet == "No":
        internet_service = "No internet service"
    else:
        internet_service = f"{internet.replace('_', '-')} internet"

    add_ons = [
        label for column, label in ADD_ONS.items()
        if pd.notna(customer[column]) and customer[column] == "Yes"
    ]
    return ", ".join([phone_service, internet_service, *add_ons])


def report_highest_bills(customers):
    highest = customers.nlargest(5, MONTHLY_CHARGES, keep="all")
    print("Which customers pay the highest monthly bills?")
    print("Top five by recorded monthly bill, including ties at the cutoff.")
    for _, customer in highest.iterrows():
        print(
            f"  {customer['customerID']} | ${customer[MONTHLY_CHARGES]:,.2f}/month"
            f" | {describe_services(customer)}"
        )


def report_household_churn(customers):
    print("\nHow does churn differ by partner and dependent status?")
    fields = [*HOUSEHOLD_FIELDS, "churn"]
    known = customers.loc[customers[fields].isin(list(YES_NO)).all(axis=1), fields]
    if known.empty:
        print("  No customers have all three statuses recorded.")
        return

    features = known[HOUSEHOLD_FIELDS].apply(lambda column: column.map(YES_NO))
    churned = known["churn"].eq("Yes")
    # Two binary features let a depth-two tree learn the four household rates.
    model = DecisionTreeClassifier(max_depth=2, random_state=0)
    model.fit(features, churned)

    print("  Partner  Dependents   Churn rate   Customers who left / total")
    rates = {}
    for partner, dependents in product(YES_NO, repeat=2):
        group = pd.DataFrame(
            [[YES_NO[partner], YES_NO[dependents]]], columns=HOUSEHOLD_FIELDS
        )
        members = features.eq(group.iloc[0]).all(axis=1)
        total = int(members.sum())
        if not total:
            print(f"  {partner:<9}{dependents:<13}No recorded customers")
            continue
        left = int(churned[members].sum())
        probability = dict(zip(model.classes_, model.predict_proba(group)[0]))
        rate = probability.get(True, 0.0)
        rates[partner, dependents] = rate
        print(f"  {partner:<9}{dependents:<13}{rate:>6.1%}       {left:,} / {total:,}")

    if ("No", "No") in rates and ("Yes", "Yes") in rates:
        gap = 100 * (rates["No", "No"] - rates["Yes", "Yes"])
        direction = "higher" if gap >= 0 else "lower"
        print(
            f"  Churn was {abs(gap):.1f} percentage points {direction} for customers"
            "\n  with neither a partner nor dependents than for customers with both."
        )
    excluded = len(customers) - len(known)
    if excluded:
        print(f"  Excluded {excluded:,} records with an unknown household or churn status.")
    print("  These historical rates show an association. They do not establish cause.")


if __name__ == "__main__":
    customers = read_customers()
    report_highest_bills(customers)
    report_household_churn(customers)
