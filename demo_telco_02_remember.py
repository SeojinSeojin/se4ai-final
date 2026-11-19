"""Report the highest monthly bills and historical churn by household group."""

from itertools import product
from pathlib import Path

import pandas as pd
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILL = "MonthlyCharges-"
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
    highest = customers.dropna(subset=[BILL]).nlargest(10, BILL, keep="all")
    print("Which customers pay the highest monthly bills?")
    print("Top 10 by monthly charge, including any ties at the cutoff.")
    for customer in highest.to_dict("records"):
        phone = {"Yes": "phone service", "No": "no phone service"}.get(
            customer["phoneService"], "phone status unknown"
        )
        if customer["multipleLines"] == "Yes":
            phone += " with multiple lines"
        elif customer["phoneService"] == "Yes" and customer["multipleLines"] == "No":
            phone += " with one line"
        internet = {
            "Fiber_optic": "fiber-optic internet",
            "DSL": "DSL internet",
            "No": "no internet",
        }.get(customer["internetService"], "internet type unknown")
        services = [phone, internet]
        services.extend(label for field, label in ADD_ONS.items() if customer[field] == "Yes")
        unknown = [label for field, label in ADD_ONS.items() if pd.isna(customer[field])]
        if unknown:
            services.append("status unknown for " + ", ".join(unknown))
        print(f"  {customer['customerID']} | ${customer[BILL]:,.2f}/month | {', '.join(services)}")


def show_churn(customers):
    # A depth-two tree can split on both household fields, giving each
    # combination its own historical churn rate when the rates differ.
    fields = [*HOUSEHOLD, "churn"]
    known = customers.loc[customers[fields].isin(["Yes", "No"]).all(axis=1), fields]
    encoded = known.eq("Yes").astype(int)
    tree = DecisionTreeClassifier(max_depth=2, random_state=0)
    tree.fit(encoded[HOUSEHOLD], encoded["churn"])

    groups = pd.DataFrame(product([0, 1], repeat=2), columns=HOUSEHOLD)
    risks = dict(zip(groups.itertuples(index=False, name=None),
                     tree.predict_proba(groups)[:, list(tree.classes_).index(1)]))

    print("\nHow does churn differ by partner and dependent status?")
    print("Churn means the customer left. These rates describe customers in the file.")
    for (partner, dependents), group in encoded.groupby(HOUSEHOLD):
        partner_label = "Partner" if partner else "No partner"
        dependents_label = "dependents" if dependents else "no dependents"
        risk = risks[partner, dependents]
        print(f"  {partner_label}, {dependents_label}: {risk:.1%} "
              f"({group['churn'].sum():,} of {len(group):,} left)")

    if len(known) < len(customers):
        print(f"  Excluded {len(customers) - len(known):,} records with unknown household or churn status.")
    gap = (risks[0, 0] - risks[1, 1]) * 100
    print(f"Customers with neither a partner nor dependents had a churn rate "
          f"{gap:.1f} percentage points higher than customers with both.")


def main():
    customers = pd.read_csv(DATA, dtype={"customerID": "string"}, na_values="?")
    customers[BILL] = pd.to_numeric(customers[BILL], errors="coerce")
    show_highest_bills(customers)
    show_churn(customers)


if __name__ == "__main__":
    main()
