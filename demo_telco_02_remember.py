"""Report the largest monthly bills and churn by household group."""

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


def print_highest_bills(customers):
    highest = customers.dropna(subset=[BILL]).nlargest(5, BILL, keep="all")
    print("Which customers have the highest monthly bills?")
    print("Top five bills, including any ties at the cutoff.")
    for _, customer in highest.iterrows():
        phone = {"Yes": "phone service", "No": "no phone service"}.get(
            customer["phoneService"], "phone service unknown"
        )
        if customer["multipleLines"] == "Yes":
            phone += " with multiple lines"

        internet = {"No": "no internet", "Fiber_optic": "fiber-optic internet",
                    "DSL": "DSL internet"}.get(customer["internetService"], "internet service unknown")
        services = [phone, internet]
        services.extend(label for field, label in ADD_ONS.items() if customer[field] == "Yes")
        unknown = [label for field, label in ADD_ONS.items() if pd.isna(customer[field])]
        if unknown:
            services.append(f"unknown add-on status for {', '.join(unknown)}")
        print(f"  {customer['customerID']} | ${customer[BILL]:,.2f}/month | {', '.join(services)}")


def print_household_churn(customers):
    print("\nHow does churn differ by partner and dependent status?")
    fields = [*HOUSEHOLD, "churn"]
    known = customers.loc[customers[fields].isin(["Yes", "No"]).all(axis=1), fields]
    if known.empty:
        print("  No customers have both household details and a known churn outcome.")
        return

    features = known[HOUSEHOLD].eq("Yes")
    left = known["churn"].eq("Yes").astype(int)
    # Two binary features allow the tree to estimate a separate rate for each group.
    model = DecisionTreeClassifier(max_depth=2, random_state=0).fit(features, left)
    groups = known.assign(left=left).groupby(HOUSEHOLD)["left"].agg(["sum", "size"])
    group_features = groups.index.to_frame(index=False).eq("Yes")
    groups["risk"] = model.predict_proba(group_features) @ model.classes_
    groups = groups.sort_values("risk", ascending=False)

    for (partner, dependents), group in groups.iterrows():
        print(f"  Partner {partner}, dependents {dependents} | {group['risk']:.1%} churn"
              f" ({int(group['sum']):,} of {int(group['size']):,} customers)")

    gap = 100 * (groups["risk"].iloc[0] - groups["risk"].iloc[-1])
    print(f"  Overall churn was {left.mean():.1%}. The highest and lowest household rates"
          f" differed by {gap:.1f} percentage points.")
    print("  These are historical group rates. Other factors, such as contract type,"
          " may help explain the differences.")
    excluded = len(customers) - len(known)
    if excluded:
        print(f"  Excluded {excluded:,} customers with missing or unknown household or churn values.")


def main():
    customers = pd.read_csv(DATA, na_values=["?"])
    customers[BILL] = pd.to_numeric(customers[BILL], errors="coerce")
    print_highest_bills(customers)
    print_household_churn(customers)


if __name__ == "__main__":
    main()
