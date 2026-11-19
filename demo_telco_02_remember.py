"""Report the largest monthly bills and observed churn by household status."""

from pathlib import Path

import pandas as pd


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILL = "MonthlyCharges-"
TOP_CUSTOMERS = 10
ADD_ONS = {
    "onlineSecurity": "online security",
    "onlineBackup": "online backup",
    "deviceProtection": "device protection",
    "techSupport": "tech support",
    "streamingTV": "streaming TV",
    "streamingMovies": "streaming movies",
}


def services(customer):
    phone = {"Yes": "phone", "No": "no phone"}.get(
        customer["phoneService"], "phone status unknown"
    )
    if customer["multipleLines"] == "Yes":
        phone += " with multiple lines"
    internet = customer["internetService"]
    if not internet:
        internet = "internet status unknown"
    elif internet == "No":
        internet = "no internet"
    else:
        internet = internet.replace("_", " ") + " internet"

    add_ons = [label for column, label in ADD_ONS.items() if customer[column] == "Yes"]
    unknown = [label for column, label in ADD_ONS.items() if not customer[column]]
    details = [phone, internet, *add_ons]
    if unknown:
        details.append("unknown add-ons (" + ", ".join(unknown) + ")")
    return ", ".join(details)


def report_bills(customers):
    highest = customers.dropna(subset=[BILL]).nlargest(TOP_CUSTOMERS, BILL, keep="all")
    print("Which customers have the highest monthly bills?")
    if highest.empty:
        print("There are no recorded monthly bills.")
        return
    print(f"Showing the top {TOP_CUSTOMERS} recorded monthly bills, including ties.")
    for _, customer in highest.fillna("").iterrows():
        contract = customer["contract"].replace("_", " ").lower() or "unknown contract"
        print(
            f"  {customer['customerID'] or '(ID missing)':<14} "
            f"${customer[BILL]:>6,.2f}/month  {services(customer)} ({contract})"
        )


def report_churn(customers):
    print("\nHow does churn differ by partner and dependent status?")
    columns = ["partner", "dependents", "churn"]
    known = customers[customers[columns].isin(["Yes", "No"]).all(axis=1)]
    print("Churn is the share of customers in each group who left.")
    excluded = len(customers) - len(known)
    if excluded:
        print(f"Excluded {excluded:,} records with incomplete or unknown group or churn status.")

    groups = known.assign(left=known["churn"].eq("Yes")).groupby(
        ["partner", "dependents"]
    )["left"].agg(churned="sum", customers="size")
    print(f"  {'Partner':<9} {'Dependents':<12} {'Left / Customers':>17} {'Churn':>8}")
    for partner, dependents in [("No", "No"), ("No", "Yes"), ("Yes", "No"), ("Yes", "Yes")]:
        if (partner, dependents) not in groups.index:
            print(f"  {partner:<9} {dependents:<12} {'No records':>17}")
            continue
        churned, total = groups.loc[(partner, dependents)]
        counts = f"{churned:,} / {total:,}"
        print(f"  {partner:<9} {dependents:<12} {counts:>17} {churned / total:>8.1%}")

    if len(groups) >= 2:
        rates = groups["churned"] / groups["customers"]
        gap = (rates.max() - rates.min()) * 100
        print(f"\nThe highest and lowest observed group rates differ by {gap:.1f} percentage points.")
        print("These figures describe past churn. Other customer differences may contribute to the gap.")


def main():
    customers = pd.read_csv(DATA, na_values=["?"])
    customers[BILL] = pd.to_numeric(customers[BILL], errors="coerce")
    report_bills(customers)
    report_churn(customers)


if __name__ == "__main__":
    main()
