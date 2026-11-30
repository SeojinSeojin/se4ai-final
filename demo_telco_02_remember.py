"""Report the highest monthly bills and observed churn by household group."""

import pandas as pd

from demo_telco_01_remember import DATA, SERVICES, display

BILL = "MonthlyCharges-"


def print_highest_bills(customers):
    highest = customers.dropna(subset=[BILL]).nlargest(5, BILL, keep="all")
    print("Who pays the highest monthly bills, and what services do they have?")
    print("  Top five customers by monthly charge, including any ties at fifth place.")
    for _, customer in highest.iterrows():
        services = []
        for field, label in SERVICES.items():
            value = customer[field]
            if pd.isna(value):
                services.append(f"{label} unknown")
            elif value == "Yes":
                services.append(label)
            elif field == "internetService" and value != "No":
                services.append(f"{display(value)} internet")
        print(f"  {customer['customerID']} — ${customer[BILL]:,.2f}/month. "
              f"{', '.join(services) or 'No active services recorded'}.")


def print_household_churn(customers):
    fields = ["partner", "dependents", "churn"]
    known = customers.loc[customers[fields].isin(["Yes", "No"]).all(axis=1)]
    rates = known.assign(left=known["churn"].eq("Yes")).groupby(fields[:2])["left"]
    summary = rates.agg(left="sum", total="size", rate="mean").sort_values(
        "rate", ascending=False
    )
    print("\nHow does churn vary by partner and dependent status?")
    print("  Share who left among customers with all three answers recorded.")
    for (partner, dependents), row in summary.iterrows():
        print(f"  Partner {partner.lower()}, dependents {dependents.lower()} — "
              f"{row.rate:.1%} left ({row.left:,.0f} of {row.total:,.0f}).")
    if len(summary) > 1:
        gap = 100 * (summary["rate"].max() - summary["rate"].min())
        print(f"  The highest and lowest groups differ by {gap:.1f} percentage points.")


def main():
    customers = pd.read_csv(DATA, na_values="?").drop_duplicates()
    print_highest_bills(customers)
    print_household_churn(customers)


if __name__ == "__main__":
    main()
