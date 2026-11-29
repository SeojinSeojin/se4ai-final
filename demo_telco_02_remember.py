"""Report the highest monthly bills and observed churn by household group."""

import pandas as pd

from demo_telco_01_remember import DATA, SERVICES, display


MONTHLY_BILL = "MonthlyCharges-"


def print_highest_bills(customers):
    highest = customers.nlargest(5, MONTHLY_BILL, keep="all")
    print("Which customers pay the highest monthly bills?")
    print("Top five by monthly bill, including any ties.")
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
        print(f"  {customer['customerID']} | ${customer[MONTHLY_BILL]:,.2f} per month"
              f" | {', '.join(services) or 'No active services recorded'}")


def print_household_churn(customers):
    known = customers.loc[
        customers["churn"].isin(["Yes", "No"])
        & customers["partner"].isin(["Yes", "No"])
        & customers["dependents"].isin(["Yes", "No"])
    ]
    groups = (
        known.assign(Left=known["churn"].eq("Yes"))
        .groupby(["partner", "dependents"])["Left"]
        .agg(left="sum", total="size", rate="mean")
        .sort_values("rate", ascending=False)
    )

    print("\nHow does churn vary by partner and dependent status?")
    print("Share who left in this dataset, using customers with known status and outcome.")
    for (partner, dependents), group in groups.iterrows():
        partner_label = "Has a partner" if partner == "Yes" else "No partner"
        dependents_label = "has dependents" if dependents == "Yes" else "no dependents"
        print(f"  {partner_label}, {dependents_label}: {group.rate:.1%}"
              f" ({group.left:,.0f} of {group.total:,.0f} left).")

    if len(groups) > 1:
        gap = 100 * (groups.rate.iloc[0] - groups.rate.iloc[-1])
        print(f"  The highest and lowest observed rates differ by {gap:.1f} percentage points.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    print_highest_bills(customers.dropna(subset=[MONTHLY_BILL]))
    print_household_churn(customers)


if __name__ == "__main__":
    main()
