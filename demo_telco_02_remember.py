"""Report the highest monthly bills and churn by household status."""

import pandas as pd

from demo_telco_01_remember import DATA, SERVICES, readable


def print_highest_bills(customers):
    bills = customers.assign(
        monthly_bill=pd.to_numeric(customers["MonthlyCharges-"], errors="coerce")
    ).dropna(subset=["monthly_bill"])
    print("Which customers pay the most each month, and what services do they have?")
    print("  Five highest recorded monthly bills, including any ties at fifth place.")
    columns = ["customerID", "monthly_bill", *SERVICES]
    highest = bills.nlargest(5, "monthly_bill", keep="all")
    for customer_id, bill, *values in highest[columns].itertuples(index=False, name=None):
        services = []
        for label, value in zip(SERVICES.values(), values):
            if pd.isna(value):
                services.append(f"{label} unknown")
            elif value == "Yes":
                services.append(label)
            elif value not in {"No", "No_phone_service", "No_internet_service"}:
                services.append(f"{readable(value)} internet" if label == "Internet service"
                                else f"{label} ({readable(value)})")
        print(f"  {customer_id} | ${bill:,.2f}/month | {', '.join(services) or 'No active services recorded'}")


def print_household_churn(customers):
    household = ["partner", "dependents"]
    known = customers.loc[customers[household + ["churn"]].isin(["Yes", "No"]).all(axis=1)]
    rates = known["churn"].eq("Yes").groupby([known[field] for field in household])
    summary = rates.agg(["sum", "size", "mean"]).sort_values("mean", ascending=False)
    print("\nHow often did customers leave by partner and dependent status?")
    print("  Observed churn is the percentage who left in each group.")
    for (partner, dependents), (left, total, rate) in summary.iterrows():
        partner_label = "Has a partner" if partner == "Yes" else "No partner"
        dependents_label = "has dependents" if dependents == "Yes" else "no dependents"
        print(f"  {partner_label}, {dependents_label} | {rate:.1%} ({left:,.0f} of {total:,.0f} left)")
    if len(known) < len(customers):
        print(f"  Excluded {len(customers) - len(known):,} customers with unknown household or churn status.")
    if len(summary) > 1:
        gap = 100 * (summary["mean"].iloc[0] - summary["mean"].iloc[-1])
        print(f"  The highest and lowest groups differ by {gap:.1f} percentage points.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    print_highest_bills(customers)
    print_household_churn(customers)


if __name__ == "__main__":
    main()
