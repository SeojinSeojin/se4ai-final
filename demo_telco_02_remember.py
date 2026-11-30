"""Report the highest monthly bills and observed churn by household status."""

from demo_marketing_01_remember import load_customers
from demo_telco_01_remember import SERVICES, TELCO_DATA


def highest_bills(customers):
    highest = customers.dropna(subset=["MonthlyCharges"]).nlargest(
        10, "MonthlyCharges", keep="all"
    )
    print("Which customers pay the highest monthly bills?")
    print("Top 10 by monthly charge, including any ties at the cutoff.")
    for customer in highest.itertuples(index=False):
        internet = {
            "Fiber_optic": "Fiber-optic internet",
            "DSL": "DSL internet",
            "No": "No internet service",
        }.get(customer.internetService, "Internet service unknown")
        services = [internet]
        services.extend(
            label for column, label in SERVICES.items() if getattr(customer, column) == "Yes"
        )
        print(f"  {customer.customerID} pays ${customer.MonthlyCharges:,.2f} — {', '.join(services)}")


def household_churn(customers):
    columns = ["partner", "dependents", "churn"]
    known = customers.loc[customers[columns].isin(["Yes", "No"]).all(axis=1), columns]
    groups = (
        known.assign(left=known["churn"].eq("Yes"))
        .groupby(["partner", "dependents"])["left"]
        .agg(["sum", "size", "mean"])
        .sort_values("mean", ascending=False)
    )
    labels = {
        ("No", "No"): "Neither a partner nor dependents",
        ("Yes", "No"): "Partner and no dependents",
        ("No", "Yes"): "Dependents and no partner",
        ("Yes", "Yes"): "Both a partner and dependents",
    }
    print("\nHow does churn differ by partner and dependent status?")
    print(f"Observed share who left among {len(known):,} customers with all three answers recorded.")
    for status, left, total, rate in groups.itertuples(name=None):
        print(f"  {labels[status]} — {rate:.1%} ({left:,} of {total:,} left)")
    if len(groups) > 1:
        gap = 100 * (groups["mean"].iloc[0] - groups["mean"].iloc[-1])
        print(f"The highest and lowest groups differ by {gap:.1f} percentage points.")
    print("These historical rates describe the groups. Other factors may contribute to the differences.")


if __name__ == "__main__":
    customers = load_customers(TELCO_DATA)
    highest_bills(customers)
    household_churn(customers)
