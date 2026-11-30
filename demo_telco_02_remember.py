"""Show the highest monthly bills and recorded churn by household group."""

from demo_marketing_01_remember import load_customers
from demo_telco_01_remember import SERVICES


def show_highest_bills(customers):
    print("1. Which customers have the highest monthly bills?")
    print("   Top 10 recorded monthly bills, including any ties at the cutoff.")
    highest = customers.nlargest(10, "MonthlyCharges-", keep="all")
    for _, customer in highest.iterrows():
        services = [label for field, label in SERVICES.items() if customer[field] == "Yes"]
        internet = customer["internetService"]
        if internet in ("DSL", "Fiber_optic"):
            services.insert(0, f"{internet.replace('_', ' ')} internet")
        print(f"   {customer['customerID']} — ${customer['MonthlyCharges-']:,.2f}/month"
              f" — {', '.join(services) or 'No active services recorded'}")


def show_household_churn(customers):
    print("\n2. How does churn vary by partner and dependent status?")
    known = customers.loc[
        customers[["partner", "dependents", "churn"]].isin(["Yes", "No"]).all(axis=1)
    ]
    rates = known["churn"].eq("Yes").groupby(
        [known["partner"], known["dependents"]]
    ).agg(["mean", "sum", "size"])
    labels = {
        ("No", "No"): "No partner, no dependents",
        ("No", "Yes"): "No partner, with dependents",
        ("Yes", "No"): "With partner, no dependents",
        ("Yes", "Yes"): "With partner and dependents",
    }
    for group, row in rates.sort_values("mean", ascending=False).iterrows():
        print(f"   {labels[group]} — {row['mean']:.1%} churned "
              f"({row['sum']:,.0f} of {row['size']:,.0f}).")
    print("   These rates describe what happened in the dataset. Other differences "
          "between the groups may help explain the gap.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    show_highest_bills(customers)
    show_household_churn(customers)


if __name__ == "__main__":
    main()
