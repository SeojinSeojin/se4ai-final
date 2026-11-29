"""List the highest monthly bills and compare churn by household group."""

from demo_marketing_01_remember import load_customers
from demo_marketing_05_blame import describe_pattern
from demo_telco_01_remember import SERVICES, readable


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    print("1. Who pays the highest monthly bills, and what services do they have?")
    print("Here are the 10 highest monthly bills, including any ties at the cutoff.")
    highest = customers.nlargest(10, "MonthlyCharges-", keep="all")
    for _, row in highest.iterrows():
        internet = row["internetService"]
        services = [label for column, label in SERVICES.items() if row[column] == "Yes"]
        if internet == "No":
            services.insert(0, "No internet service")
        elif isinstance(internet, str):
            services.insert(0, f"{readable(internet)} internet")
        print(f"  {row['customerID']} | ${row['MonthlyCharges-']:,.2f}/month | "
              + ", ".join(services))

    print("\n2. How does churn differ by partner and dependent status?")
    household = ["partner", "dependents"]
    complete = customers[[*household, "churn"]].isin(["Yes", "No"]).all(axis=1)
    known = customers.loc[complete, [*household, "churn"]].copy()
    known["left"] = known["churn"].eq("Yes")
    rates = known.groupby(household)["left"].agg(["sum", "size", "mean"])
    print("Share who left among customers with known household and churn status:")
    for (partner, dependents), left, count, rate in rates.sort_values(
        "mean", ascending=False
    ).itertuples():
        partner_label = "Has a partner" if partner == "Yes" else "No partner"
        dependent_label = "has dependents" if dependents == "Yes" else "no dependents"
        print(f"  {partner_label}, {dependent_label}: {rate:.1%} ({left:,} of {count:,})")

    gap = rates["mean"].max() - rates["mean"].min()
    print(f"The highest and lowest observed rates were {100 * gap:.1f} percentage points apart.")
    print("Checking how well these two household details identify higher churn:")
    fields = {"partner": "recorded partners", "dependents": "dependent indicators"}
    flags = known[household].eq("Yes").astype(int)
    describe_pattern(flags, known["left"], fields, "left")


if __name__ == "__main__":
    main()
