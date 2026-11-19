"""List the highest monthly bills and compare observed household churn."""

import pandas as pd

from demo_marketing_01_remember import load_customers


def show_highest_bills(customers):
    bills = customers.assign(
        MonthlyCharges=pd.to_numeric(customers["MonthlyCharges"], errors="coerce")
    ).nlargest(10, "MonthlyCharges", keep="all")
    services = {
        "phoneService": "phone",
        "multipleLines": "multiple phone lines",
        "onlineSecurity": "online security",
        "onlineBackup": "online backup",
        "deviceProtection": "device protection",
        "techSupport": "tech support",
        "streamingTV": "streaming TV",
        "streamingMovies": "streaming movies",
    }
    internet_types = {"DSL": "DSL internet", "Fiber_optic": "fiber internet",
                      "No": "no internet"}

    print("Which customers have the highest monthly bills?")
    print("Top 10 monthly bills, including any ties at the cutoff.")
    for line, customer in bills.iterrows():
        active = [internet_types.get(customer["internetService"], "internet type unknown")]
        active.extend(label for column, label in services.items()
                      if pd.notna(customer[column]) and customer[column] == "Yes")
        if customer[list(services)].isna().any():
            active.append("some service details missing")
        customer_id = customer["customerID"]
        if pd.isna(customer_id):
            customer_id = f"CSV line {line}"
        print(f"- {customer_id} pays ${customer['MonthlyCharges']:,.2f} per month "
              f"and has {', '.join(active)}.")


def show_household_churn(customers):
    columns = ["partner", "dependents", "churn"]
    known = customers.loc[customers[columns].isin(["Yes", "No"]).all(axis=1)]
    groups = (known.assign(left=known["churn"].eq("Yes"))
              .groupby(["partner", "dependents"])["left"].agg(["sum", "size"]))
    groups["rate"] = groups["sum"] / groups["size"]
    groups = groups.sort_values("rate", ascending=False)
    labels = {
        ("No", "No"): "No partner and no dependents",
        ("No", "Yes"): "Dependents only",
        ("Yes", "No"): "Partner only",
        ("Yes", "Yes"): "Both a partner and dependents",
    }

    print("\nHow does churn differ by partner and dependent status?")
    for group, row in groups.iterrows():
        print(f"- {labels[group]} had {row['rate']:.1%} churn "
              f"({row['sum']:,.0f} of {row['size']:,.0f} customers left).")
    if len(groups) >= 2:
        highest, lowest = groups.index[0], groups.index[-1]
        gap = 100 * (groups.loc[highest, "rate"] - groups.loc[lowest, "rate"])
        print(f"The gap between the highest and lowest groups was {gap:.1f} percentage points.")
    omitted = len(customers) - len(known)
    if omitted:
        print(f"Excluded {omitted:,} customers without a recorded yes or no for all three fields.")
    print("These rates describe who left in the dataset.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    show_highest_bills(customers)
    show_household_churn(customers)


if __name__ == "__main__":
    main()
