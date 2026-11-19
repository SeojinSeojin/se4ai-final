"""Report the highest monthly bills and observed churn by household group."""

import pandas as pd

from demo_telco_01_remember import DATA, SERVICES, readable


MONTHLY = "MonthlyCharges-"


def show_highest_bills(customers):
    print("1. Which customers have the highest monthly bills?")
    print("Top 10 by monthly bill, including any ties at the cutoff.")
    bills = customers.dropna(subset=[MONTHLY]).nlargest(10, MONTHLY, keep="all")
    for _, row in bills.iterrows():
        services = []
        for column, label in SERVICES.items():
            value = row[column]
            if pd.isna(value):
                services.append(f"{label} (unknown)")
            elif value == "Yes":
                services.append(label)
            elif value not in {"No", "No_phone_service", "No_internet_service"}:
                services.append(f"{readable(value)} {label.lower()}")
        customer_id = row["customerID"] if pd.notna(row["customerID"]) else "Unknown ID"
        print(f"  {customer_id} — ${row[MONTHLY]:,.2f}/month — {', '.join(services)}")


def show_household_churn(customers):
    print("\n2. How does churn differ by partner and dependent status?")
    fields = ["partner", "dependents", "churn"]
    known = customers.loc[customers[fields].isin(["Yes", "No"]).all(axis=1)]
    print(f"Observed rates among {len(known):,} customers with all three answers recorded.")
    rates = known.assign(left=known["churn"].eq("Yes")).groupby(
        ["partner", "dependents"]
    )["left"].agg(churned="sum", total="size", rate="mean")
    for (partner, dependents), row in rates.sort_values("rate", ascending=False).iterrows():
        print(f"  Partner {partner.lower()}, dependents {dependents.lower()} — "
              f"{row.rate:.1%} ({row.churned:,.0f} of {row.total:,.0f} left)")
    if ("No", "No") in rates.index and ("Yes", "Yes") in rates.index:
        gap = rates.loc[("No", "No"), "rate"] - rates.loc[("Yes", "Yes"), "rate"]
        print(f"  The rate for customers with neither was {abs(gap) * 100:.1f}"
              f" percentage points {'higher' if gap >= 0 else 'lower'} "
              "than for customers with both.")


def main():
    columns = ["customerID", MONTHLY, "partner", "dependents", "churn", *SERVICES]
    customers = pd.read_csv(DATA, usecols=columns, na_values="?")
    show_highest_bills(customers)
    show_household_churn(customers)


if __name__ == "__main__":
    main()
