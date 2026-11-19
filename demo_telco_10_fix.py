"""Compare historical churn rates for two proposed retention offers."""

from collections import defaultdict
from pathlib import Path
from statistics import mean

import ezr


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
INTERNET = {"DSL": "DSL", "Fiber_optic": "fiber optic", "No": "no internet"}
MIN_GROUP = 30


def tenure_band(months):
    for upper, label in (
        (3, "0–3 months"),
        (12, "4–12 months"),
        (24, "13–24 months"),
        (48, "25–48 months"),
        (float("inf"), "49+ months"),
    ):
        if months <= upper:
            return label


def support_offer(customers):
    groups = defaultdict(list)
    for tenure, internet, contract, support, churned in customers:
        if tenure <= 12 and contract == "Month_to_month" and internet != "No":
            if support in ("Yes", "No"):
                groups[tenure_band(tenure), internet, support].append(churned)

    # Standardize to the mix of customers who would receive the add-on.
    eligible = sum(len(outcomes) for (_, _, support), outcomes in groups.items()
                   if support == "No")
    covered = 0
    supported_churn = 0.0
    observed_churn = 0
    for (band, internet, support), outcomes in groups.items():
        if support != "No":
            continue
        comparison = groups.get((band, internet, "Yes"), [])
        if not comparison:
            continue
        covered += len(outcomes)
        observed_churn += sum(outcomes)
        supported_churn += len(outcomes) * mean(comparison)

    print("1. Free tech support in the first year")
    if covered:
        current, with_support = observed_churn / covered, supported_churn / covered
        print(f"   Historical churn gap among eligible customers: "
              f"{100 * (current - with_support):+.1f} percentage points "
              f"({current:.1%} to {with_support:.1%}).")
        print(f"   Compared customers with the same internet type and similar tenure,")
        print(f"   covering {covered:,} of {eligible:,} first-year monthly customers")
        print("   who have internet service and lack tech support.")
    else:
        print("   There are no comparable customers with tech support.")


def contract_offer(customers):
    groups = defaultdict(lambda: defaultdict(list))
    for tenure, internet, contract, _, churned in customers:
        if contract in ("Month_to_month", "One_year"):
            groups[tenure_band(tenure), INTERNET[internet]][contract].append(churned)

    ranked = []
    for (band, internet), contracts in groups.items():
        monthly, annual = contracts["Month_to_month"], contracts["One_year"]
        if min(len(monthly), len(annual)) >= MIN_GROUP:
            monthly_rate, annual_rate = mean(monthly), mean(annual)
            ranked.append((monthly_rate - annual_rate, band, internet,
                           monthly_rate, annual_rate, len(monthly), len(annual)))

    print("\n2. Discount to switch to a one-year contract")
    print("   Biggest historical churn drops by tenure and internet service")
    for drop, band, internet, monthly, annual, n_monthly, n_annual in sorted(
        ranked, reverse=True
    )[:5]:
        print(f"   {band}, {internet}: {100 * drop:+.1f} percentage points "
              f"({monthly:.1%} monthly vs {annual:.1%} one-year, "
              f"{n_monthly:,} vs {n_annual:,} customers).")
    print(f"   Ranked segments with at least {MIN_GROUP} customers on each contract.")
    print(f"   {len(groups) - len(ranked)} of {len(groups)} segments fell below that cutoff.")


def main():
    table = ezr.Tbl(ezr.csv(str(DATA)))
    fields = ("tenure", "internetService", "contract", "techSupport", "churn")
    columns = [table.names.index(field) for field in fields]
    customers = []
    for row in table.rows:
        tenure, internet, contract, support, churn = (row[i] for i in columns)
        if (isinstance(tenure, (int, float)) and internet in INTERNET
                and contract != "?" and churn in ("Yes", "No")):
            customers.append((tenure, internet, contract, support, churn == "Yes"))

    support_offer(customers)
    contract_offer(customers)
    print("\nCustomers chose their existing plans and add-ons. These historical")
    print("comparisons can guide a small randomized pilot, which would measure how")
    print("much each offer changes churn and how many customers accept it.")


if __name__ == "__main__":
    main()
