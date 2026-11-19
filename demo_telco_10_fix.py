"""Estimate two retention scenarios from historical Telco customer records."""

import pandas as pd

from demo_telco_01_remember import DATA
from demo_telco_04_remember_guess import BILL
from demo_telco_05_blame import fit_churn
from demo_telco_07_blame import BASE_SERVICES, CONTROLS, STREAMING, mean_risk

CONTRACT = "contract"
MONTHLY = "Month_to_month"
ANNUAL = "One_year"
SUPPORT = "techSupport"
INTERNET = "internetService"
FEATURES = CONTROLS + BASE_SERVICES + STREAMING + [BILL]
PLANS = {"DSL": "DSL", "Fiber_optic": "Fiber", "No": "No internet"}
MIN_GROUP = 30


def scenario(customers, field, before, after):
    features = customers[FEATURES]
    model = fit_churn(features, customers["churn"].eq("Yes"))
    eligible = features.loc[features[field].eq(before)]
    return mean_risk(model, eligible), mean_risk(model, eligible, **{field: after})


def change_label(before, after):
    points = 100 * (before - after)
    direction = "drop" if points >= 0 else "increase"
    return f"{before:.1%} to {after:.1%} ({abs(points):.1f} percentage-point {direction})"


def print_support(customers):
    first_year = customers.loc[
        customers[CONTRACT].eq(MONTHLY) & customers["Tenure"].between(0, 12)
        & customers[INTERNET].isin(["DSL", "Fiber_optic"])
        & customers[SUPPORT].isin(["No", "Yes"])
    ]
    eligible = first_year[SUPPORT].eq("No").sum()
    before, after = scenario(first_year, SUPPORT, "No", "Yes")
    print("How much might free tech support reduce first-year churn?")
    print(f"  For {eligible:,} month-to-month internet customers in months 0–12 without")
    print(f"  tech support, estimated churn goes from {change_label(before, after)}.")
    print("  This assumes everyone eligible takes the add-on and their monthly bill stays the same.")
    print("  Customers with tech support already or without internet are outside this estimate.")


def print_contract(customers):
    comparable = customers.loc[customers[CONTRACT].isin([MONTHLY, ANNUAL])]
    tenure = pd.cut(comparable["Tenure"], [-1, 12, 36, float("inf")],
                    labels=["0–12 months", "13–36 months", "37+ months"])
    ranked, sparse = [], []
    for (plan, age), group in comparable.groupby([INTERNET, tenure], observed=True):
        if plan not in PLANS:
            continue
        label = f"{PLANS[plan]}, {age}"
        monthly = group[CONTRACT].eq(MONTHLY).sum()
        annual = group[CONTRACT].eq(ANNUAL).sum()
        if min(monthly, annual) < MIN_GROUP:
            sparse.append(label)
            continue
        before, after = scenario(group, CONTRACT, MONTHLY, ANNUAL)
        ranked.append((before - after, label, monthly, before, after))

    print("\nWhich segments might benefit most from a switch to a one-year contract?")
    print("  Ranked by estimated churn reduction if customers switch at the same monthly bill.")
    for _, label, monthly, before, after in sorted(ranked, reverse=True):
        print(f"  {label} | {monthly:,} month-to-month customers | {change_label(before, after)}")
    print(f"  Fewer than {MIN_GROUP} records on at least one contract type in "
          f"{'; '.join(sparse)}.")
    print("  The file gives no way to estimate discount take-up or how much to offer.")


def main():
    customers = pd.read_csv(DATA, na_values="?").rename(columns={"tenure": "Tenure"})
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    for column in FEATURES:
        if column[0].isupper():
            customers[column] = pd.to_numeric(customers[column], errors="coerce")
        else:
            customers[column] = customers[column].fillna("Unknown")

    print_support(customers)
    print_contract(customers)
    print("\nThese estimates compare historical customers with similar recorded plans, bills")
    print("and account details. Test both offers in a small randomized pilot to measure")
    print("how many customers accept and how much churn actually changes.")


if __name__ == "__main__":
    main()
