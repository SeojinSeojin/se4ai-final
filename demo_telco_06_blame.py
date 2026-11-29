"""Compare established customers and assess paperless billing by demographic."""

import pandas as pd
from sklearn.compose import make_column_transformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_marketing_03_certify import compare
from demo_telco_01_remember import DATA
from demo_telco_02_remember import MONTHLY_BILL
from demo_telco_04_remember_guess import PLAN_FIELDS


BILLING = "paperlessBilling"
DEMOGRAPHICS = ["SeniorCitizen", "gender", "partner", "dependents"]


def compare_tenure(customers):
    tenure = customers["tenure"]
    left = customers["churn"].eq("Yes")
    traits = pd.DataFrame({
        "Month-to-month contract": customers["contract"].eq("Month_to_month"),
        "Fiber internet": customers["internetService"].eq("Fiber_optic"),
        "Has tech support": customers["techSupport"].eq("Yes"),
        "Pays by electronic check": customers["paymentMethod"].eq("Electronic_check"),
    }).astype(float)
    mid = tenure.between(36, 59)
    longer = tenure.ge(60)

    print("What separates customers who leave after several years from longer-staying customers?")
    print("Customers who left at 36–59 months vs. customers still with us at 60+ months.")
    compare(traits[mid & left], traits[longer & ~left], list(traits), rates=True)
    monthly = traits["Month-to-month contract"]
    print(f"  Even within 36–59 months, {monthly[mid & left].mean():.1%} of those who left "
          f"were month-to-month, versus {monthly[mid & ~left].mean():.1%} of those still with us.")
    print("  Contract type is a practical flag for focusing retention outreach among "
          "established customers.")


def assess_billing(customers):
    # Fit separately so the paperless association can differ by demographic group.
    preprocessing = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         make_column_selector(dtype_include="number")),
        (make_pipeline(SimpleImputer(strategy="most_frequent"),
                       OneHotEncoder(handle_unknown="ignore")),
         make_column_selector(dtype_include=object)),
    )
    model = make_pipeline(preprocessing, LogisticRegression(max_iter=1000))
    groups = {
        "Seniors": customers["SeniorCitizen"].eq(1),
        "Customers with neither a partner nor dependents": (
            customers["partner"].eq("No") & customers["dependents"].eq("No")
        ),
    }
    overall = customers["churn"].eq("Yes").mean()
    print("\nIs paperless billing linked to higher churn among high-risk demographics?")
    print(f"  Overall, {overall:.1%} of customers left. The two groups below can overlap.")
    for label, mask in groups.items():
        group = customers.loc[mask & customers[BILLING].isin(["Yes", "No"])]
        left = group["churn"].eq("Yes")
        features = group[[*DEMOGRAPHICS, *PLAN_FIELDS, "tenure", MONTHLY_BILL, BILLING]]
        model.fit(features, left)
        paperless, paper = [
            model.predict_proba(features.assign(**{BILLING: choice}))[:, 1].mean()
            for choice in ("Yes", "No")
        ]
        print(f"  {label} ({len(group):,} customers, {left.mean():.1%} left overall)")
        print(f"    Adjusted share who left: {paperless:.2%} with paperless billing vs. "
              f"{paper:.2%} without ({100 * (paperless - paper):+.1f} percentage points).")

    print("  The estimates compare both billing options for the same mix of customers, "
          "holding demographics, time as a customer, plan, monthly bill and payment method fixed.")
    print("  These records show associations. Whether changing billing would prevent "
          "customers from leaving remains unknown.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    # Tenure is stored under a lowercase header and represents months.
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    compare_tenure(customers)
    assess_billing(customers)


if __name__ == "__main__":
    main()
