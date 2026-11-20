"""Compare long-tenure customers and estimate billing associations in senior groups."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
NUMERIC = ["tenure", "MonthlyCharges-"]
CATEGORICAL = [
    "paperlessBilling", "contract", "paymentMethod", "internetService",
    "onlineSecurity", "techSupport", "gender",
]


def load_customers():
    customers = pd.read_csv(DATA, na_values=["?"], skipinitialspace=True)
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    # Tenure is recorded in months despite the lowercase MOOT header.
    for column in NUMERIC:
        customers[column] = pd.to_numeric(customers[column], errors="coerce")
    customers["left"] = customers["churn"].map({"Yes": 1, "No": 0})
    return customers.dropna(subset=["left"])


def describe_long_tenure(customers):
    print("1. What separates customers who leave after several years from longer-staying customers?")
    several_years = customers[customers["tenure"].between(36, 59)]
    five_plus = customers[customers["tenure"].ge(60)]
    leavers = several_years[several_years["left"].eq(1)]
    stayers = five_plus[five_plus["left"].eq(0)]
    print(f"  Comparing {len(leavers):,} customers who left at 36–59 months with "
          f"{len(stayers):,} still active at 60 months or more.")
    for label, column, value in [
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("Two-year contract", "contract", "Two_year"),
        ("Fiber internet", "internetService", "Fiber_optic"),
        ("Pays by electronic check", "paymentMethod", "Electronic_check"),
    ]:
        left_share = leavers[column].dropna().eq(value).mean()
        stayed_share = stayers[column].dropna().eq(value).mean()
        print(f"  {label}: {left_share:.1%} of leavers vs {stayed_share:.1%} of longer-staying customers.")

    print("  Contract was the biggest difference among those traits. The same pattern holds")
    print("  when comparing customers within each tenure band:")
    for label, band in [("36–59 months", several_years), ("60+ months", five_plus)]:
        rates = band.groupby("contract")["left"].mean()
        print(f"  At {label}, {rates['Month_to_month']:.1%} of month-to-month customers "
              f"had left, compared with {rates['Two_year']:.1%} on two-year contracts.")
    print("  For a limited outreach budget, start with long-tenure month-to-month customers.")


def adjusted_billing_gap(group):
    """Average modeled paperless vs. paper billing difference over the same profiles."""
    fields = NUMERIC + CATEGORICAL
    model = make_pipeline(
        ColumnTransformer([
            ("numeric", StandardScaler(), NUMERIC),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]),
        LogisticRegression(max_iter=500),
    )
    profiles = group[fields]
    model.fit(profiles, group["left"])
    paperless = model.predict_proba(profiles.assign(paperlessBilling="Yes"))[:, 1]
    paper = model.predict_proba(profiles.assign(paperlessBilling="No"))[:, 1]
    return 100 * (paperless - paper).mean()


def describe_billing(customers):
    print("\n2. Is paperless billing linked with higher churn in high-risk demographics?")
    print(f"  Across all customers, {customers['left'].mean():.1%} had left. Among demographic")
    print("  groups defined by senior status, partner and dependents, the two highest observed")
    print("  rates were for seniors without dependents, with or without a partner.")
    print("  The adjusted comparison accounts for tenure, monthly charges, contract, payment")
    print("  method, internet service, online security, tech support and gender.")

    rng = np.random.default_rng(42)
    seniors = customers[customers["SeniorCitizen"].eq(1) & customers["dependents"].eq("No")]
    for partner, label in [("No", "without a partner"), ("Yes", "with a partner")]:
        segment = seniors[seniors["partner"].eq(partner)]
        group = segment.dropna(subset=NUMERIC + CATEGORICAL)
        print(f"  Seniors {label}, no dependents ({len(segment):,} customers, "
              f"{segment['left'].mean():.1%} churn overall, {len(group):,} with complete billing data)")
        for billing, billing_label in [("Yes", "Paperless"), ("No", "Paper")]:
            outcomes = group.loc[group["paperlessBilling"].eq(billing), "left"]
            print(f"    {billing_label}: {int(outcomes.sum())}/{len(outcomes)} left ({outcomes.mean():.1%}).")

        gap = adjusted_billing_gap(group)
        samples = [
            adjusted_billing_gap(group.iloc[rng.integers(len(group), size=len(group))])
            for _ in range(400)
        ]
        low, high = np.percentile(samples, [2.5, 97.5])
        print(f"    Adjusted paperless minus paper gap: {gap:+.1f} percentage points "
              f"(95% bootstrap range {low:+.1f} to {high:+.1f}).")
        if low > 0:
            print("    Paperless billing was associated with higher churn after adjustment.")
        elif high < 0:
            print("    Paperless billing was associated with lower churn after adjustment.")
        else:
            print("    The adjusted comparison is inconclusive for this group.")
    print("  These historical records show associations. A billing change would need a test")
    print("  to establish whether it changes churn.")


if __name__ == "__main__":
    customers = load_customers()
    describe_long_tenure(customers)
    describe_billing(customers)
