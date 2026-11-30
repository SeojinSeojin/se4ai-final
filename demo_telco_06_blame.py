"""Compare long-tenure accounts and estimate the paperless billing association."""

import pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_marketing_01_remember import load_customers
from demo_telco_01_remember import SERVICES, TELCO_DATA


def long_tenure_profile(customers):
    left = customers["churn"].eq("Yes")
    mid = customers["tenure"].between(36, 59)
    groups = (
        customers.loc[left & mid],
        customers.loc[~left & customers["tenure"].ge(60)],
        customers.loc[~left & mid],
    )
    print("What separates customers who left after several years from longer-term stayers?")
    print("  Columns show customers who left at 3 to under 5 years, stayed at least 5 years,")
    print("  and were still with us at 3 to under 5 years when the data was recorded.")
    print(f"  {'':32} {'Left 3–<5y':>12} {'Stayed 5+y':>12} {'Stayed 3–<5y':>14}")
    counts = [len(group) for group in groups]
    print(f"  {'Customers':32} {counts[0]:12,} {counts[1]:12,} {counts[2]:14,}")
    for field, value, label in [
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("internetService", "Fiber_optic", "Fiber internet"),
        ("paymentMethod", "Electronic_check", "Electronic check"),
        ("techSupport", "Yes", f"Has {SERVICES['techSupport'].lower()}"),
        ("onlineSecurity", "Yes", f"Has {SERVICES['onlineSecurity'].lower()}"),
    ]:
        shares = [group[field].dropna().eq(value).mean() for group in groups]
        print(f"  {label:32} {shares[0]:12.1%} {shares[1]:12.1%} {shares[2]:14.1%}")
    bills = [f"${group['MonthlyCharges'].median():.2f}" for group in groups]
    print(f"  {'Median monthly bill':32} {bills[0]:>12} {bills[1]:>12} {bills[2]:>14}")
    print("  Month-to-month contracts stand out even among accounts in the same tenure range.")
    print("  For limited outreach, start by reviewing month-to-month accounts at 36–59 months.")


def paperless_comparison(customers):
    demographic = ["SeniorCitizen", "partner", "dependents"]
    known = customers.dropna(subset=demographic)
    left = known["churn"].eq("Yes")
    # Use mutually exclusive groups and allow the billing association to differ by group.
    senior = known["SeniorCitizen"].eq(1)
    alone = known["partner"].eq("No") & known["dependents"].eq("No")
    segment = senior.map({True: "Seniors", False: "Non-seniors"}) + alone.map({
        True: " with neither a partner nor dependents",
        False: " with a partner or dependents",
    })
    rates = left.groupby(segment).mean()
    high_risk = rates[rates.gt(left.mean())].sort_values(ascending=False)

    billed = known["paperlessBilling"].isin(["Yes", "No"])
    recorded = known.loc[billed]
    segment = segment.loc[billed]
    features = recorded.drop(columns=["customerID", "churn", "TotalCharges", "paperlessBilling"])
    features = features.assign(billing_group=segment + " | " + recorded["paperlessBilling"])
    prepare = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         make_column_selector(dtype_include="number")),
        (OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude="number")),
    )
    model = make_pipeline(prepare, LogisticRegression(max_iter=1000))
    model.fit(features, left.loc[billed])

    print("\nDoes paperless billing increase churn risk in higher-risk demographic groups?")
    print(f"  Higher risk means observed churn above the {left.mean():.1%} overall rate among")
    print("  customers with known demographics. Groups use senior and household status.")
    print("  The estimates compare paperless and paper billing for the same mix of accounts")
    print("  in each group, accounting for tenure, contract, services, monthly bill and payment method.")
    for name, observed in high_risk.items():
        accounts = features.loc[segment.eq(name)]
        counts = recorded.loc[accounts.index, "paperlessBilling"].value_counts()
        if not {"Yes", "No"}.issubset(counts.index):
            print(f"  {name} ({observed:.1%} overall) has too little billing data to compare.")
            continue
        paperless, paper = [
            model.predict_proba(accounts.assign(billing_group=f"{name} | {choice}"))[:, 1].mean()
            for choice in ("Yes", "No")
        ]
        print(f"  {name} ({observed:.1%} overall)")
        print(f"    Paperless {paperless:.1%} (n={counts['Yes']:,}) vs. paper {paper:.1%} "
              f"(n={counts['No']:,}), a {100 * (paperless - paper):+.1f} percentage point gap.")
    print("  These historical records cannot show whether switching billing would change churn.")


def main():
    customers = load_customers(TELCO_DATA)
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    long_tenure_profile(customers)
    paperless_comparison(customers)


if __name__ == "__main__":
    main()
