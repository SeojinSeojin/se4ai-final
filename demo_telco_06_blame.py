"""Compare long-tenure customers and assess paperless billing in higher-risk groups."""

import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import log_loss

from demo_marketing_01_remember import load_customers
from demo_telco_01_remember import GROUPS
from demo_telco_05_blame import fit_churn


BILLING = "paperlessBilling"
CONTROLS = [
    "SeniorCitizen", "gender", "partner", "dependents", "tenure", "contract",
    "internetService", "techSupport", "onlineSecurity", "paymentMethod", "MonthlyCharges-",
]


def report_long_tenure(customers):
    tenure = customers["tenure"]
    left = customers.loc[customers.churn.eq("Yes") & tenure.ge(36)]
    stayed = customers.loc[customers.churn.eq("No") & tenure.ge(60)]
    print("What separates customers who left after several years from longer-staying customers?")
    print(f"  Compared {len(left):,} customers who left after 3+ years with "
          f"{len(stayed):,} who were still with us after 5+ years.")
    print(f"  Median time with us was {left.tenure.median():g} vs. "
          f"{stayed.tenure.median():g} months, respectively.")
    print("  Share of each group with the feature, among accounts with it recorded:")
    for column, (value, label, _) in GROUPS.items():
        left_share = left[column].dropna().eq(value).mean()
        stayed_share = stayed[column].dropna().eq(value).mean()
        print(f"    {label.capitalize()} — {left_share:.1%} left group vs. "
              f"{stayed_share:.1%} stayed group")
    print(f"  Median monthly bill was ${left['MonthlyCharges-'].median():.2f} vs. "
          f"${stayed['MonthlyCharges-'].median():.2f}.")
    five_years = customers.loc[tenure.ge(60)].dropna(subset=["contract"])
    month_to_month = five_years.contract.eq(GROUPS["contract"][0])
    churn = five_years.churn.eq("Yes")
    print(f"  Even among customers with 5+ years, {churn[month_to_month].mean():.1%} "
          "of month-to-month customers left, compared with "
          f"{churn[~month_to_month].mean():.1%} on fixed terms.")


def report_billing(customers):
    print("\nIs paperless billing linked to more churn in higher-risk demographics?")
    print(f"  Overall, {customers.churn.eq('Yes').mean():.1%} of customers left.")
    print("  The groups below can overlap. Adjusted rates compare billing options "
          "for the same mix of tenure, contracts, services, payment methods, "
          "monthly charges and demographics.")
    groups = {
        "Senior citizens": customers.SeniorCitizen.eq(1),
        "Customers with neither a partner nor dependents":
            customers.partner.eq("No") & customers.dependents.eq("No"),
    }
    for label, mask in groups.items():
        group = customers.loc[mask]
        accounts = group.loc[group[BILLING].isin(["Yes", "No"]),
                             [*CONTROLS, BILLING, "churn"]].dropna()
        left = accounts.churn.eq("Yes")
        features = accounts.drop(columns="churn")
        controls = features.drop(columns=BILLING)
        full = fit_churn(features, left)
        baseline = fit_churn(controls, left)
        full_loss = log_loss(left, full.predict_proba(features), normalize=False)
        base_loss = log_loss(left, baseline.predict_proba(controls), normalize=False)
        p_value = chi2.sf(2 * (base_loss - full_loss), 1)
        paperless, paper = [
            full.predict_proba(features.assign(paperlessBilling=option))[:, 1].mean()
            for option in ("Yes", "No")
        ]
        if p_value < 0.05:
            direction = "higher" if paperless > paper else "lower"
            conclusion = f"Paperless billing was linked to {direction} churn."
        else:
            conclusion = "The adjusted difference was statistically inconclusive."
        print(f"  {label} — {group.churn.eq('Yes').mean():.1%} left overall.")
        print(f"    Adjusted churn was {paperless:.1%} with paperless billing vs. "
              f"{paper:.1%} with paper ({100 * (paperless - paper):+.1f} percentage "
              f"points, {len(accounts):,} complete accounts, p = {p_value:.2g}).")
        print(f"    {conclusion}")
    print("  These records show associations. A controlled trial would be needed "
          "to tell whether switching billing formats changes churn.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers.churn.isin(["Yes", "No"])].copy()
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    report_long_tenure(customers)
    report_billing(customers)


if __name__ == "__main__":
    main()
