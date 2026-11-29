"""Compare long-tenure accounts and estimate the paperless billing churn gap."""

from pathlib import Path

import pandas as pd

from demo_marketing_02_guess import RESPONSE
from demo_marketing_04_flow import fit_coupon_model
from demo_telco_03_remember import CHARGES


BILLING = "paperlessBilling"


def describe_tenure(customers):
    months = pd.to_numeric(customers["tenure"], errors="coerce")
    left = customers["churn"].eq("Yes")
    mid_tenure = months.between(36, 59)
    groups = [
        customers.loc[left & mid_tenure],
        customers.loc[~left & months.ge(60)],
        customers.loc[~left & mid_tenure],
    ]
    print("1. What separates customers who leave after several years from those who stay longer?")
    print(f"Left at 3 to under 5 years ({len(groups[0]):,}) vs. still active at 5+ years "
          f"({len(groups[1]):,}). Also shown are active customers at 3 to under 5 years "
          f"({len(groups[2]):,}) for a comparison at similar tenure.")
    print("Figures are in that order: left / stayed longer / active at similar tenure.")
    for field, value, label in [
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("internetService", "Fiber_optic", "Fiber internet"),
        ("onlineSecurity", "No", "Had internet without online security"),
        ("techSupport", "No", "Had internet without tech support"),
    ]:
        shares = [group[field].dropna().eq(value).mean() for group in groups]
        print(f"  {label} — " + " / ".join(f"{share:.1%}" for share in shares))
    print("  Median monthly bill — " + " / ".join(f"${group[CHARGES].median():.2f}" for group in groups))
    print("Month-to-month contracts are much more common among those who left, even "
          "compared with active customers in the same tenure range. That gives John "
          "a way to prioritize outreach to established accounts.")


def compare_billing(customers):
    print("\n2. Is paperless billing linked to higher churn in high-risk demographic groups?")
    left = customers["churn"].eq("Yes")
    print(f"Overall, {left.mean():.1%} of customers left. We look at seniors and customers "
          "with neither a partner nor dependents. These groups can overlap.")
    print("We estimate both billing options for the same accounts, keeping recorded details "
          "such as tenure, contract, services, monthly bill and payment method fixed.")
    for label, mask in [
        ("Seniors", customers["SeniorCitizen"].eq(1)),
        ("Customers with neither a partner nor dependents",
         customers["partner"].eq("No") & customers["dependents"].eq("No")),
    ]:
        group = customers.loc[mask & customers[BILLING].isin(["Yes", "No"])]
        departed = left.loc[group.index]
        predictors = group.drop(columns=["customerID", "churn", "TotalCharges-", BILLING])
        predictors = predictors.loc[:, ~predictors.columns.str.endswith("X")]
        # Tenure is stored as symbolic in MOOT, but the values are elapsed months.
        predictors["months"] = pd.to_numeric(predictors.pop("tenure"), errors="coerce")
        features = pd.get_dummies(predictors, dtype=float, dummy_na=True)
        features[BILLING] = group[BILLING].eq("Yes").astype(float)
        model = fit_coupon_model(features.assign(**{RESPONSE: departed}), list(features))
        paper, paperless = [
            model.predict_proba(features.assign(**{BILLING: option}))[:, 1].mean()
            for option in (0.0, 1.0)
        ]
        counts = group[BILLING].value_counts()
        gap = 100 * (paperless - paper)
        direction = "higher" if gap >= 0 else "lower"
        print(f"  {label} — {departed.mean():.1%} left overall "
              f"({counts['Yes']:,} paperless, {counts['No']:,} paper). Adjusted estimates "
              f"were {paperless:.1%} with paperless and {paper:.1%} with paper "
              f"({abs(gap):.1f} percentage points {direction} with paperless).")
    print("These are associations from customer records. A small randomized test of "
          "offering paper bills could measure whether a billing change actually improves retention.")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    customers = pd.read_csv(path, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    describe_tenure(customers)
    compare_billing(customers)


if __name__ == "__main__":
    main()
