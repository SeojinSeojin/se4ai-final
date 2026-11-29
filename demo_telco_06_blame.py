"""Compare veteran customers and estimate the paperless billing association."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEMOGRAPHICS = ["SeniorCitizen", "partner", "dependents"]
BILLING = "paperlessBilling"


def load_customers():
    customers = pd.read_csv(DATA, na_values=["?"], dtype=str)
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    for name in customers:
        if name[0].isupper() or name == "tenure":
            # The file labels tenure as symbolic, but its values are months.
            customers[name] = pd.to_numeric(customers[name], errors="coerce")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes")
    return customers


def veteran_comparison(customers):
    veterans = customers.loc[customers["tenure"].ge(36)]
    left = veterans.loc[veterans["left"]]
    active = veterans.loc[~veterans["left"]]
    print("1. What separates longtime customers who left from those still with us?")
    print(f"   Among customers with at least 36 months of service, {len(left):,} left "
          f"and {len(active):,} were still active.")
    print(f"   Median tenure was {left['tenure'].median():.0f} months for leavers "
          f"and {active['tenure'].median():.0f} months for active customers.")
    print("   Share of each group with the following account features:")
    print(f"   {'Account feature':<36} {'Left':>8} {'Active':>8}")
    features = [
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("Electronic check payment", "paymentMethod", "Electronic_check"),
        ("Fiber internet", "internetService", "Fiber_optic"),
        ("No tech support", "techSupport", "No"),
        ("No online security", "onlineSecurity", "No"),
    ]
    for label, column, value in features:
        leaver_share = left[column].dropna().eq(value).mean()
        active_share = active[column].dropna().eq(value).mean()
        print(f"   {label:<36} {leaver_share:>8.1%} {active_share:>8.1%}")

    print("   Churn share within each tenure band, by contract:")
    for lower, upper in [(36, 47), (48, 59), (60, 72)]:
        band = veterans.loc[veterans["tenure"].between(lower, upper)]
        rolling = band.loc[band["contract"].eq("Month_to_month"), "left"]
        fixed = band.loc[band["contract"].isin(["One_year", "Two_year"]), "left"]
        print(f"   {lower}–{upper} months: {rolling.mean():.1%} month-to-month "
              f"(n={len(rolling):,}), {fixed.mean():.1%} on a term contract "
              f"(n={len(fixed):,}).")
    print("   For a limited outreach budget, start with longtime customers on "
          "month-to-month plans.")
    print("   These are observed account differences. Active customers' eventual "
          "departure dates are unknown.")


def adjusted_billing_gap(group, rng):
    # Fit a separate model within each demographic group so that billing and
    # account characteristics can have different associations in each group.
    numeric = ["tenure", "MonthlyCharges-"]
    categorical = ["contract", "internetService", "paymentMethod"]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"),
                                  StandardScaler()), numeric),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(sparse_output=False)), categorical),
    ])
    controls = preprocess.fit_transform(group)
    billing = group[BILLING].eq("Yes").to_numpy()
    outcome = group["left"].to_numpy()
    observed = np.column_stack([billing, controls])
    paperless = np.column_stack([np.ones(len(group)), controls])
    paper = np.column_stack([np.zeros(len(group)), controls])

    def estimate(rows):
        model = LogisticRegression(max_iter=1000).fit(observed[rows], outcome[rows])
        return (model.predict_proba(paperless[rows])[:, 1]
                - model.predict_proba(paper[rows])[:, 1]).mean()

    estimate_full = estimate(np.arange(len(group)))
    draws = [estimate(rng.integers(len(group), size=len(group))) for _ in range(500)]
    lower, upper = np.percentile(draws, [2.5, 97.5])
    return 100 * np.array([estimate_full, lower, upper])


def billing_comparison(customers):
    print("\n2. Is paperless billing linked to higher churn in high-risk demographics?")
    discovery, evaluation = train_test_split(
        customers, test_size=0.5, stratify=customers["left"], random_state=42
    )
    discovery = discovery.loc[discovery[BILLING].isin(["Yes", "No"])]
    evaluation = evaluation.loc[evaluation[BILLING].isin(["Yes", "No"])]
    groups = discovery.groupby(DEMOGRAPHICS)
    counts = groups[BILLING].value_counts().unstack(fill_value=0)
    eligible = counts.index[counts[["Yes", "No"]].min(axis=1).ge(30)]
    ranked = groups["left"].mean().loc[eligible].nlargest(2)
    print("   We picked the two demographic groups with the highest churn in one "
          "half of the data, requiring at least 30 customers per billing type.")
    print("   The figures below use the other half. Adjusted gaps account for tenure, "
          "contract, internet service, monthly charges and payment method.")
    print(f"   Overall churn in the evaluation sample was {evaluation['left'].mean():.1%}.")
    rng = np.random.default_rng(42)
    lower_bounds = []
    for (senior, partner, dependents), discovery_rate in ranked.items():
        group = evaluation.groupby(DEMOGRAPHICS).get_group((senior, partner, dependents))
        paperless = group.loc[group[BILLING].eq("Yes"), "left"]
        paper = group.loc[group[BILLING].eq("No"), "left"]
        gap, lower, upper = adjusted_billing_gap(group, rng)
        lower_bounds.append(lower)
        label = ("Seniors" if senior else "Non-seniors")
        label += " with a partner" if partner == "Yes" else " without a partner"
        label += " and with dependents" if dependents == "Yes" else " and without dependents"
        print(f"   {label} ({discovery_rate:.1%} churn in the first half):")
        print(f"     {paperless.mean():.1%} churn with paperless billing "
              f"(n={len(paperless)}), {paper.mean():.1%} with paper billing (n={len(paper)}).")
        print(f"     Adjusted gap: {gap:+.1f} percentage points "
              f"(95% bootstrap interval {lower:+.1f} to {upper:+.1f}).")
    if all(bound > 0 for bound in lower_bounds):
        print("   Higher churn with paperless billing persisted after adjustment in both groups.")
    elif any(bound > 0 for bound in lower_bounds):
        print("   The adjusted evidence for higher churn with paperless billing varies by group.")
    else:
        print("   The estimates leave room for no increase in either group after adjustment.")
    print("   The data cannot establish whether switching billing formats would change churn.")


def main():
    customers = load_customers()
    veteran_comparison(customers)
    billing_comparison(customers)


if __name__ == "__main__":
    main()
