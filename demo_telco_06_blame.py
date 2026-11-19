"""Compare long-tenure customers and estimate the paperless billing association."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUTCOME = "churn"
BILLING = "paperlessBilling"
MONTHLY = "MonthlyCharges-"
DEMOGRAPHICS = ["SeniorCitizen", "gender", "partner", "dependents"]
SERVICES = [
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "techSupport", "streamingTV",
    "streamingMovies",
]


def load_customers():
    customers = pd.read_csv(DATA, dtype=str, na_values=["?"])
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    for name in customers.columns:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name], errors="coerce")
    # The file stores tenure as whole months under a lowercase header.
    customers["months"] = pd.to_numeric(customers["tenure"], errors="coerce")
    customers["tenure_band"] = pd.cut(
        customers["months"], bins=[-1, 11, 23, 35, 47, 59, np.inf],
        labels=["0–11", "12–23", "24–35", "36–47", "48–59", "60+"],
    ).astype(object)
    return customers.loc[customers[OUTCOME].isin(["Yes", "No"])].copy()


def report_long_tenure(customers):
    long_tenure = customers.loc[customers["months"].ge(36)]
    leavers = long_tenure.loc[long_tenure[OUTCOME].eq("Yes")]
    stayers = long_tenure.loc[long_tenure[OUTCOME].eq("No")]
    longer_stayers = stayers.loc[stayers["months"].ge(48)]
    print("1. What separates long-tenure leavers from customers who stay longer?")
    print(
        f"We compared {len(leavers):,} customers who left after at least three years "
        f"with {len(longer_stayers):,} still-active customers with at least four years "
        f"of service. Their median tenures were {leavers['months'].median():.0f} "
        f"and {longer_stayers['months'].median():.0f} months, respectively."
    )
    comparisons = [
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("Fiber internet", "internetService", "Fiber_optic"),
        ("Electronic check", "paymentMethod", "Electronic_check"),
        ("Paperless billing", BILLING, "Yes"),
        ("Internet without tech support", "techSupport", "No"),
        ("Internet without online security", "onlineSecurity", "No"),
    ]
    # Match the tenure mix by weighting active-customer rates in each band
    # by the share of leavers in that band with a known value for the feature.
    print("Share of customers with each characteristic")
    print(f"{'Characteristic':34} {'Left':>7} {'Active 4+ yr':>13} {'Active, similar tenure':>23}")
    for label, column, value in comparisons:
        left_known = leavers.dropna(subset=[column])
        active_known = stayers.dropna(subset=[column])
        left_share = left_known[column].eq(value).mean()
        longer_share = longer_stayers[column].dropna().eq(value).mean()
        tenure_weights = left_known["tenure_band"].value_counts(normalize=True)
        active_rates = active_known[column].eq(value).groupby(active_known["tenure_band"]).mean()
        similar_share = active_rates.reindex(tenure_weights.index).dot(tenure_weights)
        print(f"{label:34} {left_share:7.1%} {longer_share:13.1%} {similar_share:23.1%}")
    print(
        "For a small retention pilot, start with long-tenure customers on "
        "month-to-month contracts. Test a targeted outreach offer before spending "
        "on a wider rollout. The table describes customer differences and cannot "
        "establish why anyone left."
    )


def adjusted_billing_gap(group, rng):
    """Standardize predicted churn to the same customers under each billing setting."""
    categorical = [
        *DEMOGRAPHICS, "tenure_band", *SERVICES, "contract", "paymentMethod", BILLING,
    ]
    transformer = ColumnTransformer([
        ("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), categorical),
        ("charge", make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(),
        ), [MONTHLY]),
    ])
    observed = transformer.fit_transform(group)
    paperless = transformer.transform(group.assign(**{BILLING: "Yes"}))
    paper = transformer.transform(group.assign(**{BILLING: "No"}))
    churned = group[OUTCOME].eq("Yes").to_numpy()

    def estimate(rows):
        model = LogisticRegression(solver="liblinear", max_iter=1000)
        model.fit(observed[rows], churned[rows])
        return (model.predict_proba(paperless[rows])[:, 1]
                - model.predict_proba(paper[rows])[:, 1]).mean()

    point = estimate(np.arange(len(group)))
    draws = [estimate(rng.integers(len(group), size=len(group))) for _ in range(300)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return 100 * np.array([point, low, high])


def report_billing(customers):
    print("\n2. Is paperless billing linked to churn in high-risk demographic groups?")
    senior = customers["SeniorCitizen"].eq(1)
    non_senior = customers["SeniorCitizen"].eq(0)
    no_family = customers["partner"].eq("No") & customers["dependents"].eq("No")
    groups = [
        ("Senior citizens", senior),
        ("Non-seniors with no partner or dependents", non_senior & no_family),
    ]
    other = customers.loc[non_senior & ~no_family]
    print(f"Churn among other non-seniors was {other[OUTCOME].eq('Yes').mean():.1%}.")
    rng = np.random.default_rng(42)
    results = []
    for label, mask in groups:
        group = customers.loc[mask]
        paperless = group.loc[group[BILLING].eq("Yes"), OUTCOME].eq("Yes")
        paper = group.loc[group[BILLING].eq("No"), OUTCOME].eq("Yes")
        known_billing = group.loc[group[BILLING].isin(["Yes", "No"])]
        point, low, high = adjusted_billing_gap(known_billing, rng)
        results.append((low, high))
        print(f"  {label} ({group[OUTCOME].eq('Yes').mean():.1%} churn overall)")
        print(f"    Paperless {paperless.mean():.1%} (n={len(paperless):,}) | "
              f"Paper {paper.mean():.1%} (n={len(paper):,})")
        print(f"    Adjusted gap {point:+.1f} percentage points "
              f"(95% bootstrap interval {low:+.1f} to {high:+.1f})")

    print(
        "The adjusted comparison accounts for recorded demographics, tenure, "
        "services, contract, monthly bill and payment method."
    )
    if all(low > 0 for low, _ in results):
        print("Paperless billing was associated with higher churn in both groups after adjustment.")
    elif all(high < 0 for _, high in results):
        print("Paperless billing was associated with lower churn in both groups after adjustment.")
    else:
        print("The adjusted results do not show a clear increase in both groups.")
    print(
        "These customer records cannot tell us whether switching billing formats would "
        "change churn. Keep billing choice in place unless a controlled pilot shows a benefit."
    )


def main():
    customers = load_customers()
    print("Customer churn | retention briefing\n")
    report_long_tenure(customers)
    report_billing(customers)


if __name__ == "__main__":
    main()
