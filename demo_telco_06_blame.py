"""Describe long-tenure churn and estimate the paperless billing association."""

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
TARGET = "churn"


def load_customers():
    customers = pd.read_csv(DATA, na_values=["?", " "])
    ignored = [name for name in customers if name.endswith("X")]
    customers = customers.drop(columns=["customerID", *ignored])
    for name in customers:
        if name[0].isupper() or name == "tenure":
            customers[name] = pd.to_numeric(customers[name], errors="raise")
    return customers.loc[customers[TARGET].isin(["Yes", "No"])].copy()


def describe_long_tenure(customers):
    mid = customers.loc[customers["tenure"].between(36, 59)]
    leavers = mid.loc[mid[TARGET].eq("Yes")]
    peers = mid.loc[mid[TARGET].eq("No")]
    longer = customers.loc[customers["tenure"].ge(60) & customers[TARGET].eq("No")]

    print("1. What separates customers who leave after several years?")
    print(f"Compared {len(leavers):,} customers who left at 36–59 months with "
          f"{len(longer):,} still active at 60+ months.")
    print(f"Also shown are {len(peers):,} active customers at 36–59 months "
          "for a comparison within the same tenure range.")
    print(f"{'Customer characteristic':<31} {'Left 36–59':>11} "
          f"{'Active 60+':>11} {'Active 36–59':>13}")
    for label, column, value in [
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("Fiber internet", "internetService", "Fiber_optic"),
        ("No tech support", "techSupport", "No"),
        ("No online security", "onlineSecurity", "No"),
        ("Pays by electronic check", "paymentMethod", "Electronic_check"),
    ]:
        rates = [group[column].dropna().eq(value).mean()
                 for group in (leavers, longer, peers)]
        print(f"{label:<31} {rates[0]:>11.1%} {rates[1]:>11.1%} {rates[2]:>13.1%}")
    charges = [group["MonthlyCharges-"].median() for group in (leavers, longer, peers)]
    print(f"{'Median monthly bill':<31} " + " ".join(
        f"{amount:>{width}}" for amount, width in
        zip((f"${charge:.2f}" for charge in charges), (11, 11, 13))
    ))
    print("Month-to-month plans stand out even within the 36–59 month range. "
          "For a small retention pilot, start with a plan and bill review for "
          "established month-to-month customers. Active accounts could still leave later.")


def billing_estimate(group, rng):
    # Fit each demographic group separately so the billing association can vary by group.
    numeric = ["tenure", "MonthlyCharges-"]
    categorical = ["gender", "contract", "paymentMethod", "internetService",
                   "phoneService", "multipleLines", "techSupport", "onlineSecurity",
                   "onlineBackup", "deviceProtection", "streamingTV", "streamingMovies"]
    # Cumulative charges mostly reflect tenure and monthly charges, already included.
    encoder = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
         numeric),
        ("categorical", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                      OneHotEncoder(handle_unknown="ignore")), categorical),
        ("billing", "passthrough", ["paperless"]),
    ])
    group = group.assign(paperless=group[BILLING].eq("Yes").astype(int))
    observed = encoder.fit_transform(group)
    paperless = encoder.transform(group.assign(paperless=1))
    paper = encoder.transform(group.assign(paperless=0))
    churn = group[TARGET].eq("Yes").to_numpy()

    def adjusted_gap(rows):
        model = LogisticRegression(solver="liblinear").fit(observed[rows], churn[rows])
        return (model.predict_proba(paperless[rows])[:, 1] -
                model.predict_proba(paper[rows])[:, 1]).mean()

    gap = adjusted_gap(np.arange(len(group)))
    samples = [adjusted_gap(rng.integers(len(group), size=len(group))) for _ in range(400)]
    return gap, np.quantile(samples, [0.025, 0.975])


def describe_billing(customers):
    eligible = customers.dropna(subset=DEMOGRAPHICS)
    eligible = eligible.loc[eligible[BILLING].isin(["Yes", "No"])]
    discovery, estimation = train_test_split(
        eligible, test_size=0.5, random_state=42, stratify=eligible[TARGET]
    )
    discovery = discovery.assign(left=discovery[TARGET].eq("Yes"))
    counts = discovery.groupby([*DEMOGRAPHICS, BILLING]).size().unstack(fill_value=0)
    supported = counts.index[counts[["Yes", "No"]].min(axis=1).ge(40)]
    rates = discovery.groupby(DEMOGRAPHICS)["left"].mean().loc[supported]
    high_risk = rates.nlargest(2)
    rng = np.random.default_rng(42)

    print("\n2. Is paperless billing linked to more churn in high-risk groups?")
    print("High risk means the two groups with the highest overall churn in the "
          "first half of the data, among groups with at least 40 customers on "
          "each billing option. The comparisons below use the other half.")
    intervals = []
    for (senior, partner, dependents), discovery_rate in high_risk.items():
        group = estimation.loc[
            estimation["SeniorCitizen"].eq(senior)
            & estimation["partner"].eq(partner)
            & estimation["dependents"].eq(dependents)
        ]
        age = "Seniors" if senior else "Non-seniors"
        household = f"{'with' if partner == 'Yes' else 'without'} a partner and "
        household += "with dependents" if dependents == "Yes" else "without dependents"
        print(f"  {age} {household} ({discovery_rate:.1%} churn in the first half)")
        for option, label in [("Yes", "Paperless"), ("No", "Paper billing")]:
            rows = group.loc[group[BILLING].eq(option), TARGET]
            print(f"    {label:<14} {rows.eq('Yes').mean():.1%} left (n={len(rows):,})")
        gap, (low, high) = billing_estimate(group, rng)
        intervals.append((low, high))
        print(f"    Adjusted difference, paperless minus paper: {100 * gap:+.1f} "
              f"percentage points (95% bootstrap interval {100 * low:+.1f} "
              f"to {100 * high:+.1f}).")
    print("The adjustment compares the two options for customers with the same "
          "tenure, monthly bill, contract, payment method, services and gender.")
    if intervals and all(low <= 0 <= high for low, high in intervals):
        print("Both adjusted ranges include zero. These data give no clear evidence "
              "of higher churn with paperless billing in either group.")
    print("The records can show an association. Whether switching billing options "
          "changes churn would require a controlled test.")


if __name__ == "__main__":
    customers = load_customers()
    describe_long_tenure(customers)
    describe_billing(customers)
