"""Estimate churn differences for two retention offers using historical accounts."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "Month_to_month"
YEARLY = "One_year"
BASE_FEATURES = [
    "gender", "SeniorCitizen", "partner", "dependents", "tenure",
    "phoneService", "multipleLines", "internetService",
]
OTHER_ADD_ONS = [
    "onlineSecurity", "onlineBackup", "deviceProtection", "streamingTV",
    "streamingMovies",
]
MIN_SEGMENT_ACCOUNTS = 30


def load_data():
    data = pd.read_csv(DATA, dtype=str, na_values=["?", "", " "])
    data = data.loc[:, ~data.columns.str.endswith("X")].copy()
    for name in data.columns:
        if name[0].isupper():
            data[name] = pd.to_numeric(data[name], errors="coerce")
    # Tenure is a month count despite its lowercase header.
    data["tenure"] = pd.to_numeric(data["tenure"], errors="coerce")
    return data.loc[data["churn"].isin(["Yes", "No"])].copy()


def classifier(features):
    numeric = [
        name for name in features if name[0].isupper() or name == "tenure"
    ]
    categorical = [name for name in features if name not in numeric]
    preparation = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"),
                                  StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="Missing"),
            OneHotEncoder(handle_unknown="ignore"),
        ), categorical),
    ])
    return make_pipeline(preparation, LogisticRegression(max_iter=1000))


def estimate(data, treated, features):
    """Predict churn under each option on held-out rows, with a support check."""
    data = data.copy()
    x = data[features].copy()
    x["tenure"] = np.log1p(x["tenure"])
    treatment = treated.astype(int).to_numpy()
    churn = data["churn"].eq("Yes").astype(int).to_numpy()
    predictions = np.empty((len(data), 3))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train, test in folds.split(x, 2 * treatment + churn):
        propensity = classifier(features).fit(x.iloc[train], treatment[train])
        predictions[test, 2] = propensity.predict_proba(x.iloc[test])[:, 1]
        for arm in (0, 1):
            rows = train[treatment[train] == arm]
            outcome = classifier(features).fit(x.iloc[rows], churn[rows])
            predictions[test, arm] = outcome.predict_proba(x.iloc[test])[:, 1]

    data[["current_risk", "new_risk", "treatment_probability"]] = predictions
    data["treated"] = treatment.astype(bool)
    # Limit comparisons to profiles with historical examples of both options.
    data["comparable"] = data["treatment_probability"].between(0.05, 0.95)
    return data


def churn_rates(customers):
    current, new = customers[["current_risk", "new_risk"]].mean() * 100
    return current, new, current - new


def print_support_answer(data):
    cohort = data.loc[
        data["contract"].eq(MONTHLY)
        & data["tenure"].between(0, 12)
        & data["internetService"].isin(["DSL", "Fiber_optic"])
        & data["techSupport"].isin(["Yes", "No"])
    ]
    estimates = estimate(cohort, cohort["techSupport"].eq("Yes"),
                         BASE_FEATURES + OTHER_ADD_ONS)
    eligible = estimates.loc[~estimates["treated"]]
    comparable = eligible.loc[eligible["comparable"]]

    print("1. Free tech support for first-year month-to-month customers")
    print("   Eligible customers have internet service and no tech support today.")
    print(f"   Comparable accounts covered {len(comparable):,} of "
          f"{len(eligible):,} eligible customers in the file.")
    if comparable.empty:
        print("   The records are too sparse for a comparable estimate.")
    else:
        current, new, drop = churn_rates(comparable)
        print(f"   Estimated churn goes from {current:.1f}% to {new:.1f}% "
              f"if support is added. Estimated reduction is {drop:.1f} percentage points.")


def print_contract_answer(data):
    cohort = data.loc[
        data["contract"].isin([MONTHLY, YEARLY])
        & data["tenure"].ge(0)
        & data["internetService"].isin(["DSL", "Fiber_optic", "No"])
    ].copy()
    cohort["tenure_band"] = pd.cut(
        cohort["tenure"], [-1, 12, 24, np.inf],
        labels=["First year", "Second year", "Over two years"],
    )
    estimates = estimate(cohort, cohort["contract"].eq(YEARLY), BASE_FEATURES)
    internet_labels = {"DSL": "DSL", "Fiber_optic": "Fiber", "No": "No internet"}
    ranked = []
    skipped = []
    for (tenure, internet), segment in estimates.groupby(
        ["tenure_band", "internetService"], observed=True
    ):
        eligible = segment.loc[~segment["treated"]]
        comparable = eligible.loc[eligible["comparable"]]
        yearly = segment.loc[segment["treated"] & segment["comparable"]]
        if min(len(comparable), len(yearly)) < MIN_SEGMENT_ACCOUNTS:
            skipped.append(f"{tenure}, {internet_labels[internet]}")
            continue
        current, new, drop = churn_rates(comparable)
        ranked.append((drop, tenure, internet_labels[internet], current, new,
                       len(comparable), len(eligible)))

    print("\n2. Which segments could benefit most from moving to a one-year contract?")
    print("   Ranked by estimated churn reduction if comparable monthly customers switch.")
    print("   Segment                    Monthly -> One year    Reduction   Covered")
    for drop, tenure, internet, current, new, covered, total in sorted(
        ranked, reverse=True
    ):
        label = f"{tenure}, {internet}"
        print(f"   {label:<26} {current:5.1f}% -> {new:5.1f}%"
              f"     {drop:+6.1f} pp   {covered:,}/{total:,}")
    if skipped:
        print(f"   Too few comparable accounts to rank {'; '.join(skipped)}.")
        print(f"   Ranking requires {MIN_SEGMENT_ACCOUNTS} comparable accounts "
              "on each contract.")
    print("   Covered counts show comparable monthly accounts out of all monthly "
          "accounts in each segment.")


def main():
    data = load_data()
    print_support_answer(data)
    print_contract_answer(data)
    print("\nBoth estimates compare historical customers with similar recorded "
          "profiles. Customers chose their plans and add-ons, so other differences "
          "may explain some of the estimated churn reduction.")
    print("The file does not measure free offers, discount sizes, or take-up. "
          "The estimates assume customers receive support or actually switch, "
          "so expected savings per offer still depend on uptake and cost.")


if __name__ == "__main__":
    main()
