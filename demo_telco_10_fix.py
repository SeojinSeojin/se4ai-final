"""Estimate churn differences for two retention offers using historical records."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "Month_to_month"
ANNUAL = "One_year"
MIN_COMPARISON = 25
# Charges may already reflect the contract or add-on. Customer ID is an identifier.
FEATURES = [
    "gender", "SeniorCitizen", "partner", "dependents", "tenure", "tenure_band",
    "phoneService", "multipleLines", "internetService", "onlineSecurity",
    "onlineBackup", "deviceProtection", "streamingTV", "streamingMovies",
    "paperlessBilling", "paymentMethod",
]


def load_customers():
    customers = pd.read_csv(DATA, na_values="?", keep_default_na=False)
    for name in customers.columns:
        if name[0].isupper() and not name.endswith("X"):
            customers[name] = pd.to_numeric(customers[name], errors="coerce")

    # This file stores tenure as text despite its lowercase MOOT header.
    customers["tenure"] = pd.to_numeric(customers["tenure"], errors="coerce")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["tenure_band"] = pd.cut(
        customers["tenure"], [-1, 12, 24, np.inf],
        labels=["0–12 months", "13–24 months", "25+ months"],
    ).astype(object)
    return customers


def classifier(features):
    numeric = features.select_dtypes(include="number").columns
    symbolic = features.columns.difference(numeric)
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="Missing"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    return make_pipeline(preprocess, LogisticRegression(max_iter=1000))


def estimate(customers, action, new_value, feature_names):
    """Score each customer under both options using models fit on other folds."""
    features = customers[feature_names]
    treated = customers[action].eq(new_value).to_numpy()
    churned = customers["churn"].eq("Yes").to_numpy()
    scores = np.empty((len(customers), 3))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train, test in folds.split(features, 2 * treated + churned):
        for arm in (0, 1):
            arm_train = train[treated[train] == arm]
            model = classifier(features).fit(features.iloc[arm_train], churned[arm_train])
            scores[test, arm] = model.predict_proba(features.iloc[test])[:, 1]
        model = classifier(features).fit(features.iloc[train], treated[train])
        scores[test, 2] = model.predict_proba(features.iloc[test])[:, 1]
    return customers.assign(
        treated=treated, current=scores[:, 0], changed=scores[:, 1],
        comparable=(scores[:, 2] >= 0.05) & (scores[:, 2] <= 0.95),
    )


def rate_summary(group):
    current, changed = group[["current", "changed"]].mean()
    return (
        f"{current:.1%} to {changed:.1%} "
        f"({100 * abs(current - changed):.1f} percentage point "
        f"{'drop' if current >= changed else 'increase'})"
    )


def report_support(customers):
    eligible = customers[
        customers["contract"].eq(MONTHLY)
        & customers["tenure"].between(0, 12)
        & customers["internetService"].isin(["DSL", "Fiber_optic"])
        & customers["techSupport"].isin(["No", "Yes"])
    ]
    scored = estimate(eligible, "techSupport", "Yes", FEATURES)
    target = scored[~scored["treated"]]
    comparable = target[target["comparable"]]
    print("Free tech support for first-year month-to-month customers")
    if comparable.empty:
        print("  Too few comparable records to estimate a churn change.")
        return
    print(f"  Estimated churn if comparable customers receive support: {rate_summary(comparable)}.")
    print(f"  The estimate covers {len(comparable):,} of {len(target):,} first-year "
          "internet customers who lack support in the sample.")
    print("  Customers who already have support or have no internet service are outside the offer.")


def report_contract(customers):
    eligible = customers[customers["contract"].isin([MONTHLY, ANNUAL])]
    scored = estimate(eligible, "contract", ANNUAL, FEATURES)
    segments = []
    unranked = []
    for (internet, tenure), group in scored.groupby(
        ["internetService", "tenure_band"], dropna=False
    ):
        overlap = group[group["comparable"]]
        target = overlap[~overlap["treated"]]
        annual_count = int(overlap["treated"].sum())
        monthly_count = int((~group["treated"]).sum())
        if not monthly_count:
            continue
        if internet == "No":
            internet = "No internet service"
        label = f"{str(internet).replace('_', ' ')} / {tenure}"
        if min(len(target), annual_count) < MIN_COMPARISON:
            unranked.append(label)
            continue
        drop = (target["current"] - target["changed"]).mean()
        segments.append((drop, label, target, monthly_count, annual_count))

    print("\nDiscount to move month-to-month customers onto one-year contracts")
    print("  Estimated churn if comparable customers switch, ranked by percentage point drop.")
    for _, label, target, monthly_count, annual_count in sorted(
        segments, key=lambda segment: segment[0], reverse=True
    ):
        print(f"  {label}: {rate_summary(target)} "
              f"({len(target):,}/{monthly_count:,} monthly customers covered, "
              f"{annual_count:,} comparable annual customers).")
    if unranked:
        print(f"  Too few comparable records to rank: {', '.join(unranked)}.")
    print("  The data contain no discount or take-up information, so they cannot "
          "estimate the churn drop across everyone offered a discount.")


def main():
    customers = load_customers()
    report_support(customers)
    report_contract(customers)
    print("\nThese estimates compare historical customers with similar recorded profiles. "
          "The snapshot does not establish when customers added support or changed plans. "
          "Customers who selected those options may have been less likely to leave anyway. "
          "Use the estimates to choose where to run a small randomized offer test.")


if __name__ == "__main__":
    main()
