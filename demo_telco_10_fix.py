"""Estimate churn differences for two telecom offers from historical accounts."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
ACCOUNT_FEATURES = [
    "gender", "SeniorCitizen", "partner", "dependents", "tenure",
    "phoneService", "multipleLines", "internetService",
]
MIN_ARM_SIZE = 30
TENURE_BANDS = ["0–12 months", "13–24 months", "25+ months"]
SERVICES = {"DSL": "DSL", "Fiber_optic": "Fiber optic", "No": "No internet"}


def load_accounts():
    accounts = pd.read_csv(DATA, na_values="?")
    accounts = accounts.drop(columns=[name for name in accounts if name.endswith("X")])
    for name in accounts:
        if name[0].isupper():
            accounts[name] = pd.to_numeric(accounts[name], errors="coerce")
    # The MOOT header treats tenure as symbolic, but the offers use months.
    accounts["tenure"] = pd.to_numeric(accounts["tenure"], errors="coerce")
    accounts["churn"] = accounts["churn"].map({"Yes": 1, "No": 0})
    return accounts.dropna(subset=["churn", "tenure"])


def adjust_churn(accounts, features, exposed):
    """Build out-of-fold exposure probabilities and churn predictions under exposure."""
    covariates = accounts[features]
    outcome = accounts["churn"].astype(int).to_numpy()
    exposure = exposed.to_numpy(dtype=int)
    numeric = list(covariates.select_dtypes(include="number").columns)
    categorical = [name for name in features if name not in numeric]

    def preprocess():
        return ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
             numeric),
            ("categorical", make_pipeline(
                SimpleImputer(strategy="constant", fill_value="Missing"),
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ), categorical),
        ])

    propensity = np.empty(len(accounts))
    exposed_risk = np.empty(len(accounts))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train, test in folds.split(covariates, 2 * exposure + outcome):
        exposure_model = make_pipeline(preprocess(), LogisticRegression(max_iter=1000))
        exposure_model.fit(covariates.iloc[train], exposure[train])
        propensity[test] = exposure_model.predict_proba(covariates.iloc[test])[:, 1]

        exposed_train = train[exposure[train] == 1]
        churn_model = make_pipeline(
            preprocess(),
            HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=7,
                                           l2_regularization=2, random_state=42),
        )
        churn_model.fit(covariates.iloc[exposed_train], outcome[exposed_train])
        exposed_risk[test] = churn_model.predict_proba(covariates.iloc[test])[:, 1]

    return accounts.assign(exposed=exposure, propensity=propensity, exposed_risk=exposed_risk)


def estimate(accounts):
    """Estimate churn under exposure for comparable currently unexposed accounts."""
    comparable = accounts.loc[accounts["propensity"].between(0.05, 0.95)]
    current = comparable.loc[comparable["exposed"] == 0]
    exposed = comparable.loc[comparable["exposed"] == 1]
    weights = (1 - exposed["propensity"]) / exposed["propensity"]
    if len(current) < MIN_ARM_SIZE or len(exposed) < MIN_ARM_SIZE:
        return None
    if weights.sum() ** 2 / weights.pow(2).sum() < MIN_ARM_SIZE:
        return None

    # Correct the modeled risk using weighted errors among historically exposed accounts.
    correction = np.average(exposed["churn"] - exposed["exposed_risk"], weights=weights)
    return current["churn"].mean(), current["exposed_risk"].mean() + correction, len(current)


def main():
    accounts = load_accounts()
    month_to_month = accounts["contract"].eq("Month_to_month")
    first_year = accounts.loc[
        month_to_month & accounts["tenure"].between(0, 12)
        & accounts["internetService"].isin(["DSL", "Fiber_optic"])
        & accounts["techSupport"].isin(["No", "Yes"])
    ]
    support = adjust_churn(first_year, ACCOUNT_FEATURES, first_year["techSupport"].eq("Yes"))

    print("1. Free tech support in the first year")
    result = estimate(support)
    if result is None:
        print("Too few comparable accounts to estimate a churn change.")
    else:
        before, after, count = result
        total = support["exposed"].eq(0).sum()
        print(f"Among {count:,} of {total:,} first-year month-to-month internet customers "
              "without tech support who had comparable accounts with support:")
        print(f"  Observed churn was {before:.1%}. Estimated churn with support was {after:.1%}.")
        print(f"  That is an estimated {100 * abs(before - after):.1f} percentage-point "
              f"{'drop' if before >= after else 'increase'} if those customers take the add-on.")

    contracts = accounts.loc[
        (month_to_month | accounts["contract"].eq("One_year"))
        & accounts["internetService"].isin(SERVICES)
    ].copy()
    contracts["tenure_band"] = pd.cut(
        contracts["tenure"], [-np.inf, 12, 24, np.inf], labels=TENURE_BANDS,
    )
    contracts = adjust_churn(contracts, ACCOUNT_FEATURES, contracts["contract"].eq("One_year"))

    print("\n2. Segments to prioritize for a one-year contract offer")
    ranked = []
    skipped = []
    for (service, tenure), segment in contracts.groupby(
        ["internetService", "tenure_band"], observed=True,
    ):
        label = f"{SERVICES[service]}, {tenure}"
        result = estimate(segment)
        if result is None:
            skipped.append(label)
            continue
        before, after, count = result
        total = segment["exposed"].eq(0).sum()
        ranked.append((before - after, label, before, after, count, total))

    for drop, label, before, after, count, total in sorted(ranked, reverse=True):
        print(f"  {label}: {before:.1%} observed → {after:.1%} estimated churn "
              f"({100 * abs(drop):.1f} points {'lower' if drop >= 0 else 'higher'}, "
              f"{count:,} of {total:,} month-to-month accounts comparable)")
    if skipped:
        print("  Too few comparable accounts to rank " + "; ".join(skipped) + ".")

    print("\nThese estimates compare similar historical accounts. Customers who chose support")
    print("or a longer contract may differ in ways the data cannot measure. The ranking")
    print("assumes customers switch and does not include discount cost or how many accept.")
    print("A small randomized offer test would measure the actual churn reduction before rollout.")


if __name__ == "__main__":
    main()
