"""Estimate adjusted churn differences from historical Telco customer records."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "Month_to_month"
MIN_GROUP = 20
OVERLAP = 0.05


def read_customers():
    customers = pd.read_csv(
        DATA, dtype=str, na_values=["?"], keep_default_na=False
    )
    for name in customers:
        customers[name] = customers[name].str.strip().replace("", np.nan)
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name], errors="coerce")
    customers = customers[customers["churn"].isin(["Yes", "No"])].copy()
    # Tenure is symbolic in the source schema. Use a numeric copy for eligibility.
    customers["Months"] = pd.to_numeric(customers["tenure"], errors="coerce")
    return customers


def adjusted_comparison(customers, exposure, active):
    """Build cross-fitted scores targeting customers currently without the offer."""
    # Account ID and billed charges are excluded. Charges can reflect the offer.
    excluded = {"customerID", "churn", exposure, "Months"}
    features = customers[
        [c for c in customers if c not in excluded and not c.endswith(("+", "-", "X"))]
    ]
    # Drop fields fixed by the eligibility rules for this comparison.
    features = features.loc[:, features.nunique() > 1]
    numeric = [c for c in features if c[0].isupper()]
    symbolic = [c for c in features if not c[0].isupper()]
    treatment = customers[exposure].eq(active).to_numpy()
    churn = customers["churn"].eq("Yes").to_numpy(dtype=float)

    def model():
        preprocess = ColumnTransformer(
            [
                ("number", make_pipeline(SimpleImputer(strategy="median"),
                                         StandardScaler()), numeric),
                ("category", make_pipeline(SimpleImputer(strategy="constant",
                                                        fill_value="Missing"),
                                           OneHotEncoder(handle_unknown="ignore")),
                 symbolic),
            ]
        )
        return make_pipeline(preprocess, LogisticRegression(max_iter=1000))

    propensity = np.empty(len(customers))
    risk_with = np.empty(len(customers))
    strata = 2 * treatment + churn.astype(int)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train, test in folds.split(features, strata):
        treated_train = train[treatment[train]]
        propensity[test] = model().fit(
            features.iloc[train], treatment[train]
        ).predict_proba(features.iloc[test])[:, 1]
        risk_with[test] = model().fit(
            features.iloc[treated_train], churn[treated_train]
        ).predict_proba(features.iloc[test])[:, 1]

    comparable = (propensity >= OVERLAP) & (propensity <= 1 - OVERLAP)
    result = customers.copy()
    result["treated"] = treatment
    result["comparable"] = comparable
    result["observed"] = np.where(treatment, 0, churn)
    result["with_offer"] = np.where(
        treatment, (1 - propensity) / propensity * (churn - risk_with), risk_with
    )
    return result


def summarize(group):
    """Estimate the risk difference for comparable, currently untreated customers."""
    eligible = int((~group["treated"]).sum())
    comparable = group[group["comparable"]]
    treated = comparable["treated"].to_numpy()
    current = int((~treated).sum())
    comparisons = int(treated.sum())
    if min(current, comparisons) < MIN_GROUP:
        return None, (current, eligible, comparisons)

    observed = comparable["observed"].sum() / current
    projected = comparable["with_offer"].sum() / current
    drop = observed - projected
    # Ratio-estimator standard error, conditional on the estimated overlap screen.
    score = (comparable["observed"] - comparable["with_offer"]).to_numpy()
    residual = score - drop * (~treated)
    margin = 1.96 * residual.std(ddof=1) * np.sqrt(len(comparable)) / current
    return (observed, projected, drop, margin), (current, eligible, comparisons)


def describe(label, estimate, counts):
    current, eligible, comparisons = counts
    coverage = f"{current:,} of {eligible:,} eligible customers, {comparisons:,} comparison records"
    if estimate is None:
        return f"{label} — too few comparable records ({coverage})."
    observed, projected, drop, margin = (100 * value for value in estimate)
    return (
        f"{label} — {observed:.1f}% observed → {projected:.1f}% estimated churn "
        f"({drop:+.1f} percentage-point reduction, approximate 95% range "
        f"{drop - margin:+.1f} to {drop + margin:+.1f}). "
        f"Based on {coverage}."
    )


def main():
    customers = read_customers()
    print("1. Free tech support for first-year month-to-month customers")
    support = customers.loc[
        customers["contract"].eq(MONTHLY)
        & customers["Months"].between(0, 12)
        & customers["internetService"].isin(["DSL", "Fiber_optic"])
        & customers["techSupport"].isin(["Yes", "No"])
    ]
    support_scores = adjusted_comparison(support, "techSupport", "Yes")
    print(describe("Internet customers who lack tech support", *summarize(support_scores)))

    print("\n2. Moving month-to-month customers onto a one-year contract")
    contracts = customers.loc[
        customers["contract"].isin([MONTHLY, "One_year"])
        & customers["Months"].notna()
        & customers["internetService"].notna()
    ]
    contract_scores = adjusted_comparison(contracts, "contract", "One_year")
    tenure = pd.cut(
        contract_scores["Months"], [-np.inf, 12, 36, np.inf],
        labels=["first year", "13–36 months", "37+ months"],
    )
    service_labels = {"DSL": "DSL", "Fiber_optic": "Fiber optic", "No": "No internet"}
    ranked = []
    sparse = []
    for (service, period), group in contract_scores.groupby(
        ["internetService", tenure], observed=True
    ):
        label = f"{service_labels.get(service, service)}, {period}"
        estimate, counts = summarize(group)
        line = describe(label, estimate, counts)
        if estimate is None:
            sparse.append(line)
        else:
            ranked.append((estimate[2], line))
    print("Segments ranked by estimated churn reduction per customer who switches.")
    for _, line in sorted(ranked, reverse=True):
        print(f"  {line}")
    for line in sparse:
        print(f"  {line}")

    print(
        "\nThese estimates adjust for recorded customer characteristics using "
        "historical comparisons. Customers needed a 5% to 95% estimated chance "
        "of already having the service or contract to enter a comparison, and "
        "each estimate uses at least 20 records in each group. The ranges reflect "
        "sampling uncertainty. Unmeasured differences and the timing of contract "
        "choice and churn can still bias the estimates.\n"
        "The data record churn without a common follow-up period or information "
        "on free offers, discount amounts, or uptake. The first estimate assumes "
        "eligible customers take up the add-on and it works like historical tech support. "
        "The contract ranking assumes customers switch. To estimate the impact "
        "per offer and decide what you can afford, measure acceptance and churn "
        "in a small randomized pilot."
    )


if __name__ == "__main__":
    main()
