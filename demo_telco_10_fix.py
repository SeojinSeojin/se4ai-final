"""Estimate churn contrasts for two retention offers using historical accounts."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "Month_to_month"
ONE_YEAR = "One_year"
INTERNET_NAMES = {"DSL": "DSL", "Fiber_optic": "fiber optic", "No": "no internet"}
TENURE_BANDS = ["0–12", "13–24", "25–48", "49+"]
MIN_ACCOUNTS = 25
# Tenure is numeric even though its MOOT header begins with a lowercase letter.
CATEGORICAL = ["internetService", "tenure_band", "SeniorCitizen", "partner",
               "dependents", "phoneService", "multipleLines"]
NUMERIC = ["tenure"]
FEATURES = CATEGORICAL + NUMERIC


def load_accounts():
    accounts = pd.read_csv(DATA, na_values=["?"])
    accounts["tenure"] = pd.to_numeric(accounts["tenure"])
    accounts = accounts.dropna(subset=["tenure", "internetService"])
    return accounts.assign(
        tenure_band=pd.cut(
            accounts["tenure"], [-1, 12, 24, 48, float("inf")],
            labels=TENURE_BANDS,
        ).astype(object),
        left=accounts["churn"].map({"Yes": 1, "No": 0}),
    )


def fit_risk(accounts):
    """Fit churn risk within one observed offer-status group."""
    preparation = ColumnTransformer([
        ("category", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), CATEGORICAL),
        ("number", StandardScaler(), NUMERIC),
    ])
    model = make_pipeline(preparation, LogisticRegression(max_iter=1000))
    known = accounts.dropna(subset=["left"])
    return model.fit(known[FEATURES], known["left"])


def churn_rates(comparison, column, current, alternative, targets):
    """Score the same target customers under both modeled scenarios."""
    predictions = []
    for value in (current, alternative):
        model = fit_risk(comparison.loc[comparison[column].eq(value)])
        predictions.append(model.predict_proba(targets[FEATURES])[:, 1])
    return targets.assign(current_risk=predictions[0], alternative_risk=predictions[1])


def describe_change(customers):
    current, alternative = customers[["current_risk", "alternative_risk"]].mean() * 100
    difference = current - alternative
    direction = "lower" if difference >= 0 else "higher"
    return f"{current:.1f}% → {alternative:.1f}% ({abs(difference):.1f} percentage points {direction})"


def answer_support(accounts):
    print("1. Free tech support in the first year")
    first_year = accounts.loc[
        accounts["contract"].eq(MONTHLY)
        & accounts["tenure"].le(12)
        & accounts["internetService"].isin(["DSL", "Fiber_optic"])
        & accounts["techSupport"].isin(["No", "Yes"])
    ]
    eligible = first_year.loc[first_year["techSupport"].eq("No")]
    scored = churn_rates(first_year, "techSupport", "No", "Yes", eligible)
    print(f"   For {len(eligible):,} first-year monthly internet customers without support,")
    print(f"   estimated churn if they all add support is {describe_change(scored)}.")
    print("   Customers who already have support or have no internet service are outside this estimate.")


def answer_contract(accounts):
    print("\n2. Discount to switch from monthly billing to a one-year contract")
    comparison = accounts.loc[accounts["contract"].isin([MONTHLY, ONE_YEAR])].dropna(
        subset=["left"]
    )
    monthly = accounts.loc[accounts["contract"].eq(MONTHLY)]
    segment_columns = ["internetService", "tenure_band"]
    counts = comparison.groupby(segment_columns + ["contract"]).size().unstack(fill_value=0)
    # Require historical examples of both contract types within each ranked segment.
    supported = counts.index[counts[[MONTHLY, ONE_YEAR]].min(axis=1).ge(MIN_ACCOUNTS)]
    eligible = comparison.loc[comparison.set_index(segment_columns).index.isin(supported)]
    scored = churn_rates(eligible, "contract", MONTHLY, ONE_YEAR, monthly)

    ranked, skipped = [], []
    for (internet, tenure_band), segment in scored.groupby(segment_columns):
        label = f"{INTERNET_NAMES[internet]}, {tenure_band} months"
        n_monthly, n_annual = counts.loc[(internet, tenure_band), [MONTHLY, ONE_YEAR]]
        if (internet, tenure_band) in supported:
            reduction = (segment["current_risk"] - segment["alternative_risk"]).mean()
            ranked.append((reduction, label, describe_change(segment), len(segment)))
        else:
            skipped.append(f"{label} ({n_monthly:,} monthly, {n_annual:,} one-year)")

    print("   Ranked by estimated churn drop per customer who switches.")
    for rank, (_, label, change, count) in enumerate(sorted(ranked, reverse=True), start=1):
        print(f"   {rank}. {label}: {change} | {count:,} monthly customers")
    print(f"   Too little history to rank (need {MIN_ACCOUNTS} customers on each contract):")
    for detail in skipped:
        print(f"   - {detail}")
    print("   The data contain no discount offers, so uptake and savings per dollar are unknown.")


def main():
    accounts = load_accounts()
    answer_support(accounts)
    answer_contract(accounts)
    print("\nBoth answers compare modeled churn for similar accounts in the historical data.")
    print("The estimates adjust for tenure, services and household characteristics.")
    print("Customers chose their services and contracts, so other differences could explain")
    print("part of the gap. The actual effect of either offer remains unknown.")


if __name__ == "__main__":
    main()
