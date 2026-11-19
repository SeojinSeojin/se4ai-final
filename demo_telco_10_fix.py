"""Compare churn under two modeled retention changes in the Telco snapshot."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "Month_to_month"
ONE_YEAR = "One_year"
MIN_COMPARISON = 25
TENURE_BANDS = ["First year", "13–24 months", "25–48 months", "49+ months"]
INTERNET_LABELS = {"DSL": "DSL", "Fiber_optic": "fiber", "No": "no internet"}


def load_customers():
    customers = pd.read_csv(DATA, na_values=["?", " "])
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    for name in customers:
        if name[0].isupper() or name == "tenure":
            # Tenure is stored as a symbolic MOOT field but measures months.
            customers[name] = pd.to_numeric(customers[name], errors="coerce")
    customers["tenure_band"] = pd.cut(
        customers["tenure"], [0, 12, 24, 48, float("inf")], labels=TENURE_BANDS
    ).astype(object)
    return customers


def churn_risks(comparison, target, treatment, current_value, proposed_value):
    # Charges may already reflect the contract or add-on. IDs carry no
    # customer characteristics, and goal/ignore columns are excluded.
    features = [
        name for name in comparison
        if name not in {"customerID", "churn", treatment}
        and not name.endswith(("+", "-", "X"))
    ]
    numeric = [name for name in features if name[0].isupper() or name == "tenure"]
    symbolic = [name for name in features if name not in numeric]
    risks = {}
    for value in (current_value, proposed_value):
        group = comparison.loc[comparison[treatment].eq(value)]
        preprocess = ColumnTransformer([
            ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
             numeric),
            ("symbolic", make_pipeline(
                SimpleImputer(strategy="constant", fill_value="Missing"),
                OneHotEncoder(handle_unknown="ignore"),
            ), symbolic),
        ])
        model = make_pipeline(preprocess, LogisticRegression(max_iter=1000))
        model.fit(group[features], group["churn"].eq("Yes"))
        risks[value] = model.predict_proba(target[features])[:, 1]
    return pd.DataFrame(risks, index=target.index)


def tech_support_answer(customers):
    first_year = customers.loc[
        customers["contract"].eq(MONTHLY) & customers["tenure"].between(1, 12)
    ]
    comparison = first_year.loc[first_year["techSupport"].isin(["No", "Yes"])]
    eligible = comparison.loc[comparison["techSupport"].eq("No")]
    risks = churn_risks(comparison, eligible, "techSupport", "No", "Yes")
    before, after = risks[["No", "Yes"]].mean()
    print("1. Free tech support for first-year month-to-month customers")
    print(f"   Among {len(eligible):,} internet customers without tech support,")
    print(f"   estimated churn goes from {before:.1%} to {after:.1%},")
    print(f"   a drop of {100 * (before - after):.1f} percentage points if all get the add-on.")
    cohort_drop = (before - after) * len(eligible) / len(first_year)
    print(f"   Across all {len(first_year):,} first-year monthly customers, that is")
    print(f"   {100 * cohort_drop:.1f} percentage points, assuming everyone else's churn is unchanged.")


def contract_answer(customers):
    comparison = customers.loc[
        customers["contract"].isin([MONTHLY, ONE_YEAR])
        & customers["tenure_band"].notna()
        & customers["internetService"].isin(INTERNET_LABELS)
    ]
    targets = comparison.loc[comparison["contract"].eq(MONTHLY)]
    risks = churn_risks(comparison, targets, "contract", MONTHLY, ONE_YEAR)
    segments = ["tenure_band", "internetService"]
    counts = comparison.groupby(segments + ["contract"]).size().unstack(fill_value=0)
    averages = targets[segments].join(risks).groupby(segments).mean()
    supported = counts[[MONTHLY, ONE_YEAR]].ge(MIN_COMPARISON).all(axis=1)
    ranked = averages.loc[supported].copy()
    ranked["drop"] = ranked[MONTHLY] - ranked[ONE_YEAR]

    print("\n2. Moving month-to-month customers to a one-year contract")
    print("   Ranked by estimated churn drop among customers who would switch.")
    print(f"   Each ranked group has at least {MIN_COMPARISON} customers on each contract type.")
    for (tenure, internet), row in ranked.sort_values("drop", ascending=False).iterrows():
        print(f"   {tenure}, {INTERNET_LABELS[internet]} "
              f"({counts.loc[(tenure, internet), MONTHLY]:,} monthly customers) | "
              f"{row[MONTHLY]:.1%} to {row[ONE_YEAR]:.1%} churn "
              f"| {100 * row['drop']:+.1f} percentage-point drop")
    sparse = [
        f"{tenure.lower()}, {INTERNET_LABELS[internet]} "
        f"({count[MONTHLY]} monthly / {count[ONE_YEAR]} one-year)"
        for (tenure, internet), count in counts.loc[~supported].iterrows()
    ]
    if sparse:
        print("   Too few customers to rank these groups:")
        for label in sparse:
            print(f"   - {label}")
    print("   The data cannot tell us how many customers would accept a discount.")


def main():
    customers = load_customers()
    tech_support_answer(customers)
    contract_answer(customers)
    print("\nThese estimates compare similar customers in a historical snapshot.")
    print("Customers chose their plans and add-ons, so other differences may explain")
    print("some of the gaps. A small randomized offer would measure actual churn reduction.")


if __name__ == "__main__":
    main()
