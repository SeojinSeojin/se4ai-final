"""Compare long-serving customers and examine paperless billing and churn."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
OUTCOME = "churn"
BILLING = "paperlessBilling"
TENURE = "tenure"
SEED = 42
LABELS = {
    "SeniorCitizen": "senior status",
    "partner": "partner status",
    "dependents": "dependents",
    "phoneService": "phone service",
    "multipleLines": "multiple lines",
    "internetService": "internet service",
    "onlineSecurity": "online security",
    "onlineBackup": "online backup",
    "deviceProtection": "device protection",
    "techSupport": "tech support",
    "streamingTV": "streaming TV",
    "streamingMovies": "streaming movies",
    "contract": "contract",
    BILLING: "paperless billing",
    "paymentMethod": "payment method",
    "MonthlyCharges-": "monthly bill",
    "gender": "gender",
}


def read_customers():
    customers = pd.read_csv(DATA, dtype=str, na_values=["?"], keep_default_na=False)
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    for column in customers.columns:
        if column[0].isupper() or column == TENURE:
            # The data records tenure in months despite its lowercase header.
            customers[column] = pd.to_numeric(customers[column], errors="coerce")
    return customers.loc[customers[OUTCOME].isin(["Yes", "No"])].copy()


def churned(customers):
    return customers[OUTCOME].eq("Yes").astype(int)


def model_for(features):
    numeric = [c for c in features if c[0].isupper() or c == TENURE]
    symbolic = [c for c in features if c not in numeric]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="Unknown"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ], sparse_threshold=1.0)
    return make_pipeline(preprocess, LogisticRegression(solver="liblinear", random_state=SEED))


def describe_difference(column, leavers, active):
    label = LABELS[column]
    if column == "MonthlyCharges-":
        return f"Median monthly bill was ${leavers.median():.2f} vs. ${active.median():.2f}."
    if column == "SeniorCitizen":
        return f"Seniors made up {leavers.eq(1).mean():.0%} vs. {active.eq(1).mean():.0%}."
    left_rates = leavers.value_counts(normalize=True, dropna=False)
    active_rates = active.value_counts(normalize=True, dropna=False)
    level = left_rates.subtract(active_rates, fill_value=0).abs().idxmax()
    value = "Unknown" if pd.isna(level) else level.replace("_", " ")
    return (
        f"{label.capitalize()} ({value}): "
        f"{left_rates.get(level, 0):.0%} vs. {active_rates.get(level, 0):.0%}."
    )


def report_long_tenure(customers, features):
    leavers = customers.loc[churned(customers).eq(1) & customers[TENURE].ge(36)]
    active = customers.loc[churned(customers).eq(0) & customers[TENURE].ge(48)]
    comparison = pd.concat([leavers, active])
    x_train, x_test, y_train, y_test = train_test_split(
        comparison[features], churned(comparison),
        test_size=0.30, stratify=churned(comparison), random_state=SEED,
    )
    model = model_for(features).fit(x_train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(x_test)[:, 1])
    importance = permutation_importance(
        model, x_test, y_test, scoring="roc_auc", n_repeats=12, random_state=SEED,
    )
    ranked = pd.Series(importance.importances_mean, index=features).sort_values(ascending=False)

    print("1. What separates long-serving customers who leave from those still with us?")
    print(f"Compared {len(leavers):,} customers who left after at least 3 years "
          f"with {len(active):,} customers still active after at least 4 years.")
    print(f"Median tenure was {leavers[TENURE].median():.0f} vs. "
          f"{active[TENURE].median():.0f} months.")
    print("The strongest signals in the model (customers who left vs. those still active):")
    for column in ranked[ranked.gt(0)].head(4).index:
        print("  -", describe_difference(column, leavers[column], active[column]))
    print(f"On held-out data, the model gave the leaver a higher score in "
          f"about {auc:.0%} of leaver–active pairs.")
    print("These are differences between the two groups at the time recorded. "
          "Active customers could still leave later, and the groups have different tenure cutoffs.")


def adjusted_billing_rates(group, features):
    model = model_for(features).fit(group[features], churned(group))
    paperless = group[features].assign(**{BILLING: "Yes"})
    paper = group[features].assign(**{BILLING: "No"})
    return model.predict_proba(paperless)[:, 1].mean(), model.predict_proba(paper)[:, 1].mean()


def report_billing(customers, features):
    print("\n2. Is paperless billing linked to higher churn in high-risk demographics?")
    print(f"Across all customers, {churned(customers).mean():.1%} had left. "
          "Two demographic groups had higher churn:")
    no_dependents = customers["dependents"].eq("No")
    groups = {
        "Seniors without dependents": customers["SeniorCitizen"].eq(1) & no_dependents,
        "Non-seniors without a partner or dependents": (
            customers["SeniorCitizen"].eq(0) & customers["partner"].eq("No") & no_dependents
        ),
    }
    rng = np.random.default_rng(SEED)
    for label, mask in groups.items():
        group = customers.loc[mask & customers[BILLING].isin(["Yes", "No"])]
        observed = churned(group).groupby(group[BILLING]).agg(["mean", "size"])
        yes, no = adjusted_billing_rates(group, features)
        differences = []
        for _ in range(200):
            sample = group.iloc[rng.integers(len(group), size=len(group))]
            sample_yes, sample_no = adjusted_billing_rates(sample, features)
            differences.append(sample_yes - sample_no)
        low, high = 100 * np.quantile(differences, [0.025, 0.975])
        if low > 0:
            conclusion = "Paperless billing was associated with higher churn."
        elif high < 0:
            conclusion = "Paperless billing was associated with lower churn."
        else:
            conclusion = "The adjusted difference was inconclusive."
        print(f"  {label} ({churned(group).mean():.1%} churn overall)")
        print(f"    Observed churn: {observed.at['Yes', 'mean']:.1%} paperless "
              f"({observed.at['Yes', 'size']:,} customers) vs. {observed.at['No', 'mean']:.1%} paper "
              f"({observed.at['No', 'size']:,} customers).")
        print(f"    Adjusted estimates: {yes:.1%} paperless vs. {no:.1%} paper "
              f"({100 * (yes - no):+.1f} percentage points, "
              f"95% bootstrap interval {low:+.1f} to {high:+.1f}).")
        print(f"    {conclusion}")
    print("The adjusted estimates compare both billing options for the same mix of customers "
          "within each group, accounting for recorded tenure, contract, payment method, "
          "monthly bill, services, and demographics.")
    print("The file records billing preferences and churn in one snapshot. "
          "The comparison cannot tell us whether switching billing methods would change churn.")


def main():
    customers = read_customers()
    # Cumulative charges largely reflect tenure and are omitted from both models.
    features = [c for c in customers if c in LABELS]
    report_long_tenure(customers, features)
    report_billing(customers, [*features, TENURE])


if __name__ == "__main__":
    main()
