"""Compare long-tenure customer profiles and estimate billing associations."""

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


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEMOGRAPHICS = ["SeniorCitizen", "partner", "dependents"]
BILLING = "paperlessBilling"
NUMERIC = {"tenure", "MonthlyCharges-"}
LABELS = {
    "contract": "contract term",
    "internetService": "internet service",
    "paymentMethod": "payment method",
    "onlineSecurity": "online security",
    "techSupport": "tech support",
    "onlineBackup": "online backup",
    "deviceProtection": "device protection",
    "streamingTV": "TV streaming",
    "streamingMovies": "movie streaming",
    "multipleLines": "multiple lines",
    "phoneService": "phone service",
    "paperlessBilling": "paperless billing",
    "SeniorCitizen": "senior status",
}


def read_customers():
    customers = pd.read_csv(DATA, dtype=str, na_values="?", keep_default_na=False)
    customers = customers.loc[:, ~customers.columns.str.endswith("X")]
    for column in customers:
        if column[0].isupper() or column == "tenure":
            customers[column] = pd.to_numeric(customers[column], errors="coerce")
    return customers.loc[customers["churn"].isin(["Yes", "No"])]


def classifier(features):
    numeric = [column for column in features if column in NUMERIC]
    categories = [column for column in features if column not in NUMERIC]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("category", make_pipeline(SimpleImputer(strategy="constant", fill_value="Unknown"),
                                   OneHotEncoder(handle_unknown="ignore")), categories),
    ])
    return make_pipeline(preprocess, LogisticRegression(solver="liblinear"))


def tenure_comparison(customers):
    left = customers["churn"].eq("Yes") & customers["tenure"].between(36, 59)
    stayed = customers["churn"].eq("No") & customers["tenure"].ge(60)
    profiles = customers.loc[left | stayed].drop(
        columns=["customerID", "churn", "tenure", "TotalCharges-"]
    )
    outcomes = left.loc[profiles.index]
    train, test, y_train, y_test = train_test_split(
        profiles, outcomes, test_size=0.35, stratify=outcomes, random_state=42
    )
    model = classifier(profiles.columns).fit(train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(test)[:, 1])
    importance = permutation_importance(
        model, test, y_test, scoring="roc_auc", n_repeats=20, random_state=42
    )
    ranked = pd.Series(importance.importances_mean, index=profiles.columns)

    print("1. What separates customers who leave after several years?")
    print(f"We compared {left.sum():,} customers who left at 36–59 months with "
          f"{stayed.sum():,} who were still active at 60 months or more.")
    print(f"The model gave the leaver a higher score in about {auc:.0%} of "
          "leaver–stayer pairs from the test sample.")
    print("The strongest signals in the model, with figures from the held-out sample:")
    for feature in ranked[ranked.gt(0)].nlargest(3).index:
        if feature in NUMERIC:
            print(f"  - Average monthly bill: ${test.loc[y_test, feature].mean():.2f} "
                  f"for leavers vs ${test.loc[~y_test, feature].mean():.2f} for stayers.")
            continue
        shares = pd.crosstab(test[feature].fillna("Unknown"), y_test, normalize="columns")
        level = (shares[True] - shares[False]).abs().idxmax()
        if feature == "SeniorCitizen":
            level = "Senior" if level == 1 else "Non-senior"
            values = shares.loc[1 if level == "Senior" else 0]
        else:
            values = shares.loc[level]
        print(f"  - {LABELS.get(feature, feature).capitalize()} "
              f"({str(level).replace('_', ' ')}): {values[True]:.0%} of leavers "
              f"vs {values[False]:.0%} of stayers.")
    print("These are differences between two snapshots of customers. Tenure and "
          "lifetime charges were left out of the model because they reflect how long "
          "customers stayed. The comparison cannot establish why anyone left.")


def billing_gap(group, rng):
    features = [BILLING, "tenure", "contract", "MonthlyCharges-", "internetService",
                "paymentMethod"]
    x = group[features]
    y = group["churn"].eq("Yes").to_numpy()
    actual = x[BILLING].eq("Yes").to_numpy()
    model = classifier(features).fit(x, y)
    transform = model[0].transform
    observed = transform(x)
    paperless = transform(x.assign(paperlessBilling="Yes"))
    paper = transform(x.assign(paperlessBilling="No"))

    def standardized_gap(regression, rows):
        return (regression.predict_proba(paperless[rows])[:, 1]
                - regression.predict_proba(paper[rows])[:, 1]).mean()

    rows = np.arange(len(x))
    adjusted = standardized_gap(model[-1], rows)
    draws = []
    for _ in range(250):
        sample = rng.choice(rows, size=len(rows), replace=True)
        if np.unique(y[sample]).size == 2:
            fitted = LogisticRegression(solver="liblinear").fit(observed[sample], y[sample])
            draws.append(standardized_gap(fitted, sample))
    low, high = np.percentile(draws, [2.5, 97.5])
    return y[actual].mean(), y[~actual].mean(), adjusted, low, high


def billing_comparison(customers):
    discovery, evaluation = train_test_split(
        customers, test_size=0.50, stratify=customers["churn"], random_state=42
    )
    baseline = discovery["churn"].eq("Yes").mean()
    rates = discovery.assign(left=discovery["churn"].eq("Yes")).groupby(
        DEMOGRAPHICS
    )["left"].agg(["size", "mean"])
    high_risk = rates.loc[rates["size"].ge(100) & rates["mean"].gt(baseline)]
    groups = evaluation.loc[evaluation[BILLING].isin(["Yes", "No"])].groupby(DEMOGRAPHICS)
    rng = np.random.default_rng(42)
    intervals = []

    print("\n2. Is paperless billing linked to higher churn in higher-risk groups?")
    print(f"We used half the records to find groups of at least 100 customers with "
          f"churn above the overall {baseline:.1%}. We compared billing types in the other half.")
    for key in high_risk.sort_values("mean", ascending=False).index:
        senior, partner, dependents = key
        label = "Seniors" if senior else "Non-seniors"
        label += f" {'with' if partner == 'Yes' else 'without'} a partner"
        label += f" and {'with' if dependents == 'Yes' else 'without'} dependents"
        if key not in groups.groups:
            continue
        group = groups.get_group(key)
        counts = group[BILLING].value_counts()
        if counts.reindex(["Yes", "No"], fill_value=0).min() < 20 or group["churn"].nunique() < 2:
            print(f"  - {label}: too few comparable records for an estimate.")
            continue
        yes, no, adjusted, low, high = billing_gap(group, rng)
        intervals.append((low, high))
        print(f"  - {label}: {yes:.1%} churn with paperless billing ({counts['Yes']:,} customers) "
              f"vs {no:.1%} with paper bills ({counts['No']:,}). "
              f"Adjusted gap {100 * adjusted:+.1f} percentage points "
              f"(95% interval {100 * low:+.1f} to {100 * high:+.1f}).")

    if intervals and all(low > 0 for low, _ in intervals):
        print("Paperless customers had higher estimated churn in every group shown.")
    elif any(low > 0 for low, _ in intervals):
        print("The adjusted gaps were positive. The intervals for both senior groups also included zero.")
    else:
        print("The adjusted results did not establish a consistent increase across groups.")
    print("The adjusted gaps compare customers with the same modeled mix of tenure, "
          "contract term, monthly bill, internet service and payment method. "
          "Billing type was observed in customer records, so this analysis cannot tell "
          "whether switching someone to paper would reduce churn.")
    print("On a limited budget, use the long-tenure signals to prioritize a small "
          "retention outreach test before spending money on billing changes.")


def main():
    customers = read_customers()
    tenure_comparison(customers)
    billing_comparison(customers)


if __name__ == "__main__":
    main()
