"""Compare long-tenure customers and examine paperless billing in the churn snapshot."""

from pathlib import Path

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
SEED = 42
FEATURE_LABELS = {
    "contract": "Contract",
    "internetService": "Internet service",
    "techSupport": "Tech support",
    "onlineSecurity": "Online security",
    "paymentMethod": "Payment method",
    "paperlessBilling": "Paperless billing",
    "onlineBackup": "Online backup",
    "deviceProtection": "Device protection",
    "MonthlyCharges-": "Monthly bill",
    "SeniorCitizen": "Senior customer",
    "phoneService": "Phone service",
    "multipleLines": "Multiple lines",
    "streamingTV": "Streaming TV",
    "streamingMovies": "Streaming movies",
}


def model_for(features, numeric):
    numbers = [column for column in features if column in numeric]
    categories = [column for column in features if column not in numeric]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numbers),
        ("symbolic", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                   OneHotEncoder(handle_unknown="ignore")), categories),
    ])
    return make_pipeline(preprocess, LogisticRegression(max_iter=1000))


def compare_long_tenure(data, features, numeric):
    leavers = data.loc[data.tenure.between(36, 59) & data.churn.eq("Yes")]
    stayers = data.loc[data.tenure.ge(60) & data.churn.eq("No")]
    cohort = pd.concat([leavers, stayers])
    columns = [column for column in features if column not in {"tenure", "TotalCharges-"}]
    train, test, y_train, y_test = train_test_split(
        cohort[columns], cohort.churn.eq("Yes"), test_size=0.30,
        random_state=SEED, stratify=cohort.churn,
    )
    model = model_for(columns, numeric).fit(train, y_train)
    auc = roc_auc_score(y_test, model.predict_proba(test)[:, 1])
    importance = permutation_importance(
        model, test, y_test, scoring="roc_auc", n_repeats=12, random_state=SEED,
    )
    ranked = pd.Series(importance.importances_mean, index=columns).sort_values(ascending=False)

    print("1. What separates customers who left after several years from longer stayers?")
    print(f"   Compared {len(leavers):,} customers who left at 36–59 months with "
          f"{len(stayers):,} still active at 60 months or more.")
    print(f"   The model separated these groups with an AUC of {auc:.2f} on held-out "
          "customers (0.50 is chance).")
    print("   Below are the strongest signals when each field was shuffled in the test data.")
    print("   Each comparison lists leavers first, then longer stayers.")
    for column in ranked[ranked.gt(0)].head(5).index:
        label = FEATURE_LABELS.get(column, column.capitalize())
        if column == "MonthlyCharges-":
            print(f"   - {label}: median ${leavers[column].median():.2f} vs "
                  f"${stayers[column].median():.2f}.")
        else:
            left = leavers[column].value_counts(normalize=True)
            stayed = stayers[column].value_counts(normalize=True)
            level = left.subtract(stayed, fill_value=0).abs().idxmax()
            display = {0: "No", 1: "Yes"}.get(level, str(level).replace("_", " "))
            print(f"   - {label} ({display}): {left.get(level, 0):.1%} vs "
                  f"{stayed.get(level, 0):.1%}.")
    print("   Tenure and total charges were left out of the model because they reflect "
          "how long someone had already stayed.")
    print("   These differences can guide outreach. The snapshot cannot tell us "
          "which changes would make customers stay.")


def compare_billing(data, features, numeric):
    print("\n2. Is paperless billing linked to more churn in high-risk demographics?")
    overall = data.churn.eq("Yes").mean()
    print(f"   Overall observed churn was {overall:.1%}. High-risk groups are combinations "
          "of senior status, partner status and dependents with above-average observed churn.")
    print("   Groups need at least 30 customers on each billing option to be shown.")

    demographics = ["SeniorCitizen", "partner", "dependents"]
    billing_data = data.loc[data.paperlessBilling.isin(["Yes", "No"])]
    columns = [column for column in features if column != "TotalCharges-"]
    results = []
    for (senior, partner, dependents), group in billing_data.groupby(demographics):
        paperless = group.loc[group.paperlessBilling.eq("Yes")]
        paper = group.loc[group.paperlessBilling.eq("No")]
        churned = group.churn.eq("Yes")
        if min(len(paperless), len(paper)) < 30 or churned.mean() <= overall:
            continue

        # Compare both billing settings over the same mix of customers in this group.
        inputs = group[columns]
        model = model_for(columns, numeric).fit(inputs, churned)
        paperless_risk = model.predict_proba(inputs.assign(paperlessBilling="Yes"))[:, 1].mean()
        paper_risk = model.predict_proba(inputs.assign(paperlessBilling="No"))[:, 1].mean()
        description = ", ".join([
            "seniors" if senior else "non-seniors",
            "with a partner" if partner == "Yes" else "without a partner",
            "with dependents" if dependents == "Yes" else "without dependents",
        ])
        raw_yes = paperless.churn.eq("Yes").mean()
        raw_no = paper.churn.eq("Yes").mean()
        results.append((churned.mean(), description, raw_yes, len(paperless),
                        raw_no, len(paper), paperless_risk - paper_risk))

    for rate, description, raw_yes, n_yes, raw_no, n_no, adjusted in sorted(results, reverse=True):
        print(f"   - {description} ({rate:.1%} overall): paperless {raw_yes:.1%} "
              f"(n={n_yes:,}) vs paper {raw_no:.1%} (n={n_no:,}). "
              f"Adjusted gap {100 * adjusted:+.1f} percentage points.")
    if results:
        higher = sum(result[-1] > 0 for result in results)
        print(f"   Paperless customers had higher estimated churn in {higher} of "
              f"{len(results)} groups after accounting for measured differences such as "
              "tenure, contract, payment method and services.")
        print("   These are exploratory estimates from customer records. They cannot "
              "establish that switching billing would change churn.")
    else:
        print("   No above-average group had enough customers on both billing options.")


def main():
    data = pd.read_csv(DATA, na_values="?")
    numeric = {column for column in data if column[0].isupper() and not column.endswith("X")}
    for column in numeric | {"tenure"}:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.loc[data.churn.isin(["Yes", "No"])]
    features = [column for column in data
                if not column.endswith("X") and column not in {"customerID", "churn"}]
    compare_long_tenure(data, features, numeric)
    compare_billing(data, features, numeric)


if __name__ == "__main__":
    main()
