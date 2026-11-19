"""Prioritize high-bill accounts and estimate churn risk for a signup profile."""

import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILL = "MonthlyCharges-"
RECENT_MONTHS = 3
SIGNUP_FIELDS = [BILL, "contract", "internetService"]


def load_customers():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[:, ~customers.columns.str.endswith("X")].copy()
    for column in customers:
        if column[0].isupper():
            customers[column] = pd.to_numeric(customers[column], errors="coerce")
    return customers.loc[customers["churn"].isin(["Yes", "No"])].copy()


def churn_model(features):
    numeric = [name for name in features if name[0].isupper()]
    symbolic = [name for name in features if not name[0].isupper()]
    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    return make_pipeline(preprocess, LogisticRegression(max_iter=1000))


def report_priority(customers):
    features = customers.columns.drop(["customerID", "churn", "TotalCharges-"])
    left = customers["churn"].eq("Yes")
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_predict(
        churn_model(features), customers[features], left, cv=folds, method="predict_proba"
    )
    scored = customers.assign(risk=scores[:, 1])
    active = scored.loc[~left]
    cutoff = active[BILL].quantile(0.75)
    priority = active.loc[active[BILL].ge(cutoff)].sort_values(
        ["risk", BILL, "customerID"], ascending=[False, False, True]
    ).head(10)

    print("1. Which high-paying customers should we contact first?")
    print(f"   Start with these {len(priority)} accounts marked as staying in the file.")
    print(f"   They have the highest estimated churn risk among the top quarter by")
    print(f"   monthly bill (at least ${cutoff:.2f}). Each score comes from a model")
    print("   trained on other accounts.")
    print(f"   {'Customer ID':<14} {'Monthly bill':>12} {'Churn score':>12}")
    for _, account in priority.iterrows():
        bill = f"${account[BILL]:.2f}"
        print(f"   {account['customerID']:<14} {bill:>12} {account['risk']:>12.1%}")


def report_signup(customers, args):
    # Tenure is a symbolic MOOT column. Convert to months only to select the cohort.
    tenure_months = pd.to_numeric(customers["tenure"], errors="coerce")
    recent = customers.loc[tenure_months.between(0, RECENT_MONTHS)]
    left = recent["churn"].eq("Yes")
    model = churn_model(SIGNUP_FIELDS)
    model.fit(recent[SIGNUP_FIELDS], left)
    profile = pd.DataFrame([{
        BILL: args.monthly_bill,
        "contract": args.contract,
        "internetService": args.internet,
    }])
    score = model.predict_proba(profile)[0, 1]
    contract = args.contract.replace("_", "-")
    internet = "no internet" if args.internet == "No" else f"{args.internet.replace('_', ' ')} internet"

    print("\n2. How likely is the new customer to leave in the next year?")
    print("   The CSV has no dated outcomes or 12-month follow-up, so it cannot")
    print("   support a next-year probability.")
    print(f"   {args.profile_label} profile: ${args.monthly_bill:.2f}/month, "
          f"{contract.lower()} contract, {internet}.")
    print(f"   The estimated churn score for this profile is {score:.0%}, based on")
    print(f"   {len(recent):,} accounts with up to {RECENT_MONTHS} months of tenure.")
    print(f"   In that group, {left.mean():.0%} were recorded as having left.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--monthly-bill", type=float)
    parser.add_argument("--contract", choices=["Month_to_month", "One_year", "Two_year"])
    parser.add_argument("--internet", choices=["DSL", "Fiber_optic", "No"])
    args = parser.parse_args()
    profile = [args.monthly_bill, args.contract, args.internet]
    if all(value is None for value in profile):
        args.monthly_bill, args.contract, args.internet = 85.0, "Month_to_month", "Fiber_optic"
        args.profile_label = "Example signup"
    elif any(value is None for value in profile):
        parser.error("provide --monthly-bill, --contract and --internet together")
    else:
        args.profile_label = "Signup"

    customers = load_customers()
    report_priority(customers)
    report_signup(customers, args)


if __name__ == "__main__":
    main()
