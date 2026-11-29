"""Find high-paying customers for retention outreach and score a new account."""

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
BILL = "MonthlyCharges-"
EXAMPLE = {
    "tenure": "1",
    "phoneService": "Yes",
    "internetService": "Fiber_optic",
    "contract": "Month_to_month",
    "paymentMethod": "Electronic_check",
    BILL: 95,
    "TotalCharges-": 95,
}


def prepare(frame, numeric, symbolic):
    """Use the MOOT header types and treat blank fields like question marks."""
    frame = frame.reindex(columns=numeric + symbolic).replace(
        r"^\s*(?:\?)?\s*$", float("nan"), regex=True
    )
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in symbolic:
        frame[column] = frame[column].astype("string").fillna("Unknown").astype(object)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--customer-json",
        type=Path,
        help="Path to a JSON object keyed by CSV feature names. Missing fields are allowed.",
    )
    args = parser.parse_args()

    data = pd.read_csv(DATA, dtype=str, na_values=["?"])
    data = data.loc[data["churn"].isin(["Yes", "No"])].copy()
    columns = [
        column for column in data
        if column not in {"customerID", "churn"} and not column.endswith("X")
    ]
    numeric = [column for column in columns if column[0].isupper()]
    symbolic = [column for column in columns if column[0].islower()]
    features = prepare(data, numeric, symbolic)
    churned = data["churn"].eq("Yes")

    if args.customer_json:
        with args.customer_json.open(encoding="utf-8") as source:
            profile = json.load(source)
        if not isinstance(profile, dict) or not set(profile).intersection(columns):
            parser.error("Supply a JSON object with at least one CSV feature name.")
        unknown = set(profile).difference(columns, {"customerID", "churn"})
        if unknown:
            parser.error(f"Unknown feature names: {', '.join(sorted(unknown))}")
    else:
        profile = EXAMPLE

    preprocess = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", OneHotEncoder(handle_unknown="ignore"), symbolic),
    ])
    model = make_pipeline(preprocess, LogisticRegression(max_iter=1000))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    risk = cross_val_predict(
        model, features, churned, cv=folds, method="predict_proba"
    )[:, 1]

    accounts = pd.DataFrame({
        "customer": data["customerID"],
        "bill": features[BILL],
        "risk": risk,
    }).loc[~churned].dropna(subset=["bill"])
    cutoff = accounts["bill"].quantile(0.75)
    shortlist = accounts.loc[accounts["bill"].ge(cutoff)].sort_values(
        ["risk", "bill", "customer"], ascending=[False, False, True]
    ).head(10)

    print("Which high-paying customers are most at risk of leaving?")
    print("Start with these accounts. Their monthly bills are in the top quarter")
    print(f"of accounts recorded as still with the company (${cutoff:,.2f} and up).")
    print("The list puts the highest estimated churn risk first.")
    print(f"  {'Customer':<14} {'Monthly bill':>12} {'Churn estimate':>16}")
    for customer, bill, estimate in shortlist.itertuples(index=False, name=None):
        monthly_bill = f"${bill:,.2f}"
        print(f"  {customer:<14} {monthly_bill:>12} {estimate:>16.1%}")
    auc = roc_auc_score(churned, risk)
    print("\nEach score above came from a model trained on other customers.")
    print("In held-out comparisons, the model ranked a customer who left above")
    print(f"a customer who stayed about {auc:.0%} of the time.")

    model.fit(features, churned)
    new_features = prepare(pd.DataFrame([profile]), numeric, symbolic)
    estimate = model.predict_proba(new_features)[0, 1]
    print("\nHow likely is the new customer to leave in the next year?")
    if not args.customer_json:
        print("Example only. The customer is in their first month, has fiber internet,")
        print("pays $95 a month by electronic check, and has a month-to-month contract.")
    print(f"Estimated chance of matching the churn recorded in this file is {estimate:.1%}.")
    print(f"For comparison, {churned.mean():.1%} of customers in the file were recorded as leaving.")
    print("The file gives no dates or follow-up window. A next-year probability")
    print("would require data that tracks customers for 12 months.")


if __name__ == "__main__":
    main()
