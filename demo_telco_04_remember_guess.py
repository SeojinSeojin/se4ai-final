"""Find retention outreach candidates and score an example new subscriber."""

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

# Replace these example details with the new subscriber's details when available.
NEW_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "partner": "No",
    "dependents": "No",
    "tenure": 1,
    "phoneService": "Yes",
    "multipleLines": "No",
    "internetService": "Fiber_optic",
    "onlineSecurity": "No",
    "onlineBackup": "No",
    "deviceProtection": "No",
    "techSupport": "No",
    "streamingTV": "No",
    "streamingMovies": "No",
    "contract": "Month_to_month",
    "paperlessBilling": "Yes",
    "paymentMethod": "Electronic_check",
    BILL: 75.0,
}


def prepare_features(frame, numeric, symbolic):
    frame = frame[numeric + symbolic].copy()
    for name in numeric:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    for name in symbolic:
        frame[name] = frame[name].astype(object).where(frame[name].notna(), "__missing__")
    frame[symbolic] = frame[symbolic].astype(str)
    return frame


def main():
    customers = pd.read_csv(DATA, dtype=str, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    left = customers["churn"].eq("Yes")

    # Exclude identifiers and lifetime spending. Monthly charges describe the current plan.
    excluded = {"customerID", "churn", "TotalCharges-"}
    inputs = [name for name in customers if name not in excluded and not name.endswith("X")]
    numeric = [name for name in inputs if name[0].isupper()]
    symbolic = [name for name in inputs if name[0].islower()]
    features = prepare_features(customers, numeric, symbolic)
    transform = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", OneHotEncoder(handle_unknown="ignore"), symbolic),
    ])
    model = make_pipeline(transform, LogisticRegression(max_iter=1000))

    # Score each existing customer with a model trained on other customers.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_predict(model, features, left, cv=folds, method="predict_proba")
    customers["score"] = scores[:, 1]
    customers[BILL] = features[BILL]
    active = customers.loc[~left].dropna(subset=[BILL])
    high_bill = active[BILL].quantile(0.75)
    high_risk = active["score"].quantile(0.75)
    candidates = active.loc[
        (active[BILL] >= high_bill) & (active["score"] >= high_risk)
    ].copy()
    candidates["priority"] = candidates[BILL] * candidates["score"]

    print("1. Which high-paying customers should we contact first?")
    print("   We treat customers recorded as staying as the outreach pool.")
    print(f"   {len(candidates):,} are in the top quarter on both monthly bill "
          f"(${high_bill:,.2f} or more) and churn score ({high_risk:.0%} or more).")
    print("   First 10, ranked by monthly bill times churn score:")
    for _, customer in candidates.nlargest(10, "priority").iterrows():
        print(f"   {customer['customerID']:<13} ${customer[BILL]:>6.2f}/month"
              f"   {customer['score']:>5.1%} churn score")

    model.fit(features, left)
    example = prepare_features(pd.DataFrame([NEW_CUSTOMER]).reindex(columns=inputs),
                               numeric, symbolic)
    score = model.predict_proba(example)[0, 1]
    print("\n2. How likely is a new subscriber to leave in the next year?")
    print("   The file has a yes/no churn label but no dated follow-up,")
    print("   so it cannot establish a 12-month probability.")
    print("   No new subscriber details were supplied. For an example one-month")
    print("   subscriber with month-to-month fiber and a $75 bill, the model")
    print(f"   estimates the chance of churn at {score:.0%} using the file's churn label.")
    print("   The outreach scores above are based on that same label.")


if __name__ == "__main__":
    main()
