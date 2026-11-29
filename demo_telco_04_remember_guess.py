"""Rank retention prospects and score a new customer from the telco snapshot."""

import argparse
import json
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
EXAMPLE = {
    "tenure": "0",
    "phoneService": "Yes",
    "internetService": "Fiber_optic",
    "onlineSecurity": "No",
    "techSupport": "No",
    "contract": "Month_to_month",
    "paperlessBilling": "Yes",
    "paymentMethod": "Electronic_check",
    BILL: 95,
}


def prepare_features(rows, numeric):
    rows = rows.replace("?", float("nan"))
    for name in numeric:
        rows[name] = pd.to_numeric(rows[name], errors="coerce")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, help="JSON file with the new customer's CSV fields")
    args = parser.parse_args()

    customers = pd.read_csv(DATA, dtype=str, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].reset_index(drop=True)
    fields = [
        name for name in customers
        if not name.endswith("X") and name not in {"customerID", "churn"}
    ]
    numeric = [name for name in fields if name[0].isupper()]
    symbolic = [name for name in fields if name not in numeric]
    features = prepare_features(customers[fields], numeric)
    left = customers["churn"].eq("Yes")
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        ("symbolic", make_pipeline(
            SimpleImputer(strategy="constant", fill_value="Missing"),
            OneHotEncoder(handle_unknown="ignore"),
        ), symbolic),
    ])
    model = make_pipeline(preprocessing, LogisticRegression(max_iter=1000))
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    risk = cross_val_predict(model, features, left, cv=folds, method="predict_proba")[:, 1]

    cutoff = features[BILL].quantile(0.75)
    high_bills = features[BILL].ge(cutoff)
    prospects = customers.loc[high_bills & ~left, ["customerID", "contract"]].copy()
    prospects["bill"] = features[BILL]
    prospects["risk"] = risk[prospects.index]
    prospects = prospects.sort_values(["risk", "bill", "customerID"], ascending=[False, False, True])

    print("Which high-paying customers are most at risk of leaving?")
    print(f"  The highest-paying quarter starts at ${cutoff:.2f} per month.")
    print(f"  In the data, {left[high_bills].mean():.1%} of that group left, "
          f"compared with {left.mean():.1%} overall.")
    print("  Start with these customers who were still on record as staying.")
    for row in prospects.head(10).itertuples(index=False):
        contract = row.contract.replace("_", " ").lower()
        print(f"    {row.customerID}  ${row.bill:6.2f}/month  "
              f"{row.risk:5.1%} estimated churn risk  ({contract})")
    print("  Each customer was scored by a model trained on other customers.")

    profile = EXAMPLE if args.profile is None else json.loads(args.profile.read_text())
    if not isinstance(profile, dict) or not profile.keys() & set(fields):
        parser.error("The profile must be a JSON object with at least one usable CSV field.")
    new_customer = pd.DataFrame([profile], columns=fields)
    for name in symbolic:
        new_customer[name] = new_customer[name].map(
            lambda value: str(value) if pd.notna(value) else float("nan")
        )
    new_customer = prepare_features(new_customer, numeric)
    model.fit(features, left)
    estimate = model.predict_proba(new_customer)[0, 1]

    print("\nHow likely is the new customer to leave in the next year?")
    if args.profile is None:
        print("  No new customer details were supplied. The example is a new fiber customer")
        print("  on a $95 month-to-month plan with no online security or tech support.")
        print("  To score a specific customer, pass --profile followed by a JSON file")
        print("  with the customer's details using the CSV column names.")
    print("  The CSV has a yes/no churn label and no dates or stated follow-up period.")
    print("  It cannot establish a next-year probability.")
    print(f"  For this profile, the model estimates {estimate:.1%} churn risk "
          "under the conditions captured in the data.")
    print("  Missing numeric details use typical values from the data. "
          "Missing categories are treated as unknown.")


if __name__ == "__main__":
    main()
