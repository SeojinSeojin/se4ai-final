"""Prioritize high-bill accounts and illustrate a new-customer churn estimate."""

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_marketing_01_remember import load_customers
from demo_telco_01_remember import readable
from demo_telco_03_remember import BILL


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    left = customers["churn"].eq("Yes")
    # Convert the symbolically named tenure column to months, as in the first demo.
    customers["months"] = pd.to_numeric(customers["tenure"], errors="coerce")
    numeric = [BILL, "months"]
    categorical = ["contract", "internetService", "techSupport", "onlineSecurity",
                   "paperlessBilling", "paymentMethod"]
    features = customers[numeric + categorical]

    preprocess = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
        (make_pipeline(SimpleImputer(strategy="constant", fill_value="Unknown"),
                       OneHotEncoder(handle_unknown="ignore")), categorical),
    )
    model = make_pipeline(preprocess, LogisticRegression())
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    risk = cross_val_predict(model, features, left, cv=folds, method="predict_proba")[:, 1]

    print("1. Which high-paying customers should we contact first?")
    cutoff = customers[BILL].quantile(0.75)
    shortlist = customers.assign(risk=risk).loc[~left & customers[BILL].ge(cutoff)]
    shortlist = shortlist.sort_values(["risk", BILL], ascending=False).head(10)
    print(f"Start with these customers recorded as staying. Their bills are in the "
          f"top quarter (at least ${cutoff:,.2f} a month), and they have the highest "
          "estimated churn risk among those accounts.")
    print("Each score comes from a model trained on other customers.")
    for _, row in shortlist.iterrows():
        print(f"  {row['customerID']} | ${row[BILL]:,.2f}/month | "
              f"{row['risk']:.0%} estimated churn risk | {readable(row['contract'])}")

    print("\n2. How likely is a new customer to leave within a year?")
    # No profile was supplied. Demonstrate with a one-month customer scored out of sample.
    example = customers.assign(risk=risk).loc[customers["months"].eq(1)].iloc[0]
    print(f"Example profile from the CSV (line {example.name}): one month with us, "
          f"{readable(example['contract']).lower()} contract, "
          f"{readable(example['internetService'])} internet, ${example[BILL]:,.2f}/month.")
    print(f"Estimated chance of churn as recorded in this dataset: {example['risk']:.0%}.")
    print("The CSV has no dated follow-up or 12-month outcome. A one-year probability "
          "would require tracking which customers leave within 12 months of signup.")


if __name__ == "__main__":
    main()
