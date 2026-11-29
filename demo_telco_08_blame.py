"""Rank individual churn predictors and compare observed internet churn rates."""

from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
FACT_NAMES = {
    "contract": "contract type",
    "tenure": "time with the company",
    "internetService": "internet service type",
    "paymentMethod": "payment method",
    "MonthlyCharges-": "monthly bill",
    "TotalCharges-": "total amount billed",
}


def churn_rate_table(customers, column):
    summary = customers.groupby(column, dropna=False)["churn"].agg(["mean", "size"])
    for value, row in summary.sort_values("mean", ascending=False).iterrows():
        label = "Unknown" if pd.isna(value) else value.replace("_", " ")
        print(f"  {label}: {row['mean']:.1%} left ({row['size']:,.0f} customers)")
    return summary["mean"]


def main():
    customers = pd.read_csv(DATA, dtype=str, na_values=["?"])
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["churn"] = customers["churn"].eq("Yes")
    churn = customers["churn"]

    # Each model sees one customer fact and uses the same held-out folds.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    losses = {}
    for column in customers:
        if column in {"customerID", "churn"} or column.endswith("X"):
            continue
        feature = customers[[column]]
        if column[0].isupper():
            feature = feature.apply(pd.to_numeric, errors="coerce")
            model = make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                StandardScaler(),
                LogisticRegression(),
            )
        else:
            model = make_pipeline(
                SimpleImputer(strategy="constant", fill_value="Unknown"),
                OneHotEncoder(handle_unknown="ignore"),
                LogisticRegression(),
            )
        losses[column] = -cross_val_score(
            model, feature, churn, cv=folds, scoring="neg_log_loss", error_score="raise"
        ).mean()

    best = min(losses, key=losses.get)
    print("1. Which single customer fact best predicts who leaves?")
    print(f"   The strongest single predictor was {FACT_NAMES.get(best, best)}.")
    print("   It gave the most accurate churn probabilities on held-out customers")
    print("   when each fact was tested on its own.")
    if not best[0].isupper() and customers[best].nunique() <= 10:
        churn_rate_table(customers, best)

    print("\n2. Did customers with faster internet leave less often?")
    rates = churn_rate_table(customers, "internetService")
    gap = 100 * (rates["Fiber_optic"] - rates["DSL"])
    print(f"   Fiber customers left {abs(gap):.1f} percentage points "
          f"{'more often' if gap >= 0 else 'less often'} than DSL customers.")
    print("   Service type is a proxy for speed. These records do not show whether")
    print("   upgrading a customer to fiber would change their chance of leaving.")


if __name__ == "__main__":
    main()
