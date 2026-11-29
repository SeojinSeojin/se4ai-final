"""Analyze single-fact churn prediction and churn by internet service."""

from pathlib import Path

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def single_fact_scores(customers, churn):
    """Compare the same held-out customers for every one-column model."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(folds.split(customers, churn))
    scores = {}
    for name in customers:
        if name in {"customerID", "churn"} or name.endswith("X"):
            continue
        if name[0].isupper():
            values = pd.to_numeric(customers[name]).to_frame()
            transform = make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                StandardScaler(),
            )
        else:
            values = customers[[name]]
            transform = make_pipeline(
                SimpleImputer(strategy="constant", fill_value="(missing)"),
                OneHotEncoder(handle_unknown="ignore"),
            )
        model = make_pipeline(
            make_column_transformer((transform, [name])),
            LogisticRegression(max_iter=1000),
        )
        scores[name] = -cross_val_score(
            model, values, churn, cv=splits, scoring="neg_log_loss", error_score="raise"
        ).mean()
    return pd.Series(scores).sort_values()


def main():
    customers = pd.read_csv(DATA, dtype=str, na_values=["?"])
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    churn = customers["churn"].eq("Yes")
    scores = single_fact_scores(customers, churn)
    best = scores.index[0]

    print("1. Which single customer fact best predicts who leaves?")
    if best == "contract":
        print("Contract type tells us the most.")
        for label, group in churn.groupby(customers[best]):
            print(f"   {label.replace('_', ' ')}: {group.mean():.1%} left ({len(group):,} customers).")
    else:
        print(f"The strongest single customer fact was {best.rstrip('+-')}.")
    print("   This fact gave the most accurate estimates of churn risk when")
    print("   each fact was tested on its own on customers the model had not seen.")

    print("\n2. Did customers with faster internet leave less often?")
    services = churn.groupby(customers["internetService"]).agg(["mean", "size"])
    for service, row in services.iterrows():
        label = "No internet service" if service == "No" else service.replace("_", " ")
        print(f"   {label}: {row['mean']:.1%} left ({int(row['size']):,} customers).")
    gap = 100 * (services.loc["Fiber_optic", "mean"] - services.loc["DSL", "mean"])
    if gap:
        direction = "higher" if gap > 0 else "lower"
        print(f"   Fiber customers had a {abs(gap):.1f} percentage point {direction} churn rate than DSL customers.")
    else:
        print("   Fiber and DSL customers had the same churn rate.")
    print("   The data records service type. It gives no measured speeds, and")
    print("   the comparison cannot tell us whether upgrading customers would change churn.")


if __name__ == "__main__":
    main()
