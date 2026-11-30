"""Compare single-fact churn predictions and observed internet-service churn."""

from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def rank_customer_facts(customers, churn):
    """Score each fact by held-out probability accuracy on the same five splits."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    def mean_log_loss(model, inputs):
        return -cross_val_score(
            model, inputs, churn, cv=folds, scoring="neg_log_loss",
            error_score="raise",
        ).mean()

    baseline = mean_log_loss(DummyClassifier(strategy="prior"), customers[["churn"]])
    scores = {}
    for name in customers.columns:
        # The ID identifies an individual and the MOOT suffixes mark goals or ignores.
        if name in {"customerID", "churn"} or name.endswith(("+", "-", "X")):
            continue
        inputs = customers[[name]]
        if name[0].isupper():
            inputs = inputs.apply(pd.to_numeric)
            model = make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True),
                StandardScaler(),
                LogisticRegression(),
            )
        else:
            inputs = inputs.fillna("?")
            model = make_pipeline(
                OneHotEncoder(handle_unknown="ignore"),
                LogisticRegression(),
            )
        scores[name] = mean_log_loss(model, inputs)

    best = min(scores, key=scores.__getitem__)
    return best, 1 - scores[best] / baseline


def print_churn_rates(groups, churn, labels=None):
    rates = churn.groupby(groups).agg(["sum", "count", "mean"])
    for name, row in rates.iterrows():
        label = labels.get(name, name) if labels else name
        print(f"  {label}: {row['mean']:.1%} left "
              f"({row['sum']:,.0f} of {row['count']:,.0f})")
    return rates["mean"]


def main():
    # Preserve symbolic fields such as tenure as categories, per the MOOT header.
    customers = pd.read_csv(DATA, dtype=str, na_values="?", keep_default_na=False)
    customers = customers.dropna(subset=["churn"])
    churn = customers["churn"].map({"No": 0, "Yes": 1})

    best, improvement = rank_customer_facts(customers, churn)
    fact = "the customer's contract term" if best == "contract" else best
    print(f"1. The strongest single predictor of leaving was {fact}.")
    print(f"   We compared one fact at a time on held-out customers. The winning")
    print(f"   fact reduced prediction error (log loss) by {improvement:.1%}")
    print(f"   compared with giving everyone the same churn probability ({churn.mean():.1%} overall).")
    if best == "contract":
        print_churn_rates(customers[best], churn, {
            "Month_to_month": "Month-to-month",
            "One_year": "One-year contract",
            "Two_year": "Two-year contract",
        })

    print("\n2. Did customers on faster internet leave less often?")
    rates = print_churn_rates(customers["internetService"], churn, {
        "Fiber_optic": "Fiber optic",
        "No": "No internet service",
    })
    difference = 100 * (rates["Fiber_optic"] - rates["DSL"])
    direction = "higher" if difference > 0 else "lower"
    print(f"   Fiber customers had a churn rate {abs(difference):.1f} percentage points")
    print(f"   {direction} than DSL customers. Fiber is a proxy for faster service here.")
    print("   These records show an association. They cannot tell us whether")
    print("   upgrading a customer to fiber would change their chance of leaving.")


if __name__ == "__main__":
    main()
