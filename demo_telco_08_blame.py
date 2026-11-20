"""Find the strongest single churn predictor and compare internet plans."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"


def prepare_columns(customers):
    for name in customers:
        if name[0].isupper():
            customers[name] = pd.to_numeric(customers[name], errors="coerce")
    return customers


def single_fact_scores(features, churn):
    """Compare held-out probability predictions using the same folds."""
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = {}
    for name in features:
        if name[0].isupper():
            encoding = SimpleImputer(strategy="median", add_indicator=True)
        else:
            encoding = make_pipeline(
                SimpleImputer(strategy="constant", fill_value="Missing"),
                OneHotEncoder(handle_unknown="ignore"),
            )
        model = make_pipeline(
            encoding, DecisionTreeClassifier(max_depth=3, min_samples_leaf=50)
        )
        scores[name] = -cross_val_score(
            model, features[[name]], churn, cv=folds, scoring="neg_log_loss"
        ).mean()
    return pd.Series(scores).sort_values()


def compare_internet(customers):
    service_names = {"DSL": "DSL", "Fiber_optic": "Fiber", "No": "No internet"}
    print("\nDoes faster internet reduce churn?")
    for service, label in service_names.items():
        churn = customers.loc[customers["internetService"].eq(service), "churn"]
        print(f"  {label}: {churn.mean():.1%} left ({churn.sum():,} of {len(churn):,}).")

    # Compare fiber and DSL over the same mix of contracts and customer tenure.
    subscribers = customers.loc[customers["internetService"].isin(["DSL", "Fiber_optic"])]
    columns = ["internetService", "contract", "tenure"]
    predictors = subscribers[columns]
    encode = ColumnTransformer(
        [("categories", OneHotEncoder(handle_unknown="ignore"), columns)]
    )
    model = make_pipeline(encode, LogisticRegression(max_iter=1000))
    model.fit(predictors, subscribers["churn"])
    rates = {
        service: model.predict_proba(predictors.assign(internetService=service))[:, 1].mean()
        for service in ("DSL", "Fiber_optic")
    }
    print(
        f"  Fiber customers left more often than DSL customers. After accounting for "
        f"contract type and time as a customer, the model estimates "
        f"{rates['Fiber_optic']:.1%} churn for fiber and {rates['DSL']:.1%} for DSL."
    )
    print(
        "  The data records plan type as a stand-in for speed. "
        "These figures cannot tell us how switching a customer to fiber would affect churn."
    )


def main():
    customers = pd.read_csv(DATA, dtype=str, na_values=["?"], keep_default_na=False)
    customers = prepare_columns(customers)
    customers["churn"] = customers["churn"].map({"Yes": 1, "No": 0})
    customers = customers.dropna(subset=["churn"]).astype({"churn": int})
    # Billing goals are eligible as customer facts because churn is the outcome here.
    features = customers.drop(columns=["churn", "customerID"])
    features = features.loc[:, ~features.columns.str.endswith("X")]
    scores = single_fact_scores(features, customers["churn"])
    winner = scores.index[0]
    labels = {"contract": "Contract type", "tenure": "Time as a customer"}
    print("Which single customer fact best predicts who leaves?")
    print(
        f"  {labels.get(winner, winner)} gave the most accurate churn probabilities "
        "when we tested each customer fact on customers held out of training."
    )
    if winner == "contract":
        print("  Share who left by contract type:")
        rates = customers.groupby("contract")["churn"].mean()
        for contract, rate in rates.sort_values(ascending=False).items():
            print(f"    {contract.replace('_', ' ').capitalize()}: {rate:.1%}")
    compare_internet(customers)


if __name__ == "__main__":
    main()
