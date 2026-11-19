"""Find the strongest single churn predictor and compare internet plans."""

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from demo_telco_01_remember import DATA, GROUP_FIELDS, SERVICES, readable
from demo_telco_05_blame import fit_churn
from demo_telco_07_blame import BASE_SERVICES, CONTROLS, STREAMING, mean_risk

INTERNET = "internetService"
LABELS = {
    **SERVICES, **GROUP_FIELDS, "contract": "Contract type", "tenure": "Time as a customer",
    "MonthlyCharges-": "Monthly bill", "TotalCharges-": "Total charges",
    "SeniorCitizen": "Senior citizen status", "paperlessBilling": "Paperless billing",
}


def print_best_fact(features, left):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tree = DecisionTreeClassifier(max_depth=6, min_samples_leaf=40, random_state=42)
    scores = {}
    for column, values in features.items():
        if column[0].isupper():
            inputs = values.fillna(-1).to_frame()  # Charges and senior status are nonnegative.
        else:
            inputs = pd.get_dummies(values)
        scores[column] = cross_val_score(tree, inputs, left, cv=folds, scoring="roc_auc").mean()

    best = max(scores, key=scores.get)
    print("Which single customer fact best predicts who leaves?")
    print(f"  {LABELS.get(best, best).capitalize()} came first when we tested each fact on its own.")
    print(f"  In held-out data it ranked a customer who left above one who stayed about "
          f"{scores[best]:.0%} of the time, counting ties as half.")
    if not best[0].isupper():
        for value, group in left.groupby(features[best]):
            print(f"  {readable(value).capitalize()} had {group.mean():.1%} churn "
                  f"({group.sum():,} of {len(group):,} customers).")


def print_internet(features, left):
    print("\nDoes faster internet reduce churn?")
    labels = {"No": "No internet", "DSL": "DSL", "Fiber_optic": "Fiber"}
    for plan, label in labels.items():
        group = left[features[INTERNET].eq(plan)]
        print(f"  {label} had {group.mean():.1%} churn ({group.sum():,} of {len(group):,}).")

    # Limit the adjusted comparison to internet subscribers so add-ons are comparable.
    plans = features[INTERNET].isin(["DSL", "Fiber_optic"])
    columns = ["tenure" if column == "Tenure" else column for column in CONTROLS]
    subscribers = features.loc[plans, columns + BASE_SERVICES + STREAMING].copy()
    subscribers = subscribers.rename(columns={"tenure": "Tenure"})
    subscribers["Tenure"] = pd.to_numeric(subscribers["Tenure"], errors="coerce")
    model = fit_churn(subscribers, left[plans])
    dsl = mean_risk(model, subscribers, **{INTERNET: "DSL"})
    fiber = mean_risk(model, subscribers, **{INTERNET: "Fiber_optic"})
    print("  After accounting for contract, tenure, billing preferences, household details")
    print(f"  and other subscribed services, estimated churn was {fiber:.1%} for fiber and {dsl:.1%} for DSL")
    print(f"  ({100 * (fiber - dsl):+.1f} percentage points for fiber).")
    print("  This comparison includes any differences in what customers pay for the plans.")
    print("  Fiber customers left more often in these records. The data identify plan type")
    print("  rather than measured speeds and cannot tell us what an upgrade would do.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    left = customers["churn"].eq("Yes")
    features = customers.drop(columns=["customerID", "churn"])
    features = features.loc[:, ~features.columns.str.endswith("X")].copy()
    for column in features:
        if column[0].isupper():
            features[column] = pd.to_numeric(features[column], errors="coerce")
        else:
            features[column] = features[column].fillna("Unknown").astype(str)
    print_best_fact(features, left)
    print_internet(features, left)


if __name__ == "__main__":
    main()
