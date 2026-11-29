"""Find the strongest standalone churn clue and compare fiber with DSL."""

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from demo_telco_01_remember import DATA, GROUPS, SERVICES, display
from demo_telco_02_remember import MONTHLY_BILL
from demo_telco_07_blame import CONTROLS, model_coefficient, within_bundle


INTERNET = "internetService"


def strongest_clue(customers):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = {}
    for field in customers:
        if field in {"customerID", "churn", "left"} or field.endswith("X"):
            continue
        values = customers[[field]]
        if field[0].isupper():
            values = values.apply(pd.to_numeric, errors="coerce")
            preprocessing = [SimpleImputer(strategy="median"), StandardScaler()]
        else:
            values = values.astype(object)
            preprocessing = [SimpleImputer(strategy="most_frequent"),
                             OneHotEncoder(handle_unknown="ignore")]
        model = make_pipeline(*preprocessing, LogisticRegression())
        scores[field] = cross_val_score(
            model, values, customers["left"], cv=folds, scoring="neg_log_loss"
        ).mean()

    best = max(scores, key=scores.get)
    labels = {**GROUPS, "tenure": "Time as a customer", MONTHLY_BILL: "Monthly bill",
              "TotalCharges-": "Total charges"}
    print("Which single customer fact tells us the most about who leaves?")
    print(f"  {labels.get(best, best)} gave the best churn probability predictions "
          "when we tested each customer detail on its own on held-out records.")
    if best == "contract":
        for contract, rate in customers.groupby(best)["left"].mean().items():
            print(f"  {rate:.1%} left on a {display(contract).lower().replace(' ', '-')} contract.")


def compare_internet(customers):
    print("\nDoes faster internet reduce churn?")
    known = customers.dropna(subset=[INTERNET])
    for service, rates in known.groupby(INTERNET)["left"]:
        label = {"Fiber_optic": "Fiber", "DSL": "DSL", "No": "No internet"}[service]
        print(f"  {label}: {rates.mean():.1%} left ({int(rates.sum()):,} of {len(rates):,}).")

    other_services = [service for service in SERVICES if service != INTERNET]
    broadband = known.loc[known[INTERNET].isin(["DSL", "Fiber_optic"])].copy()
    broadband["fiber"] = broadband[INTERNET].eq("Fiber_optic").astype(float)
    months = pd.to_numeric(broadband["tenure"], errors="coerce")
    broadband["tenure_band"] = pd.cut(months, [-1, 6, 12, 24, 48, float("inf")])
    broadband = broadband.dropna(subset=[*other_services, "contract", *CONTROLS])
    matched = within_bundle(broadband, other_services, "fiber")
    gap = 100 * model_coefficient(matched, "left", "fiber")
    direction = "higher" if gap >= 0 else "lower"
    print(f"  Among {len(matched):,} customers with comparable plans, estimated churn "
          f"was {abs(gap):.1f} percentage points {direction} on fiber than DSL.")
    print("  That comparison matches contracts and other services and accounts for "
          "time as a customer, demographics and billing preferences.")
    print("  The records identify service type. Whether a speed upgrade itself "
          "would improve retention remains unknown.")


def main():
    customers = pd.read_csv(DATA, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes").astype(int)
    strongest_clue(customers)
    compare_internet(customers)


if __name__ == "__main__":
    main()
