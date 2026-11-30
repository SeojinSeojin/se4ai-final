"""Find the strongest single churn predictor and compare internet plans."""

import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score

from demo_telco_01_remember import DATA, GROUPS, display
from demo_telco_05_blame import churn_model
from demo_telco_07_blame import CONTROLS, churn_rates

INTERNET = "internetService"
LABELS = {
    **GROUPS,
    "tenure": "Time as a customer",
    "MonthlyCharges-": "Monthly bill",
    "TotalCharges-": "Total charges to date",
}


def strongest_predictor(customers, left):
    fields = [field for field in customers
              if field not in {"customerID", "churn"} and not field.endswith("X")]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = {
        field: cross_val_score(churn_model([field]), customers, left,
                               cv=folds, scoring="roc_auc").mean()
        for field in fields
    }
    best = max(scores, key=scores.get)
    print("Which single customer detail best predicts who leaves?")
    print(f"  {LABELS.get(best, best)} was the strongest single predictor.")
    print(f"  With just that detail, the model ranked a customer who left above "
          f"one who stayed about {scores[best]:.0%} of the time on held-out records, "
          "counting ties as half.")
    if best == "contract":
        for contract, rate in left.groupby(customers[best]).mean().sort_values(ascending=False).items():
            print(f"  {display(contract).capitalize()} contracts had {rate:.1%} churn.")


def compare_internet(customers, left):
    plans = ["DSL", "Fiber_optic"]
    print("\nDoes faster internet reduce churn?")
    observed = left.groupby(customers[INTERNET]).agg(["mean", "size"])
    for plan, label in [("DSL", "DSL"), ("Fiber_optic", "Fiber"), ("No", "No internet")]:
        print(f"  {label} had {observed.at[plan, 'mean']:.1%} churn "
              f"({observed.at[plan, 'size']:,} customers).")

    subscribers = customers.loc[customers[INTERNET].isin(plans)]
    controls = ["tenure" if field == "TenureMonths" else field for field in CONTROLS]
    dsl, fiber = churn_rates(subscribers, [*controls, INTERNET], INTERNET, plans)
    print(f"  Comparing the same mix of internet customers, estimated churn was {fiber:.1%} "
          f"for fiber and {dsl:.1%} for DSL after accounting for time as a customer, "
          "contract, billing preferences, payment method and demographics.")
    print("  Fiber customers were more likely to leave in these records. The data records "
          "plan type and gives no measured speeds or evidence that upgrading a customer "
          "would reduce churn.")


def main():
    customers = pd.read_csv(DATA, na_values="?").drop_duplicates()
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])]
    left = customers["churn"].eq("Yes")
    strongest_predictor(customers, left)
    compare_internet(customers, left)


if __name__ == "__main__":
    main()
