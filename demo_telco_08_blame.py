"""Find the strongest single churn predictor and compare internet plans."""

import pandas as pd
from sklearn.metrics import log_loss

from demo_telco_01_remember import DATA, readable
from demo_telco_05_blame import fit_churn
from demo_telco_07_blame import CONTROLS, split


INTERNET = "internetService"
PLAN_NAMES = {"Fiber_optic": "Fiber", "DSL": "DSL", "No": "No internet service"}


def show_best_predictor(customers, features):
    train, test = split(customers)
    losses = {}
    for feature in features:
        columns = [feature]
        model = fit_churn(train, columns)
        losses[feature] = log_loss(test["left"], model.predict_proba(test[columns]))
    best = min(losses, key=losses.get)
    name = {"contract": "contract type"}.get(best, readable(best))

    print("1. Which single customer fact tells us the most?")
    print(f"   {name.capitalize()} was the strongest single predictor. We tested each "
          "fact on its own and compared how well it predicted churn on held-back customers.")
    if best == "contract":
        for contract, rate in customers.groupby(best)["left"].mean().items():
            print(f"   {readable(contract).capitalize()} — {rate:.1%} left.")


def show_internet(customers):
    print("\n2. Does faster internet reduce churn?")
    for plan, group in customers.groupby(INTERNET):
        print(f"   {PLAN_NAMES[plan]} — {group['left'].mean():.1%} left "
              f"({len(group):,} customers).")

    subscribers = customers.loc[customers[INTERNET].isin(["DSL", "Fiber_optic"])]
    train, test = split(subscribers)
    columns = CONTROLS + [INTERNET]
    model = fit_churn(train, columns)
    dsl, fiber = [
        model.predict_proba(test[columns].assign(**{INTERNET: plan}))[:, 1].mean()
        for plan in ["DSL", "Fiber_optic"]
    ]
    print(f"   For the same mix of customers by contract, tenure, billing preferences "
          f"and demographics, estimated churn was {fiber:.1%} for fiber and {dsl:.1%} "
          f"for DSL ({100 * (fiber - dsl):+.1f} percentage points for fiber).")
    print("   Fiber customers left more often in these records. The file records plan "
          "type and has no speed measurements. Whether upgrading a customer would "
          "change their likelihood of leaving remains unknown.")


def main():
    customers = pd.read_csv(DATA, na_values=["?", " "])
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    features = [
        column for column in customers
        if column not in {"customerID", "churn"} and not column.endswith("X")
    ]
    for column in features:
        if column[0].isupper():
            customers[column] = pd.to_numeric(customers[column], errors="coerce")
        else:
            customers[column] = customers[column].map(str, na_action="ignore")
    customers["left"] = customers["churn"].eq("Yes")
    show_best_predictor(customers, features)
    show_internet(customers)


if __name__ == "__main__":
    main()
