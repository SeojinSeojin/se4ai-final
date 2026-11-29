"""Prioritize high-paying accounts and score an example new customer."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from demo_marketing_02_guess import RESPONSE
from demo_marketing_04_flow import fit_coupon_model
from demo_telco_03_remember import CHARGES, PROFILE


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    customers = pd.read_csv(path, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    left = customers["churn"].eq("Yes")

    services = pd.get_dummies(customers[list(PROFILE)], dtype=float, dummy_na=True)
    features = customers[[CHARGES]].join(
        pd.to_numeric(customers["tenure"], errors="coerce").rename("months")
    ).join(services)
    # Score each account with a model that did not train on that account.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    risk = pd.Series(index=customers.index, dtype=float)
    for train, test in folds.split(features, left):
        history = features.iloc[train].assign(**{RESPONSE: left.iloc[train]})
        model = fit_coupon_model(history, list(features))
        risk.iloc[test] = model.predict_proba(features.iloc[test])[:, 1]

    active = customers.loc[~left].dropna(subset=[CHARGES])
    cutoff = active[CHARGES].quantile(0.75)
    shortlist = active.loc[active[CHARGES].ge(cutoff)].assign(risk=risk)
    shortlist = shortlist.sort_values(["risk", CHARGES], ascending=False).head(5)
    print("1. Which high-paying customers should John call first?")
    print(f"These five accounts have the highest estimated churn risk among customers "
          f"who stayed in the file and pay at least ${cutoff:.2f} a month "
          "(the top quarter by monthly bill).")
    for _, customer in shortlist.iterrows():
        print(f"  {customer['customerID']} — ${customer[CHARGES]:.2f}/month, "
              f"{customer['risk']:.0%} estimated churn risk")

    signup = pd.DataFrame([dict.fromkeys(PROFILE, "No")])
    signup.loc[0, ["contract", "phoneService", "internetService"]] = [
        "Month_to_month", "Yes", "Fiber_optic"
    ]
    example = pd.get_dummies(signup, dtype=float).assign(**{CHARGES: 75.0, "months": 1})
    example = example.reindex(columns=features.columns, fill_value=0)
    model = fit_coupon_model(features.assign(**{RESPONSE: left}), list(features))
    chance = model.predict_proba(example)[0, 1]

    print("\n2. How likely is a new customer to leave in the next year?")
    print("Example used because no customer details were supplied: one month with the "
          "company, a $75 monthly bill, a month-to-month contract, one phone line, "
          "fiber internet and no add-ons.")
    print(f"The model estimates a {chance:.0%} chance of churn as recorded in this file. "
          "The file gives no follow-up dates, so it cannot establish a 12-month probability.")


if __name__ == "__main__":
    main()
