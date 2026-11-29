"""Compare churn by phone line status and identify low-priority promotion accounts."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from demo_marketing_02_guess import RESPONSE
from demo_marketing_04_flow import fit_coupon_model
from demo_telco_01_remember import PROFILE


CHARGES = "MonthlyCharges-"
LOW_RISK = 0.02


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    customers = pd.read_csv(path, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    customers["left"] = customers["churn"].eq("Yes")

    print("1. Are customers with more phone lines less likely to leave?")
    phone = customers.loc[customers["phoneService"].eq("Yes")]
    rates = phone.groupby("multipleLines")["left"].agg(["sum", "size", "mean"])
    for key, label in [("No", "One line"), ("Yes", "Multiple lines")]:
        left, size, rate = rates.loc[key]
        print(f"  {label} — {rate:.1%} ({left:,.0f} of {size:,.0f} left)")
    gap = 100 * (rates.loc["Yes", "mean"] - rates.loc["No", "mean"])
    direction = "higher" if gap > 0 else "lower"
    print(f"Among phone customers, the churn rate was {abs(gap):.1f} percentage points "
          f"{direction} for those with multiple lines. The file records whether customers "
          "had multiple lines and whether they left. It cannot show whether adding a line "
          "changes churn or whether departing customers switched providers.")

    print("\n2. Which low-paying customers are lowest priority for retention offers?")
    customers = customers.dropna(subset=[CHARGES]).copy()
    customers["months"] = pd.to_numeric(customers["tenure"], errors="coerce")
    # The shared logistic regression helper expects numeric features.
    services = pd.get_dummies(customers[list(PROFILE)], dtype=float, dummy_na=True)
    features = customers[[CHARGES, "months"]].join(services)
    history, check = train_test_split(customers, test_size=0.25, random_state=42,
                                      stratify=customers["left"])
    cutoff = history[CHARGES].quantile(0.25)
    model = fit_coupon_model(features.loc[history.index].assign(**{RESPONSE: history["left"]}),
                             list(features))
    risk = model.predict_proba(features)[:, 1]
    shortlist = customers.loc[customers[CHARGES].le(cutoff) & (risk <= LOW_RISK)]
    checked = shortlist.loc[shortlist.index.intersection(check.index), "left"]
    print(f"Start with accounts billed ${cutoff:.2f} a month or less (the lowest-priced "
          f"quarter in the training data) and estimated to have at most {LOW_RISK:.0%} churn risk.")
    print(f"That rule flags {len(shortlist):,} accounts in this file.")
    if not checked.empty:
        print(f"Of the {len(checked):,} flagged accounts kept out of training, "
              f"{checked.sum():,} left ({checked.mean():.1%}).")
    if not shortlist.empty:
        print(f"Typical flagged account had been with the company for "
              f"{shortlist['months'].median():g} months. Most common contract and services:")
        for field in ("contract", "phoneService", "multipleLines", "internetService"):
            value = shortlist[field].mode().iloc[0].replace("_", " ")
            print(f"  {PROFILE[field]} — {value}")
        examples = shortlist.nsmallest(5, CHARGES)
        print("Examples with the lowest monthly bills:")
        for customer_id, bill in zip(examples["customerID"], examples[CHARGES]):
            print(f"  {customer_id} — ${bill:.2f}/month")
    print("Use this as a starting point for prioritizing outreach. The data measures "
          "who left and cannot tell how much a promotion would change that.")


if __name__ == "__main__":
    main()
