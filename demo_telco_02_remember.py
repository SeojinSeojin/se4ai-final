"""Report the highest monthly bills and observed churn by household."""

from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier

from demo_telco_01_remember import PROFILE


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    customers = pd.read_csv(path, na_values="?")
    charges = "MonthlyCharges-"

    print("1. Which customers pay the most each month?")
    print("The five highest monthly bills, including any ties at the cutoff:")
    for _, customer in customers.dropna(subset=[charges]).nlargest(
        5, charges, keep="all"
    ).iterrows():
        print(f"  {customer['customerID']} — ${customer[charges]:,.2f} per month")
        details = []
        for field, label in PROFILE.items():
            value = customer[field]
            service = str(value).replace("_", " ") if pd.notna(value) else "Unknown"
            details.append(f"{label}: {service}")
        print("    " + ", ".join(details))

    print("\n2. How does churn differ by partner and dependent status?")
    print("These rates show the share who left in the supplied data.")
    known = customers.loc[
        customers[["partner", "dependents", "churn"]].isin(["Yes", "No"]).all(axis=1)
    ]
    rates = {}
    for (partner, dependents), group in known.groupby(["partner", "dependents"]):
        left = group["churn"].eq("Yes")
        # The fitted class prior is the observed churn rate for this household group.
        baseline = DummyClassifier(strategy="prior").fit(group[["partner"]], left)
        rate = baseline.class_prior_[baseline.classes_].sum()
        label = (f"{'A partner' if partner == 'Yes' else 'No partner'} and "
                 f"{'dependents' if dependents == 'Yes' else 'no dependents'}")
        rates[label] = rate
        print(f"  {label} — {rate:.1%} ({left.sum():,} of {len(group):,} left)")

    if len(rates) > 1:
        highest = max(rates, key=rates.get)
        lowest = min(rates, key=rates.get)
        gap = (rates[highest] - rates[lowest]) * 100
        print(f"Churn was highest for customers with {highest.lower()} and lowest for "
              f"customers with {lowest.lower()}, a gap of {gap:.1f} percentage points.")


if __name__ == "__main__":
    main()
