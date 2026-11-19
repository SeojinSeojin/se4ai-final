"""Compare longtime customers and assess paperless billing across demographic groups."""

import pandas as pd

from demo_marketing_01_remember import load_customers
from demo_telco_05_blame import churn_model


def compare_longtime(customers):
    tenure = customers["tenure"]
    left = customers["churn"].eq("Yes")
    several_years = tenure.ge(36) & tenure.lt(60)
    groups = [
        customers.loc[several_years & left],
        customers.loc[tenure.ge(60) & ~left],
        customers.loc[several_years & ~left],
    ]
    print("What separates longtime customers who leave from those who stay longer?")
    for label, group in zip(
        ["Left after 3 to under 5 years", "Stayed and reached at least 5 years",
         "Stayed and had 3 to under 5 years"], groups
    ):
        print(f"- {label} ({len(group):,}): "
              f"{group['contract'].dropna().eq('Month_to_month').mean():.0%} month-to-month, "
              f"{group['internetService'].dropna().eq('Fiber_optic').mean():.0%} on fiber, "
              f"${group['MonthlyCharges'].median():.0f} median monthly bill.")
    print("Month-to-month contracts stand out among customers who left, even compared "
          "with customers who stayed and had similar time with us. That gives John "
          "a group to prioritize for a low-cost retention check-in.")


def compare_billing(customers, numeric):
    billing = "paperlessBilling"
    senior = customers["SeniorCitizen"].eq(1)
    no_household = customers["partner"].eq("No") & customers["dependents"].eq("No")
    print("\nIs paperless billing linked to higher churn in high-risk demographic groups?")
    print(f"Overall, {customers['churn'].eq('Yes').mean():.1%} left. "
          "The two groups below can overlap.")
    for label, mask in [
        ("Senior citizens", senior),
        ("Customers with no partner or dependents", no_household),
    ]:
        group = customers.loc[mask]
        print(f"- {label}: {group['churn'].eq('Yes').mean():.1%} left overall.")
        known = group.loc[group[billing].isin(["Yes", "No"])]
        features = known.drop(columns=["customerID", "churn", "TotalCharges"])
        left = known["churn"].eq("Yes")
        model = churn_model(features, [column for column in numeric if column in features])
        model.fit(features, left)
        rates = []
        for value, method in [("Yes", "Paperless"), ("No", "Paper")]:
            uses_method = features[billing].eq(value)
            adjusted = model.predict_proba(features.assign(**{billing: value}))[:, 1].mean()
            rates.append(adjusted)
            print(f"  {method}: {left[uses_method].mean():.1%} observed churn "
                  f"({uses_method.sum():,} customers), {adjusted:.1%} after adjustment.")
        gap = 100 * (rates[0] - rates[1])
        direction = "higher" if gap >= 0 else "lower"
        print(f"  Estimated churn was {abs(gap):.1f} percentage points {direction} "
              "with paperless billing for the same mix of customers.")
    print("The comparison accounts for recorded differences such as time with us, "
          "contract, services, monthly bill and payment method. These records cannot "
          "show whether changing a customer's billing preference would change churn.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    # Tenure is recorded in months despite its lowercase header.
    numeric = [column for column in customers if column[0].isupper()] + ["tenure"]
    customers[numeric] = customers[numeric].apply(pd.to_numeric, errors="coerce")
    compare_longtime(customers)
    compare_billing(customers, numeric)


if __name__ == "__main__":
    main()
