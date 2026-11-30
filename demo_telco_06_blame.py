"""Compare long-tenured customers and estimate the paperless billing association."""

import pandas as pd

from demo_marketing_01_remember import load_customers
from demo_telco_04_remember_guess import BILL
from demo_telco_05_blame import PAYMENT, churn_model

PAPERLESS = "paperlessBilling"


def show_long_tenure(customers):
    left = customers.loc[customers["left"] & customers["tenure"].ge(36)]
    stayed = customers.loc[~customers["left"] & customers["tenure"].ge(60)]
    print("1. What separates long-time customers who left from those who stayed longer?")
    print(f"   {len(left):,} left after at least 3 years "
          f"(median {left['tenure'].median():g} months). "
          f"{len(stayed):,} were still customers after at least 5 years "
          f"(median {stayed['tenure'].median():g} months).")
    print("   Among those who left compared with those who stayed:")
    for field, value, label in [
        ("contract", "Month_to_month", "Had a month-to-month contract"),
        ("contract", "Two_year", "Had a two-year contract"),
        ("internetService", "Fiber_optic", "Had fiber internet"),
        ("techSupport", "No", "Had internet service without a tech support plan"),
        (PAYMENT, "Electronic_check", "Paid by electronic check"),
    ]:
        left_share, stayed_share = (
            group[field].dropna().eq(value).mean() for group in (left, stayed)
        )
        print(f"   - {label} — {left_share:.1%} vs {stayed_share:.1%}.")
    print(f"   - Median monthly bill — ${left[BILL].median():.2f} vs "
          f"${stayed[BILL].median():.2f}.")

    five_year = customers.loc[customers["tenure"].ge(60)]
    rates = five_year.groupby("contract")["left"].mean()
    print("   The contract gap also appears among customers with at least 5 years "
          f"of tenure. {rates['Month_to_month']:.1%} of month-to-month customers left, "
          f"compared with {rates['Two_year']:.1%} on two-year contracts.")


def show_paperless(customers):
    print("\n2. Is paperless billing linked to higher churn in higher-risk groups?")
    print(f"   Across all customers, {customers['left'].mean():.1%} left. "
          "The groups below overlap.")
    no_family = customers["partner"].eq("No") & customers["dependents"].eq("No")
    for label, group in [
        ("Senior citizens", customers.loc[customers["SeniorCitizen"].eq(1)]),
        ("Customers with no partner or dependents", customers.loc[no_family]),
    ]:
        known = group.loc[group[PAPERLESS].isin(["Yes", "No"])]
        raw = known.groupby(PAPERLESS)["left"].agg(["mean", "size"])
        features = known.drop(columns=["left", "churn", "customerID", "csv_line",
                                       "TotalCharges-"])
        features = features.loc[:, ~features.columns.str.endswith("X")]
        model = churn_model(features).fit(features, known["left"])
        paperless, paper = [
            model.predict_proba(features.assign(paperlessBilling=option))[:, 1].mean()
            for option in ("Yes", "No")
        ]
        gap = 100 * (paperless - paper)
        direction = "higher" if gap >= 0 else "lower"
        print(f"   {label} ({group['left'].mean():.1%} left overall)")
        print(f"   - In the records, {raw.at['Yes', 'mean']:.1%} left with paperless "
              f"billing ({raw.at['Yes', 'size']:,} customers) vs "
              f"{raw.at['No', 'mean']:.1%} with paper bills "
              f"({raw.at['No', 'size']:,} customers).")
        print(f"   - After adjustment, estimated churn was {paperless:.1%} with "
              f"paperless billing vs {paper:.1%} with paper bills "
              f"({abs(gap):.1f} percentage points {direction} with paperless).")
    print("   The model compares billing options for the same mix of customers, "
          "accounting for tenure, contracts, services, monthly bills, payment methods "
          "and demographics. Whether switching customers to paper would prevent "
          "departures remains untested.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].copy()
    numeric = ["tenure", BILL, "SeniorCitizen"]
    customers[numeric] = customers[numeric].apply(pd.to_numeric, errors="coerce")
    customers["left"] = customers["churn"].eq("Yes")
    show_long_tenure(customers)
    show_paperless(customers)


if __name__ == "__main__":
    main()
