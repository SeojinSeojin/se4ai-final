"""Compare long-tenure customers and examine paperless billing by demographic."""

import pandas as pd

from demo_marketing_01_remember import load_customers
from demo_telco_03_remember import BILL
from demo_telco_05_blame import PAYMENT, payment_model


BILLING = "paperlessBilling"


def compare_long_tenure(customers):
    left = customers.loc[customers["left"] & customers["Tenure"].between(36, 59)]
    stayed = customers.loc[~customers["left"] & customers["Tenure"].ge(60)]
    print("1. What separates customers who left after several years from longer-staying customers?")
    print(f"Comparing {len(left):,} customers who left after 36–59 months with "
          f"{len(stayed):,} who were still with us after 60 months or more.")
    print(f"  {'Account detail':<29} {'Left':>8} {'Stayed':>8}")
    for column, value, label in [
        ("contract", "Month_to_month", "Month-to-month contract"),
        ("contract", "Two_year", "Two-year contract"),
        ("internetService", "Fiber_optic", "Fiber internet"),
        ("techSupport", "Yes", "Has tech support"),
        (PAYMENT, "Electronic_check", "Pays by electronic check"),
    ]:
        shares = [group[column].dropna().eq(value).mean() for group in (left, stayed)]
        print(f"  {label:<29} {shares[0]:>8.1%} {shares[1]:>8.1%}")
    print(f"  {'Typical monthly bill':<29} ${left[BILL].median():>7.2f} "
          f"${stayed[BILL].median():>7.2f}")
    same_tenure = customers.loc[~customers["left"] & customers["Tenure"].between(36, 59)]
    month_to_month = same_tenure["contract"].dropna().eq("Month_to_month").mean()
    print(f"Among customers who stayed and also had 36–59 months with us, "
          f"{month_to_month:.1%} were on month-to-month contracts. Contract type is a "
          "signal for prioritizing retention outreach among established customers.")


def compare_billing(customers):
    known = customers.loc[customers[BILLING].isin(["Yes", "No"])]
    risk = known.groupby(["SeniorCitizen", "dependents"])["left"].mean()
    print("\n2. Is paperless billing linked to higher churn in high-risk demographics?")
    print("Here are the two groups with the highest overall churn when splitting "
          "customers by senior status and whether they have dependents.")
    columns = ["Tenure", BILL, "gender", "partner", "contract", "internetService",
               "techSupport", "onlineSecurity", PAYMENT, BILLING]
    for (senior, dependents), overall in risk.nlargest(2).items():
        group = known.loc[known["SeniorCitizen"].eq(senior) &
                          known["dependents"].eq(dependents)]
        label = "Seniors" if senior else "Non-seniors"
        family = "with dependents" if dependents == "Yes" else "without dependents"
        observed = group.groupby(BILLING)["left"].agg(["mean", "size"])
        features = group[columns]
        model = payment_model(features).fit(features, group["left"])
        paperless, paper = [
            model.predict_proba(features.assign(paperlessBilling=value))[:, 1].mean()
            for value in ("Yes", "No")
        ]
        gap = 100 * (paperless - paper)
        print(f"  {label} {family} ({overall:.1%} overall churn)")
        print(f"    Observed churn was {observed.loc['Yes', 'mean']:.1%} with paperless "
              f"billing ({observed.loc['Yes', 'size']:,} accounts) and "
              f"{observed.loc['No', 'mean']:.1%} with paper billing "
              f"({observed.loc['No', 'size']:,} accounts).")
        print(f"    For the same mix of accounts, estimated churn was {paperless:.1%} "
              f"with paperless billing and {paper:.1%} with paper billing "
              f"({gap:+.1f} percentage points for paperless).")
    print("The estimates account for time with us, monthly bills, contract, payment method, "
          "internet and support services, gender, and partner status. The records show "
          "an association. Whether switching billing would improve retention remains unknown.")


def main():
    customers = load_customers("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].assign(
        left=lambda rows: rows["churn"].eq("Yes"),
        Tenure=lambda rows: pd.to_numeric(rows["tenure"], errors="coerce"),
    )
    compare_long_tenure(customers)
    compare_billing(customers)


if __name__ == "__main__":
    main()
