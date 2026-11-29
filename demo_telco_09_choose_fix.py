"""Compare two retention offers using historical churn scenarios."""

from pathlib import Path

import pandas as pd

from demo_telco_03_remember import CHARGES, PROFILE
from demo_telco_07_blame import fit_model


DEMOGRAPHICS = {
    "SeniorCitizen": {0: "Non-seniors", 1: "Senior citizens"},
    "gender": {"Female": "Women", "Male": "Men"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {"Yes": "Customers with dependents", "No": "Customers without dependents"},
}


def compare_discount(customers):
    bill = customers[CHARGES]
    discounted = bill * 0.9
    bundle = customers.groupby(list(PROFILE), dropna=False).ngroup()
    model, features = fit_model(customers, bundle.astype(str), bill.to_frame())
    bills = bill.groupby(bundle)
    supported = bills.transform("size").ge(10) & discounted.ge(bills.transform("min"))
    savings = bill - discounted
    baseline = model.predict_proba(features)[:, 1]
    offer = model.predict_proba(features.assign(**{CHARGES: discounted}))[:, 1]
    avoided = pd.Series(baseline - offer, index=savings.index)

    print("1. Who should get the 10% monthly discount?")
    print("I ranked groups by estimated churn avoided per $1,000 of monthly discounts, "
          "assuming everyone in the group gets the lower bill and keeps the same services.")
    print("Most reduced bills fall outside the observed price range for the same "
          "services and contract. Treat the ranking as a starting point for a pilot.")
    results = []
    for field, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            group = customers[field].eq(value)
            cost = savings.loc[group].sum()
            if cost:
                benefit = avoided.loc[group].sum()
                results.append((1000 * benefit / cost, label, cost, benefit,
                                (group & supported).sum(), group.sum()))

    for score, label, cost, benefit, count, total in sorted(results, reverse=True):
        print(f"  {label} — {score:+.2f} fewer modeled departures per $1,000, "
              f"{benefit:+.1f} fewer for ${cost:,.0f}/month "
              f"({count:,} of {total:,} reduced bills within the comparison range).")
    score, label, *_ = max(results)
    if score > 0:
        print(f"Start a randomized discount pilot with {label.lower()}, the top group "
              "under this budget measure.")
    else:
        print(f"{label} ranked first, but the model estimates no churn reduction. "
              "Use a small randomized pilot in that group before funding a rollout.")
    print("The file contains past bills and departures. Only a test with a group "
          "that receives no offer can measure the discount's actual impact.")


def compare_free_line(customers):
    phone = customers.loc[customers["SeniorCitizen"].eq(1)
                          & customers["phoneService"].eq("Yes")
                          & customers["multipleLines"].isin(["No", "Yes"])]
    line = phone["multipleLines"].eq("Yes").astype(float)
    services = [field for field in PROFILE if field != "multipleLines"]
    bundle = phone.groupby(services, dropna=False).ngroup()
    bill = phone[CHARGES]
    multi_bills = bill.where(line.eq(1)).groupby(bundle)
    eligible = line.eq(0)
    comparable = eligible & multi_bills.transform("min").notna()
    price_overlap = comparable & bill.between(multi_bills.transform("min"),
                                              multi_bills.transform("max"))

    print("\n2. How much could a free second line reduce senior churn?")
    print(f"Historically, {phone.loc[eligible, 'churn'].eq('Yes').mean():.1%} of seniors "
          f"with one line left, compared with {phone.loc[~eligible, 'churn'].eq('Yes').mean():.1%} "
          "of seniors with multiple lines.")
    if comparable.any():
        model, features = fit_model(phone, bundle.astype(str),
                                    bill.to_frame().assign(extra_line=line))
        target = features.loc[comparable]
        current = model.predict_proba(target)[:, 1].mean()
        offer = model.predict_proba(target.assign(extra_line=1.0))[:, 1].mean()
        direction = "lower" if offer < current else "higher"
        print(f"For {len(target):,} of {eligible.sum():,} seniors with one line, we found "
              "multi-line seniors with the same other services and contract. "
              "Holding the bill fixed and accounting for "
              f"recorded details such as tenure, estimated churn goes from {current:.1%} "
              f"to {offer:.1%} ({100 * abs(current - offer):.1f} percentage points {direction}).")
        print(f"Only {price_overlap.sum():,} of those current bills fell within the "
              "multi-line price range for the same services and contract, so the "
              "estimate depends heavily on predicting at prices rarely seen for two lines.")
    else:
        print("The recorded bills give no comparable one-line and multi-line seniors "
              "at the same prices within service and contract groups.")
    print("The actual improvement from a free-line offer is unknown. These accounts "
          "show who had multiple lines, and a randomized offer would measure take-up "
          "and how much churn the offer prevents.")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    customers = pd.read_csv(path, na_values="?")
    customers = customers.loc[customers["churn"].isin(["Yes", "No"])].dropna(subset=[CHARGES])
    compare_discount(customers)
    compare_free_line(customers)


if __name__ == "__main__":
    main()
