"""Estimate retention opportunities for two proposed telecom offers."""

import csv
from statistics import mean

from demo_telco_01_remember import DATA, MISSING
from demo_telco_03_remember import churn_rates, show_rate
from demo_telco_04_remember_guess import BILL, monthly_bill
from demo_telco_07_blame import CONTROLS, SERVICES, STREAMING, gap, within_bundles


DISCOUNT = 0.10
BUNDLE = SERVICES + STREAMING
DEMOGRAPHICS = {
    "SeniorCitizen": {"0": "Non-seniors", "1": "Senior citizens"},
    "gender": {"Female": "Women", "Male": "Men"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {"Yes": "Customers with dependents", "No": "Customers without dependents"},
}


def discount_offer(customers):
    results = []
    for field, levels in DEMOGRAPHICS.items():
        for value, name in levels.items():
            group = [row for row in customers if row[field] == value]
            bills = [monthly_bill(row) for row in group]
            price, = within_bundles(group, BUNDLE, (BILL, *CONTROLS), 1)
            # The shared regression scales the bill by its range in each cohort.
            span = max(bills) - min(bills)
            average_cut = DISCOUNT * mean(bills)
            cost = len(group) * average_cut
            fewer = len(group) * price[0] * average_cut / span
            results.append((fewer / cost, name, len(group), cost, fewer,
                            gap((-price[0], price[1]), average_cut / span)))

    print("Who should get the 10% monthly discount?")
    print("For a limited budget, we ranked overlapping demographic groups by estimated "
          "churn reduction per dollar of discounts. We compared bills within the same "
          "service bundles and accounted for contract, tenure and billing habits.")
    for _, name, count, cost, fewer, change in sorted(results, reverse=True):
        direction = "fewer" if fewer >= 0 else "more"
        print(f"- {name} ({count:,}) — ${cost:,.0f}/month for a group this size, "
              f"{abs(fewer):.0f} estimated {direction} departures, churn change {change}.")
    _, name, _, _, fewer, _ = max(results)
    if fewer > 0:
        print(f"If choosing one group for a trial, start with {name.lower()}. "
              "The estimated change for this group is uncertain and could go either way.")
    else:
        print("The bill comparisons give no demographic a positive estimated benefit.")
    print("These figures use the churn recorded in the snapshot. The discount cost is "
          "monthly, and the estimated departures have no measured monthly time frame. "
          "Past bills cannot establish how customers will respond to a discount.")


def senior_offer(customers):
    seniors = [row for row in customers if row["SeniorCitizen"] == "1"
               and row["phoneService"] == "Yes" and row["multipleLines"] in {"Yes", "No"}]
    rates = churn_rates(seniors, "multipleLines")
    estimate, = within_bundles(seniors, tuple(field for field in BUNDLE if field != "multipleLines"),
                               ("multipleLines", BILL, *CONTROLS), 1)
    print("\nHow much might a free second line change senior churn?")
    show_rate("Seniors with one line (eligible for the offer)", rates["No"])
    show_rate("Seniors with multiple lines", rates["Yes"])
    print(f"At the same monthly bill, the estimated churn change with multiple lines was "
          f"{gap(estimate)}. The comparison accounts for other services, contract, "
          "tenure and billing habits. The range spans both a decrease and an increase, "
          "so there is no clear evidence of an improvement.")
    print("The records show existing lines and bills. The effect of offering a free "
          "line, including how many seniors would accept, would need to be measured in a trial.")


def main():
    required = (*BUNDLE, "tenure", BILL, "contract", "paymentMethod", "paperlessBilling")
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        customers = [dict(row, TenureMonths=row["tenure"])
                     for raw in csv.DictReader(source)
                     if (row := {key: value.strip() for key, value in raw.items()})
                     and row["churn"] in {"Yes", "No"}
                     and all(row[field] not in MISSING for field in required)]
    discount_offer(customers)
    senior_offer(customers)


if __name__ == "__main__":
    main()
