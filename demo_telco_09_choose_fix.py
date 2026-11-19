"""Prioritize a retention discount and compare senior churn by phone-line count."""

from collections import defaultdict

import ezr
from demo_telco_03_remember import describe
from demo_telco_04_remember_guess import BILL, DATA
from demo_telco_07_blame import SERVICES, STREAMING, compare, group_accounts


DEMOGRAPHICS = ("SeniorCitizen", "partner", "dependents")
LINE = "multipleLines"


def outcomes(rows):
    return ezr.adds((row["churn"] for row in rows), ezr.Sym())


def choose_discount(customers):
    cohorts = defaultdict(list)
    for row in customers:
        key = tuple(row[field] for field in DEMOGRAPHICS)
        if "?" not in key and row[BILL] != "?":
            cohorts[key].append(row)

    def opportunity(item):
        _, rows = item
        cost = 0.10 * sum(row[BILL] for row in rows)
        return outcomes(rows).has.get("Yes", 0) / cost

    (senior, partner, dependents), cohort = max(cohorts.items(), key=opportunity)
    label = ", ".join((
        "senior customers" if senior == 1 else "non-senior customers",
        "with a partner" if partner == "Yes" else "without a partner",
        "with dependents" if dependents == "Yes" else "without dependents",
    ))
    active = [row for row in cohort if row["churn"] == "No"]
    monthly_cost = 0.10 * sum(row[BILL] for row in active)
    print("1. Who should get the 10% monthly discount?")
    print(f"Start with {label}. Their historical churn was {describe(outcomes(cohort))}.")
    print(f"Offering it to the {len(active):,} accounts in this group recorded as staying "
          f"would cost about ${monthly_cost:,.0f} per month at the bills on file.")
    print("I ranked groups by past departures per dollar it would have cost to discount "
          "every recorded account in the group. This favors the best use of a limited "
          "budget if the discount prevents the same share of departures in each group. "
          "A trial with a randomly selected comparison group can measure actual savings in churn.")


def compare_lines(customers):
    seniors = [row for row in customers if row["SeniorCitizen"] == 1
               and row[LINE] in ("No", "Yes")]
    print("\n2. How much would a free extra phone line reduce senior churn?")
    for value, label in (("No", "One line"), ("Yes", "Multiple lines")):
        print(f"  {label} — {describe(outcomes(row for row in seniors if row[LINE] == value))}.")

    services = tuple(field for field in (*SERVICES, *STREAMING) if field != LINE)
    comparable = [row for row in seniors
                  if all(row[field] != "?" for field in (*services, "tenure", "contract", BILL))]
    print("Comparing seniors with the same other services, contract type and "
          "12-month tenure band, and giving larger groups more weight:")
    compare(group_accounts(comparable, services), lambda _: lambda row: row[LINE] == "Yes",
            "One line", "Multiple lines")
    print("The records show existing subscriptions. The churn reduction from a free line "
          "is unknown. To measure it, randomly offer a free line to some seniors with "
          "one line and compare their churn with those who receive no offer.")


def main():
    source = ezr.csv(DATA)
    header = next(source)
    customers = [dict(zip(header, row)) for row in source]
    customers = [row for row in customers if row["churn"] in ("Yes", "No")]
    choose_discount(customers)
    compare_lines(customers)


if __name__ == "__main__":
    main()
