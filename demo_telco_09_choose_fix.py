"""Choose a discount audience and estimate the churn gap for a second line."""

from pathlib import Path

import ezr
from demo_telco_06_blame import BILL, DEMOGRAPHICS
from demo_telco_07_blame import SERVICES, STREAMING, fit, percent_points
from demo_telco_08_blame import MISSING, group_churn


DISCOUNT = 0.10
AUDIENCES = (
    *DEMOGRAPHICS,
    ("SeniorCitizen", 0, "Non-senior customers"),
    ("partner", "Yes", "Customers with a partner"),
    ("dependents", "Yes", "Customers with dependents"),
    ("gender", "Female", "Women"),
    ("gender", "Male", "Men"),
)


def choose_discount(rows):
    billed = [row for row in rows if row[BILL] not in MISSING]
    choices = []
    for field, value, label in AUDIENCES:
        group = [row for row in billed if row[field] == value]
        rate, left, total = group_churn(group, lambda row: row[field])[value]
        cost = DISCOUNT * sum(row[BILL] for row in group)
        choices.append((1_000 * left / cost, label, rate, total, cost))

    choices.sort(reverse=True)
    print("Who should get the 10% monthly discount?")
    print(f"  Start with {choices[0][1].lower()}. They had the most past departures "
          "per dollar of monthly discount among the demographic groups compared.")
    print("  This ranking assumes the offer prevents the same fraction of would-be "
          "departures in each group. The groups overlap.")
    for score, label, rate, total, cost in choices:
        print(f"    {label} | {rate:.1%} left among {total:,} customers | "
              f"${cost:,.0f}/month for the full group | "
              f"{score:.1f} past departures per $1,000 of monthly discount")
    print("  For a limited-budget trial, randomly offer the discount to some customers "
          "in this group and compare their churn with others who pay the usual price.")


def estimate_line_offer(rows):
    profiles = tuple(field for field in (*SERVICES, *STREAMING, "contract")
                     if field not in ("phoneService", "multipleLines"))
    controls = ("tenure", BILL, "gender", "partner", "dependents",
                "paperlessBilling", "paymentMethod")
    seniors = [row for row in rows if row["SeniorCitizen"] == 1
               and row["phoneService"] == "Yes" and row["multipleLines"] in ("No", "Yes")
               and all(row[field] not in MISSING for field in (*profiles, *controls))]
    rates = group_churn(seniors, lambda row: row["multipleLines"])
    multiple = [row["multipleLines"] == "Yes" for row in seniors]
    churn = [row["churn"] == "Yes" for row in seniors]
    gap, = fit(seniors, profiles, controls, [multiple], churn)

    print("\nHow much might a free second phone line reduce senior churn?")
    for value, label in (("No", "One line"), ("Yes", "Multiple lines")):
        rate, left, total = rates[value]
        print(f"  {label} | {rate:.1%} left ({left:,} of {total:,} seniors).")
    print("  Comparing seniors with the same contract and other services, and "
          "accounting for monthly bill, tenure, demographics and billing choices, "
          f"the estimated change with multiple lines was {percent_points(*gap)}.")
    print("  The range includes both a drop and a rise in churn. A trial with "
          "one-line seniors would measure the effect of the free offer itself.")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    names = next(source)
    rows = [dict(zip(names, values)) for values in source]
    known = [row for row in rows if row["churn"] in ("Yes", "No")]
    choose_discount(known)
    estimate_line_offer(known)


if __name__ == "__main__":
    raise SystemExit(ezr.run(main))
