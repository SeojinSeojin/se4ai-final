"""Prioritize a retention discount and assess the evidence for a free line."""

from pathlib import Path

import ezr
from demo_telco_03_remember import churn_summary
from demo_telco_07_blame import BILL, SERVICES, STREAMING, compare, grouped, split_by_bill
from demo_telco_08_blame import churn_groups


DEMOGRAPHICS = {
    "SeniorCitizen": {0: "Non-seniors", 1: "Senior citizens"},
    "gender": {"Female": "Women", "Male": "Men"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {"Yes": "Customers with dependents", "No": "Customers without dependents"},
}


def discount_report(rows):
    print("Who should get the 10% monthly discount?")
    estimates = []
    for field, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            members = [row for row in rows if row[field] == value]
            result = compare(grouped(members, SERVICES + STREAMING), split_by_bill)
            if not result:
                continue
            matched, (low_churn, high_churn, low_bill, high_bill) = result
            if high_bill <= low_bill:
                continue
            cost = 0.10 * sum(row[BILL] for row in members)
            # Scale the observed churn gap to each customer's 10% price cut.
            saves = cost * (high_churn - low_churn) / (high_bill - low_bill)
            estimates.append((1_000 * saves / cost, label, matched, cost, saves))

    if not estimates:
        print("There were too few comparable bills to rank the groups.")
        return

    ranked = sorted(estimates, reverse=True)
    score, label, _, cost, saves = ranked[0]
    if score > 0:
        print(f"Test the discount first with {label.lower()}. Applying it to every "
              f"customer in that group in the file would cost ${cost:,.0f} per month. "
              f"The historical comparison suggests about {saves:,.0f} fewer departures "
              "over the period captured by the churn records.")
    else:
        print("The historical price comparisons give no positive estimate for any group.")
    print("Estimated departures avoided per $1,000 of monthly discounts")
    for score, label, matched, _, _ in ranked:
        print(f"  {label} — {score:+.1f} ({matched:,} comparable records)")
    print("Groups overlap. The ranking compares lower and higher bills for customers "
          "with the same services, contract type and similar time with the company. "
          "It assumes the observed churn gap scales with the size of the price cut. "
          "These records contain no discount trial, so test the top group against "
          "a randomly selected group that pays its usual bill.")


def senior_report(rows):
    print("\nWould a free additional phone line reduce senior churn?")
    seniors = [row for row in rows if row["SeniorCitizen"] == 1
               and row["phoneService"] == "Yes" and row["multipleLines"] in ("No", "Yes")]
    counts = churn_groups(seniors, "multipleLines")
    print(f"  Seniors with one line — {churn_summary(counts['No'])}")
    print(f"  Seniors with multiple lines — {churn_summary(counts['Yes'])}")

    controls = tuple(field for field in SERVICES + STREAMING if field != "multipleLines")
    result = compare(grouped(seniors, controls, match_bill=True),
                     lambda group: tuple([row for row in group if row["multipleLines"] == value]
                                         for value in ("No", "Yes")))
    if result:
        matched, (one, multiple, _, _) = result
        print(f"Among {matched:,} comparable seniors, {one:.1%} with one line and "
              f"{multiple:.1%} with multiple lines left. That is "
              f"{100 * abs(multiple - one):.1f} percentage points "
              f"{'higher' if multiple >= one else 'lower'} with multiple lines.")
        print("This comparison accounts for other services, contract type, time "
              "with the company and monthly bills in $5 bands.")
    else:
        print("Too few seniors had comparable plans and bills to estimate a churn gap.")
    print("The improvement from offering a free line is unknown. The file records "
          "whether customers had multiple lines, and a trial among seniors with one line "
          "would measure how the free offer changes churn.")


def main():
    path = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    source = ezr.csv(str(path))
    names = next(source)
    fields = (*SERVICES, *STREAMING, "contract", "tenure", BILL)
    rows = [dict(zip(names, values)) for values in source]
    rows = [row for row in rows if row["churn"] in ("Yes", "No")
            and all(row[field] not in ("?", "") for field in fields)]
    discount_report(rows)
    senior_report(rows)


if __name__ == "__main__":
    main()
