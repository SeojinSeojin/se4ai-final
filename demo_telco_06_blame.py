"""Describe long-tenure churn and compare billing groups in the Telco data."""

from collections import defaultdict
from itertools import chain
from math import sqrt
from pathlib import Path

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
TENURE = "tenure"
CHURN = "churn"
BILLING = "paperlessBilling"
CONTRACT = "contract"


def load_customers():
    source = ezr.csv(str(DATA))
    header = next(source)
    # Mark the identifier as ignored and normalize blank cells to MOOT missing values.
    header[header.index("customerID")] = "customerIDX"
    rows = ([value if value != "" else "?" for value in row] for row in source)
    table = ezr.Tbl(chain([header], rows))
    names = {column.txt: index for index, column in table.cols.items()}
    return table, names


def share(table, names, field, value):
    column = table.cols[names[field]]
    return column.has.get(value, 0) / column.n


def describe_long_tenure(table, names):
    tenure, churn = names[TENURE], names[CHURN]
    left = ezr.clone(table, [
        row for row in table.rows
        if row[tenure] != "?" and 36 <= row[tenure] < 60 and row[churn] == "Yes"
    ])
    stayed = ezr.clone(table, [
        row for row in table.rows
        if row[tenure] != "?" and row[tenure] >= 60 and row[churn] == "No"
    ])
    print("What separates long-tenured customers who leave from those who stay longer?")
    print(f"We compared {len(left.rows):,} customers who left after 3 to under 5 years "
          f"with {len(stayed.rows):,} customers still active after at least 5 years.")
    for label, field, value in (
        ("On month-to-month contracts", CONTRACT, "Month_to_month"),
        ("On two-year contracts", CONTRACT, "Two_year"),
        ("Paying by electronic check", "paymentMethod", "Electronic_check"),
        ("Using fiber internet", "internetService", "Fiber_optic"),
    ):
        left_share = share(left, names, field, value)
        stayed_share = share(stayed, names, field, value)
        print(f"  {label}: {left_share:.1%} of those who left vs "
              f"{stayed_share:.1%} of those who stayed longer.")
    charge = names["MonthlyCharges-"]
    print(f"  Average monthly bill: ${ezr.mid(left.cols[charge]):.2f} vs "
          f"${ezr.mid(stayed.cols[charge]):.2f}, respectively.")
    print("For a limited-budget outreach pilot, start with long-tenured customers "
          "on month-to-month contracts. These groups differ in tenure by design, "
          "so the gaps describe the two groups in this snapshot.")


def churn_rate(rows, churn):
    return sum(row[churn] == "Yes" for row in rows) / len(rows)


def compare_billing(table, names):
    senior, dependents = names["SeniorCitizen"], names["dependents"]
    churn, billing = names[CHURN], names[BILLING]
    tenure, contract = names[TENURE], names[CONTRACT]
    demographics = defaultdict(list)
    for row in table.rows:
        if (row[senior] in (0, 1) and row[dependents] in ("Yes", "No")
                and row[churn] in ("Yes", "No")):
            demographics[row[senior], row[dependents]].append(row)

    print("\nIs paperless billing linked to higher churn in high-risk demographics?")
    print("We compared four demographic groups by senior status and whether "
          "customers had dependents. Results below are for the two highest-churn groups with at least 100 customers.")
    eligible = {key: rows for key, rows in demographics.items() if len(rows) >= 100}
    # Analyze the two highest observed churn groups before looking at billing.
    highest_risk = sorted(
        eligible, key=lambda key: churn_rate(eligible[key], churn), reverse=True
    )[:2]
    for key in highest_risk:
        rows = eligible[key]
        senior_label = "Seniors" if key[0] else "Non-seniors"
        dependents_label = "with dependents" if key[1] == "Yes" else "without dependents"
        print(f"  {senior_label} {dependents_label}: {churn_rate(rows, churn):.1%} "
              f"overall churn ({len(rows):,} customers).")
        groups = {value: [row for row in rows if row[billing] == value]
                  for value in ("Yes", "No")}
        print(f"    Paperless: {churn_rate(groups['Yes'], churn):.1%} churn "
              f"(n={len(groups['Yes']):,}). "
              f"Paper bills: {churn_rate(groups['No'], churn):.1%} "
              f"(n={len(groups['No']):,}).")

        strata = defaultdict(lambda: {"Yes": [], "No": []})
        for row in rows:
            if row[billing] in groups and row[tenure] != "?" and row[contract] != "?":
                strata[row[contract], row[tenure] // 12][row[billing]].append(row)
        difference = variance = covered = 0
        for stratum in strata.values():
            paperless, paper = stratum["Yes"], stratum["No"]
            if min(len(paperless), len(paper)) < 5:
                continue
            p, q = churn_rate(paperless, churn), churn_rate(paper, churn)
            size = len(paperless) + len(paper)
            covered += size
            difference += size * (p - q)
            variance += size**2 * (p * (1 - p) / len(paperless)
                                   + q * (1 - q) / len(paper))
        if covered:
            gap = difference / covered
            margin = 1.96 * sqrt(variance) / covered
            print(f"    Comparing customers on the same contract type and within "
                  f"the same 12-month tenure band, paperless churn was "
                  f"{100 * abs(gap):.1f} percentage points {'higher' if gap >= 0 else 'lower'} "
                  f"(approx. 95% interval for the difference: "
                  f"{100 * (gap - margin):+.1f} to {100 * (gap + margin):+.1f} points).")
            print(f"    This comparison covers {covered:,} of {len(rows):,} customers "
                  "in bands with at least five customers on each billing type.")
        else:
            print("    Too few comparable customers for a contract and tenure comparison.")

    print("The data show an association. Billing preference, payment method, and "
          "other customer differences could help explain it. This snapshot cannot "
          "tell us whether switching customers to paper bills would reduce churn.")


def main():
    table, names = load_customers()
    describe_long_tenure(table, names)
    compare_billing(table, names)


if __name__ == "__main__":
    main()
