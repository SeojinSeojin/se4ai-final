"""Compare a targeted discount and an extra phone line using telco records."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEMOGRAPHICS = {
    "gender": {"Female": "women", "Male": "men"},
    "SeniorCitizen": {"1": "senior citizens", "0": "non-seniors"},
    "partner": {"Yes": "customers with a partner", "No": "customers without a partner"},
    "dependents": {
        "Yes": "customers with dependents",
        "No": "customers without dependents",
    },
}


def churn_rate(rows):
    return mean(row["churn"] == "Yes" for row in rows)


def recommend_discount(rows):
    # With equal proportional lift, the assumed lift cancels in this ranking.
    candidates = []
    for column, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            group = [row for row in rows if row[column] == value]
            if group:
                cost = sum(float(row["MonthlyCharges-"]) for row in group) * 0.10
                if cost > 0:
                    churns = sum(row["churn"] == "Yes" for row in group)
                    candidates.append((churns / cost, label, group, cost))

    _, label, group, cost = max(candidates, key=lambda candidate: candidate[0])
    print(f"10% monthly discount — prioritize {label}.")
    print(f"  This group has {len(group):,} customers and a {churn_rate(group):.1%} "
          f"recorded churn rate. Discounting every bill in the group would cost "
          f"about ${cost:,.0f} per month at the recorded prices.")
    print("  This group ranks first for expected churn prevented per discount dollar "
          "if the offer cuts churn by the same proportion in every group. "
          "The records do not show who received a discount, so the actual "
          "retention gain is unknown.")


def line_comparison(rows):
    # Compare eligible seniors with existing multi-line seniors in similar plans.
    strata = defaultdict(lambda: {"No": [], "Yes": []})
    eligible = 0
    for row in rows:
        lines = row["multipleLines"]
        if (row["SeniorCitizen"] != "1" or row["phoneService"] != "Yes"
                or lines not in ("No", "Yes")):
            continue
        eligible += lines == "No"
        fields = (row["contract"], row["internetService"], row["tenure"])
        if any(value in ("", "?") for value in fields):
            continue
        contract, internet, tenure = fields
        months = float(tenure)
        tenure_band = sum(months >= cutoff for cutoff in (12, 36))
        strata[contract, internet, tenure_band][lines].append(row)

    matched = 0
    one_line_churns = 0
    expected_multi_line_churns = 0
    for groups in strata.values():
        one_line, multiple = groups["No"], groups["Yes"]
        if one_line and multiple:
            matched += len(one_line)
            one_line_churns += sum(row["churn"] == "Yes" for row in one_line)
            expected_multi_line_churns += len(one_line) * churn_rate(multiple)

    print("\nFree extra phone line — the churn improvement is unknown.")
    if matched:
        one_rate = one_line_churns / matched
        multi_rate = expected_multi_line_churns / matched
        difference = multi_rate - one_rate
        direction = "higher" if difference > 0 else "lower"
        comparison = (
            f"{abs(difference):.1%}".replace("%", " percentage points")
            + f" {direction}" if difference else "the same"
        )
        print(f"  For {matched:,} of {eligible:,} seniors with one phone line, "
              "we found seniors with multiple lines and a similar contract type, "
              "internet service and time as a customer.")
        print(f"  Recorded churn was {one_rate:.1%} for the one-line group and "
              f"{multi_rate:.1%} for comparable multi-line customers "
              f"({comparison}, after weighting to the one-line group).")
    print("  Customers chose their existing plans. To measure what the free offer "
          "would change, randomly offer it to some eligible seniors and compare "
          "churn with the rest over the same period.")


def main():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        rows = [row for row in csv.DictReader(source) if row["churn"] in ("Yes", "No")]
    recommend_discount([row for row in rows if row["MonthlyCharges-"] not in ("?", "")])
    line_comparison(rows)


if __name__ == "__main__":
    main()
