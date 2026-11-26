"""Compare retention offers using the historical Telco customer snapshot."""

import csv
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DISCOUNT = 0.10
DEMOGRAPHICS = {
    "gender": {"Female": "Women", "Male": "Men"},
    "SeniorCitizen": {"1": "Senior citizens", "0": "Non-seniors"},
    "partner": {"Yes": "Customers with a partner", "No": "Customers without a partner"},
    "dependents": {"Yes": "Customers with dependents", "No": "Customers without dependents"},
}


def is_known(row, *columns):
    return all(row.get(column, "").strip() not in ("", "?") for column in columns)


def churn_rate(rows):
    return sum(row["churn"] == "Yes" for row in rows) / len(rows)


def discount_analysis(rows):
    # Break even when discounted revenue from saved accounts covers the
    # discount given to accounts that would have stayed anyway.
    candidates = []
    for column, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            group = [
                row for row in rows
                if row[column] == value and is_known(row, "MonthlyCharges-")
            ]
            if not group:
                continue
            total = sum(float(row["MonthlyCharges-"]) for row in group)
            at_risk = sum(float(row["MonthlyCharges-"]) for row in group
                          if row["churn"] == "Yes")
            if at_risk:
                break_even = DISCOUNT * (total - at_risk) / ((1 - DISCOUNT) * at_risk)
                candidates.append((break_even, label, len(group), churn_rate(group), total))

    print("1. Who should get the 10% monthly discount?")
    if not candidates:
        print("There is insufficient billing and churn data to rank the groups.")
        return

    candidates.sort()
    threshold, label, size, rate, total = candidates[0]
    print(f"Pilot the discount with {label.lower()}. In the snapshot, "
          f"{rate:.1%} of the {size:,} customers in this group churned.")
    print(f"At snapshot prices, the discount would cost ${DISCOUNT * total:,.0f} "
          "per month if every account in the group received it.")
    print("To cover the discount in monthly subscription revenue, the offer would "
          f"need to save {threshold:.1%} of the group's otherwise-lost monthly revenue, "
          "measured at full price. Here are the break-even targets by group:")
    for break_even, name, *_ in candidates:
        print(f"  {name:<30} {break_even:6.1%}")
    print("The lowest target makes this group the first choice if a discount saves "
          "a similar share of at-risk revenue across groups. This calculation uses "
          "historical churn to represent who would leave and excludes service costs. "
          "Use a randomized pilot with a holdout to measure the actual lift before rollout.")


def line_analysis(rows):
    # Compare eligible seniors with existing multiline seniors in comparable
    # groups. Weight each comparison by the number of eligible seniors.
    strata = defaultdict(lambda: {"No": [], "Yes": []})
    eligible = 0
    for row in rows:
        lines = row["multipleLines"]
        if row["SeniorCitizen"] != "1" or row["phoneService"] != "Yes" or lines not in ("No", "Yes"):
            continue
        eligible += lines == "No"
        if not is_known(row, "tenure", "contract", "internetService"):
            continue
        tenure = int(row["tenure"])
        tenure_band = sum(tenure >= cutoff for cutoff in (6, 12, 24, 48))
        strata[tenure_band, row["contract"], row["internetService"]][lines].append(row)

    count = 0
    single_churn = multiline_churn = 0.0
    for groups in strata.values():
        single, multi = groups["No"], groups["Yes"]
        if single and multi:
            count += len(single)
            single_churn += len(single) * churn_rate(single)
            multiline_churn += len(single) * churn_rate(multi)

    print("\n2. Would a free extra phone line reduce senior churn?")
    if not count:
        print("There are too few comparable seniors to estimate a churn gap.")
        return

    baseline = single_churn / count
    comparison = multiline_churn / count
    gap = (comparison - baseline) * 100
    print(f"Among {count:,} of {eligible:,} eligible seniors with comparable accounts, "
          f"single-line churn was {baseline:.1%}. Existing multiline customers had "
          f"{comparison:.1%} churn after adjusting for tenure, contract and internet service.")
    direction = "higher" if gap >= 0 else "lower"
    print(f"Churn for the multiline group was {abs(gap):.1f} percentage points {direction}.")
    print("The data does not show who was offered a free line or who would accept one, "
          "so the improvement from the offer is unknown. A randomized offer to some "
          "eligible single-line seniors, with the rest as a comparison group, would measure it.")


def main():
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        rows = [row for row in csv.DictReader(source) if row["churn"] in ("Yes", "No")]
    discount_analysis(rows)
    line_analysis(rows)


if __name__ == "__main__":
    main()
