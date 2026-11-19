"""Use historical churn to prioritize and evaluate two retention offers."""

from collections import defaultdict
from pathlib import Path

import ezr


DATA = Path(__file__).resolve().parent / "data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEMOGRAPHICS = {
    "gender": {"Female": "women", "Male": "men"},
    "SeniorCitizen": {1: "senior citizens", 0: "non-seniors"},
    "partner": {"Yes": "customers with a partner", "No": "customers without a partner"},
    "dependents": {
        "Yes": "customers with dependents",
        "No": "customers without dependents",
    },
}


def choose_discount(rows):
    print("10% monthly discount")
    groups = []
    for field, labels in DEMOGRAPHICS.items():
        for value, label in labels.items():
            members = [
                row for row in rows
                if row[field] == value and isinstance(row["MonthlyCharges-"], (int, float))
            ]
            if not members:
                continue
            cost = 0.10 * sum(row["MonthlyCharges-"] for row in members)
            if cost > 0:
                churned = sum(row["churn"] == "Yes" for row in members)
                groups.append((1000 * churned / cost, label, len(members), churned, cost))

    if not groups:
        print("There are no eligible groups with usable monthly charges.")
        return

    score, label, count, churned, cost = max(groups)
    print(
        f"Start with {label}. In the historical data, {churned:,} of "
        f"{count:,} customers in this group left ({churned / count:.1%}). "
        f"Offering the discount across a group this size would cost "
        f"about ${cost:,.0f} per month at full uptake."
    )
    print(
        f"This group had the most historical departures per $1,000 of monthly "
        f"discount cost ({score:.1f}) among the eight groups defined by gender, "
        "senior status, partner status, or dependents."
    )
    print(
        "This ranking assumes the discount would prevent the same share of "
        "departures in each group. The data contain no discount results. "
        "Use a randomized pilot to measure how many departures the offer prevents."
    )


def estimate_line_offer(rows):
    print("\nFree additional phone line for senior citizens")
    strata = defaultdict(lambda: {"No": [0, 0], "Yes": [0, 0]})
    eligible = 0
    for row in rows:
        lines = row["multipleLines"]
        if row["SeniorCitizen"] != 1 or row["phoneService"] != "Yes":
            continue
        eligible += lines == "No"
        if lines not in ("Yes", "No"):
            continue
        contract, internet, tenure = (
            row["contract"], row["internetService"], row["tenure"]
        )
        if "?" in (contract, internet) or not isinstance(tenure, (int, float)):
            continue
        tenure_band = min(int(tenure) // 12, 6)
        counts = strata[contract, internet, tenure_band][lines]
        counts[0] += 1
        counts[1] += row["churn"] == "Yes"

    covered = left = comparison_left = 0
    for stratum in strata.values():
        single_count, single_left = stratum["No"]
        multiple_count, multiple_left = stratum["Yes"]
        if single_count and multiple_count:
            covered += single_count
            left += single_left
            comparison_left += single_count * multiple_left / multiple_count

    if covered:
        single_rate = left / covered
        comparison_rate = comparison_left / covered
        difference = 100 * (single_rate - comparison_rate)
        direction = "lower" if difference >= 0 else "higher"
        print(
            f"Among {covered:,} of {eligible:,} eligible seniors with comparable "
            f"customers, {single_rate:.1%} of single-line customers left. "
            f"The churn rate for seniors who already had multiple lines was "
            f"{comparison_rate:.1%} after adjusting for contract, internet service, "
            f"and tenure in one-year bands. That is {abs(difference):.1f} "
            f"percentage points {direction}."
        )
    else:
        print("The data have no comparable groups of seniors with and without multiple lines.")
    print(
        "These records cannot establish how much a free line would reduce churn. "
        "To measure the improvement, randomly offer the free line to some "
        "single-line seniors and compare departures over the same period."
    )


def main():
    source = ezr.csv(str(DATA))
    names = next(source)
    table = ezr.Tbl(rows_with_missing_values(names, source))
    churn_index = names.index("churn")
    rows = [
        dict(zip(names, row)) for row in table.rows
        if row[churn_index] in ("Yes", "No")
    ]
    choose_discount(rows)
    estimate_line_offer(rows)


def rows_with_missing_values(names, source):
    yield names
    for row in source:
        yield ["?" if value == "" else value for value in row]


if __name__ == "__main__":
    main()
