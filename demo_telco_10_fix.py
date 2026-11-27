"""Use historical churn comparisons to prioritize two retention offers."""

from collections import defaultdict

from demo_telco_01_remember import DATA, load_customers, tenure_group
from demo_telco_03_remember import churn_by


MONTHLY = "Month_to_month"
YEARLY = "One_year"
INTERNET = {"Fiber_optic": "Fiber", "DSL": "DSL", "No": "No internet"}
MIN_COMPARISON = 30


def compare(rows, field, current, alternative):
    """Weight both churn rates by the current customers' mix of comparable groups."""
    groups = defaultdict(list)
    for row in rows:
        quarter = max(0, int(row["tenure"]) - 1) // 3
        groups[row["internetService"], quarter].append(row)

    current_left = expected_left = current_count = alternative_count = 0
    for group in groups.values():
        rates = churn_by(group, field)
        if current in rates and alternative in rates:
            left, count = rates[current]
            other_left, other_count = rates[alternative]
            current_left += left
            expected_left += count * other_left / other_count
            current_count += count
            alternative_count += other_count
    if current_count:
        return (current_left / current_count, expected_left / current_count,
                current_count, alternative_count)


def describe(result):
    current, alternative, count, other_count = result
    return (f"{current:.1%} vs. {alternative:.1%} churn "
            f"({abs(current - alternative) * 100:.1f} percentage points "
            f"{'lower' if alternative <= current else 'higher'} for the alternative; "
            f"{count:,} current and {other_count:,} comparison accounts)")


def main():
    customers = [row for _, row in load_customers(DATA)
                 if row["churn"] in ("Yes", "No")
                 and row["tenure"] not in (None, "?")
                 and row["internetService"] in INTERNET]

    print("Free tech support for first-year month-to-month customers")
    eligible = [row for row in customers if row["contract"] == MONTHLY
                and int(row["tenure"]) <= 12 and row["techSupport"] in ("No", "Yes")]
    result = compare(eligible, "techSupport", "No", "Yes")
    if result:
        target = sum(row["techSupport"] == "No" for row in eligible)
        print(f"Without vs. with support: {describe(result)}.")
        print(f"The comparison covers {result[2]:,} of {target:,} eligible accounts "
              "without support. Tech support requires internet service.")
    else:
        print("There are too few comparable accounts to estimate a historical gap.")
    print("The actual drop from giving support away is unknown. The records show "
          "who had support and who left.")

    print("\nDiscount to switch from month-to-month to a one-year contract")
    segments = defaultdict(list)
    for row in customers:
        if row["contract"] in (MONTHLY, YEARLY):
            segment = INTERNET[row["internetService"]], tenure_group(int(row["tenure"]))
            segments[segment].append(row)

    ranking = []
    for (plan, tenure), rows in segments.items():
        result = compare(rows, "contract", MONTHLY, YEARLY)
        if result and min(result[2:]) >= MIN_COMPARISON:
            ranking.append((result[0] - result[1], plan, tenure, result))

    print("Month-to-month vs. one-year churn, ranked by the historical reduction. "
          f"Each listed segment has at least {MIN_COMPARISON} comparable accounts "
          "on each contract type.")
    for _, plan, tenure, result in sorted(ranking, reverse=True):
        print(f"  {plan}, {tenure}: {describe(result)}.")
    if not ranking:
        print("No segments have enough comparable accounts to rank.")
    print("Both comparisons use the same internet plan and three-month tenure bands, "
          "weighted to the mix of customers eligible for each offer. Other differences "
          "between customers could explain part or all of the gaps.")
    print("For a limited-budget discount pilot, use the largest gaps to choose whom "
          "to test. Randomly assign the offer within those segments to measure how many "
          "customers accept and how much churn actually falls.")


if __name__ == "__main__":
    main()
