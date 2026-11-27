"""Estimate retention opportunities from comparable historical customers."""

from statistics import mean

from demo_telco_01_remember import DATA, SERVICES, customers, tenure_band
from demo_telco_02_remember import MONTHLY
from demo_telco_06_blame import left
from demo_telco_07_blame import estimate, within_groups
from demo_telco_08_blame import INTERNET, SERVICE_NAMES, groups_for

MONTH_TO_MONTH = "Month_to_month"
ONE_YEAR = "One_year"


def support_offer(rows):
    first_year = [row for row in rows if row["contract"] == MONTH_TO_MONTH
                  and 0 < row["tenure"] <= 12 and row["techSupport"] in {"Yes", "No"}]
    eligible = [row for row in first_year if row["techSupport"] == "No"]
    fields = [field for field in SERVICES if field != "techSupport"]
    support, bills, churn = within_groups(
        first_year, fields, lambda row: row["techSupport"] == "Yes"
    )
    drop, margin = estimate(support, [-value for value in churn], [bills])
    baseline = mean(map(left, eligible))
    print("1. Free tech support for first-year month-to-month customers")
    print(f"Among {len(eligible):,} eligible internet customers without support, "
          f"{baseline:.1%} left.")
    print(f"Best estimate: {100 * drop:.1f} percentage points lower churn, "
          f"from {baseline:.1%} to about {baseline - drop:.1%} if everyone adds support.")
    print(f"The 95% statistical range is {100 * (drop - margin):+.1f} to "
          f"{100 * (drop + margin):+.1f} points of reduction. That includes a possible increase in churn.")
    print(f"The estimate uses {len(churn):,} customers with similar tenure and the same "
          "other services, adjusting for their monthly bill as a proxy for a free add-on.")


def contract_offer(rows):
    candidates = [row for row in rows if row["contract"] in {MONTH_TO_MONTH, ONE_YEAR}]
    segments = groups_for(candidates, lambda row: (row[INTERNET], tenure_band(row["tenure"])))
    ranked = []
    sparse = []
    for (internet, tenure), segment in segments.items():
        strata = groups_for(segment, lambda row: (row["tenure"], row["techSupport"]))
        monthly_count = annual_count = monthly_left = expected_left = 0
        for group in strata.values():
            contracts = groups_for(group, lambda row: row["contract"])
            monthly, annual = contracts[MONTH_TO_MONTH], contracts[ONE_YEAR]
            if monthly and annual:
                monthly_count += len(monthly)
                annual_count += len(annual)
                monthly_left += sum(map(left, monthly))
                expected_left += len(monthly) * mean(map(left, annual))
        if min(monthly_count, annual_count) >= 30:
            baseline = monthly_left / monthly_count
            comparison = expected_left / monthly_count
            total_monthly = sum(row["contract"] == MONTH_TO_MONTH for row in segment)
            ranked.append((baseline - comparison, SERVICE_NAMES[internet], tenure,
                           baseline, comparison, monthly_count, total_monthly, annual_count))
        else:
            sparse.append(f"{SERVICE_NAMES[internet]}, {tenure}")

    print("\n2. Which customers should get the one-year contract discount first?")
    print("Ranked by how much lower churn was on one-year contracts, comparing customers")
    print("with the same months of tenure and tech support status within each segment.")
    print("Each row requires at least 30 comparable customers on each contract.")
    for drop, internet, tenure, baseline, comparison, matched, total, annual in sorted(
        ranked, reverse=True
    ):
        print(f"  {internet}, {tenure}: {100 * drop:+.1f} percentage-point churn reduction "
              f"({baseline:.1%} vs. {comparison:.1%}; {matched:,} of {total:,} month-to-month "
              f"customers compared with {annual:,} on one-year contracts).")
    if sparse:
        print("Too few comparable records to rank " + "; ".join(sorted(sparse)) + ".")
    print("These gaps reflect historical contract choices. The records cannot tell us")
    print("how many customers would switch for a given discount or how much churn it would prevent.")
    print("Both comparisons use historical records. A small trial can measure the actual")
    print("churn reduction before committing more of the budget.")


def main():
    required = (*SERVICES, "contract", "tenure", MONTHLY)
    rows = [row for _, row in customers(DATA) if row["churn"] in {"Yes", "No"}
            and all(row[field] is not None for field in required)]
    # Tenure is symbolic under the MOOT header convention.
    rows = [dict(row, tenure=int(row["tenure"])) for row in rows]
    support_offer(rows)
    contract_offer(rows)


if __name__ == "__main__":
    main()
