"""Compare historical churn rates for two proposed retention offers."""

import csv
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "Month_to_month"
ANNUAL = "One_year"
TENURE_LABELS = {"early": "1–6 months", "late": "7–12 months",
                 "middle": "13–24 months", "established": "25+ months"}
MIN_CELL = 10
MIN_SEGMENT = 30


def tenure_band(months):
    if months <= 6:
        return "early"
    if months <= 12:
        return "late"
    if months <= 24:
        return "middle"
    return "established"


def load_customers():
    required = ("tenure", "internetService", "paymentMethod", "contract", "churn")
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            row = {name: value.strip() for name, value in row.items()
                   if not name.endswith("X")}
            if any(row[name] in ("", "?") for name in required):
                continue
            if row["churn"] in ("Yes", "No") and int(row["tenure"]) > 0:
                yield row


def compare(customers, treatment_field, current, alternative, stratum):
    """Weight both groups' churn rates by the eligible customers in each cell."""
    counts = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for row in customers:
        group = row[treatment_field]
        if group in (current, alternative):
            count = counts[stratum(row)][group]
            count[0] += 1
            count[1] += row["churn"] == "Yes"

    eligible = matched = comparison = baseline_churn = alternative_churn = 0
    for cell in counts.values():
        current_n, current_churn = cell[current]
        alternative_n, alternative_events = cell[alternative]
        eligible += current_n
        if min(current_n, alternative_n) < MIN_CELL:
            continue
        matched += current_n
        comparison += alternative_n
        baseline_churn += current_churn
        alternative_churn += current_n * alternative_events / alternative_n

    if not matched:
        return None
    return (baseline_churn / matched, alternative_churn / matched,
            matched, eligible, comparison)


def describe(result):
    baseline, alternative, matched, eligible, comparison = result
    gap = (baseline - alternative) * 100
    direction = "lower" if gap >= 0 else "higher"
    return (f"{baseline:.1%} vs. {alternative:.1%} churn "
            f"({abs(gap):.1f} percentage points {direction}; "
            f"{matched:,} of {eligible:,} eligible customers compared "
            f"with {comparison:,} customers in the other group)")


def main():
    customers = list(load_customers())
    first_year = [
        row for row in customers
        if row["contract"] == MONTHLY
        and 1 <= int(row["tenure"]) <= 12
        and row["internetService"] != "No"
    ]
    support = compare(
        first_year, "techSupport", "No", "Yes",
        lambda row: (tenure_band(int(row["tenure"])), row["internetService"],
                     row["paymentMethod"]),
    )

    print("1. Free tech support for first-year month-to-month customers")
    if support:
        print("Among internet customers eligible for the add-on, the historical")
        print("comparison (without vs. with tech support) was " + describe(support) + ".")
    else:
        print("There were too few comparable customers to estimate a difference.")
    print("The records do not show how customers would respond to a free offer.")

    segments = defaultdict(list)
    for row in customers:
        segment = (row["internetService"], tenure_band(int(row["tenure"])))
        segments[segment].append(row)

    ranked = []
    for segment, rows in segments.items():
        result = compare(rows, "contract", MONTHLY, ANNUAL,
                         lambda row: row["paymentMethod"])
        if result and min(result[2], result[4]) >= MIN_SEGMENT:
            ranked.append((result[0] - result[1], segment, result))
    ranked.sort(reverse=True)

    print("\n2. Discount to switch from month-to-month to a one-year contract")
    print("Largest historical churn gaps (month-to-month vs. one-year):")
    if not ranked:
        print("There were too few comparable customers to rank segments.")
    for _, (internet, tenure), result in ranked[:3]:
        service = "No internet service" if internet == "No" else internet.replace("_", " ")
        print(f"  {service}, {TENURE_LABELS[tenure]}: {describe(result)}.")
    print("These segments are candidates for a discount pilot. The data does not")
    print("measure discount take-up or how many customers the offer would retain.")

    print("\nHow to read the estimates")
    print("Both comparisons account for tenure band, internet service and payment")
    print("method. Each comparison cell needs at least 10 customers in each group,")
    print("and ranked segments need at least 30 in each group across usable cells.")
    print("Rates reflect the mix of eligible month-to-month customers in those cells.")
    print("Customers who chose support or a longer contract can differ in other")
    print("ways. A randomized offer pilot can measure the actual churn reduction.")


if __name__ == "__main__":
    main()
