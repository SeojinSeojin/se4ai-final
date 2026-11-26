"""Compare observed churn for two proposed retention offers."""

import csv
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
INTERNET = {"DSL": "DSL", "Fiber_optic": "Fiber", "No": "No internet"}
TENURE_BANDS = ((1, 3), (4, 12), (13, 24), (25, 48), (49, 72))
MIN_CONTRACT_GROUP = 30


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            if row["tenure"] in {"", "?"} or row["churn"] not in {"Yes", "No"}:
                continue
            if row["internetService"] not in INTERNET:
                continue
            months = int(row["tenure"])
            if months >= 1:
                yield row, months, int(row["churn"] == "Yes")


def show_support(groups):
    baseline_churn = estimated_churn = eligible = covered = 0
    for segment in sorted(groups):
        without = groups[segment]["No"]
        with_support = groups[segment]["Yes"]
        eligible += len(without)
        if without and with_support:
            covered += len(without)
            baseline_churn += sum(without)
            estimated_churn += len(without) * sum(with_support) / len(with_support)

    print("1. Free tech support in the first year")
    if not covered:
        print("There are too few comparable customers to estimate a churn difference.")
        return
    baseline = baseline_churn / covered
    estimate = estimated_churn / covered
    print(
        f"For {covered:,} of {eligible:,} eligible month-to-month internet customers "
        f"who lack tech support, estimated churn goes from {baseline:.1%} to "
        f"{estimate:.1%}, {abs(baseline - estimate) * 100:.1f} percentage points "
        f"{'lower' if estimate <= baseline else 'higher'}."
    )
    print(
        "The estimate uses the churn rates of customers who already had support, "
        "weighted to match eligible customers by internet type and months with us "
        "(1–3 or 4–12)."
    )


def show_contracts(groups):
    ranked = []
    sparse = []
    for (internet, start, end), contracts in groups.items():
        monthly = contracts["Month_to_month"]
        annual = contracts["One_year"]
        if not monthly:
            continue
        label = f"{INTERNET[internet]}, {start}–{end} months with us"
        if min(len(monthly), len(annual)) < MIN_CONTRACT_GROUP:
            sparse.append((label, len(monthly), len(annual)))
            continue
        monthly_rate = sum(monthly) / len(monthly)
        annual_rate = sum(annual) / len(annual)
        ranked.append((monthly_rate - annual_rate, label, monthly_rate, annual_rate,
                       len(monthly), len(annual)))

    print("\n2. Discounts to switch to a one-year contract")
    print("Largest historical churn gaps between monthly and one-year customers:")
    for gap, label, monthly_rate, annual_rate, monthly_count, annual_count in sorted(
        ranked, key=lambda result: (-result[0], result[1])
    )[:3]:
        print(
            f"  {label}: {monthly_rate:.1%} monthly vs. {annual_rate:.1%} one-year "
            f"({abs(gap) * 100:.1f} percentage points "
            f"{'lower' if gap >= 0 else 'higher'} on one-year contracts, "
            f"{monthly_count:,} monthly and {annual_count:,} one-year customers)."
        )
    if not ranked:
        print("  No segments had enough customers in both groups.")
    print(f"Ranking requires at least {MIN_CONTRACT_GROUP} customers on each contract.")
    if sparse:
        print("Segments with too few customers (monthly / one-year):")
        for label, monthly_count, annual_count in sorted(sparse):
            print(f"  {label}: {monthly_count:,} / {annual_count:,}")


def main():
    support_groups = defaultdict(lambda: defaultdict(list))
    contract_groups = defaultdict(lambda: defaultdict(list))
    for row, months, churned in load_customers():
        internet = row["internetService"]
        contract = row["contract"]
        band = next(((start, end) for start, end in TENURE_BANDS if start <= months <= end),
                    None)
        if band is None:
            continue
        if contract in {"Month_to_month", "One_year"}:
            contract_groups[(internet, *band)][contract].append(churned)
        support = row["techSupport"]
        if contract == "Month_to_month" and months <= 12 and internet != "No":
            if support in {"Yes", "No"}:
                support_groups[(internet, *band)][support].append(churned)

    show_support(support_groups)
    show_contracts(contract_groups)
    print(
        "\nBoth comparisons use historical customer records. Differences between "
        "customers may explain part of the gaps. "
        "The data cannot establish the effect of either offer, how many customers "
        "would accept a discount, or what discount would pay for itself. "
        "A small randomized pilot can measure those outcomes before a wider rollout."
    )


if __name__ == "__main__":
    main()
