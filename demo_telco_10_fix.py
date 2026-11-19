"""Compare observed churn for two proposed retention offers."""

import csv
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "Month_to_month"
ANNUAL = "One_year"
SERVICES = {"DSL": "DSL", "Fiber_optic": "Fiber optic", "No": "No internet"}
TENURE_ENDS = (3, 6, 12, 24, 36, 48, 60, 72)
MIN_CONTRACT_GROUP = 20


def tenure_band(months):
    start = 1
    for end in TENURE_ENDS:
        if months <= end:
            return start, end
        start = end + 1
    return start, None


def read_counts():
    support = defaultdict(lambda: defaultdict(list))
    contracts = defaultdict(lambda: defaultdict(list))
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            service = row["internetService"]
            contract = row["contract"]
            churn = row["churn"]
            tenure = row["tenure"].strip()
            # The tenure header is lowercase, but its values are month counts.
            if tenure in ("", "?") or churn not in ("Yes", "No") or service not in SERVICES:
                continue
            months = int(tenure)
            if months < 1:
                continue
            band = tenure_band(months)
            churned = churn == "Yes"
            if contract in (MONTHLY, ANNUAL):
                contracts[service, band][contract].append(churned)
            add_on = row["techSupport"]
            if contract == MONTHLY and months <= 12 and service != "No" and add_on in ("Yes", "No"):
                support[service, band][add_on].append(churned)
    return support, contracts


def rate(outcomes):
    return sum(outcomes) / len(outcomes)


def report_support(support):
    print("1. Free tech support for first-year month-to-month customers")
    target_count = sum(len(groups["No"]) for groups in support.values())
    compared = with_support = without_support = support_count = 0
    for groups in support.values():
        current, comparison = groups["No"], groups["Yes"]
        if not current or not comparison:
            continue
        count = len(current)
        compared += count
        support_count += len(comparison)
        without_support += sum(current)
        with_support += count * rate(comparison)

    if compared:
        current_rate = without_support / compared
        comparison_rate = with_support / compared
        gap = (current_rate - comparison_rate) * 100
        direction = "lower" if gap >= 0 else "higher"
        print(f"   Churn was {abs(gap):.1f} percentage points {direction} with support.")
        print(f"   Churn was {current_rate:.1%} without support versus an adjusted "
              f"{comparison_rate:.1%} with support, using the same mix of")
        print("   internet types and tenure bands (1–3, 4–6 and 7–12 months).")
        print(f"   The comparison covers {compared:,} of {target_count:,} eligible customers "
              f"without support, using {support_count:,} customers with support.")
    else:
        print("   There are too few comparable customers to estimate a churn difference.")
    print("   The offer applies to internet customers who do not already have tech support.")


def report_contracts(contracts):
    print("\n2. Discount to switch from month-to-month to a one-year contract")
    ranked = []
    thin_segments = []
    for (service, (start, end)), groups in contracts.items():
        monthly, annual = groups[MONTHLY], groups[ANNUAL]
        label = f"{SERVICES[service]}, {start}–{end} months" if end else f"{SERVICES[service]}, {start}+ months"
        if min(len(monthly), len(annual)) < MIN_CONTRACT_GROUP:
            if monthly:
                thin_segments.append(label)
            continue
        monthly_rate, annual_rate = rate(monthly), rate(annual)
        ranked.append((monthly_rate - annual_rate, label, monthly_rate, annual_rate,
                       len(monthly), len(annual)))

    print("   Ranked by the observed churn gap within the same internet type and tenure band.")
    print(f"   Each ranked segment has at least {MIN_CONTRACT_GROUP} customers on each contract.")
    print(f"   {'Segment':28} {'Monthly':>9} {'One-year':>9} {'Drop (pp)':>10} {'Customers (monthly / one-year)':>31}")
    for gap, label, monthly_rate, annual_rate, n_monthly, n_annual in sorted(
        ranked, key=lambda segment: (-segment[0], segment[1])
    ):
        print(f"   {label:28} {monthly_rate:9.1%} {annual_rate:9.1%} {gap * 100:10.1f}"
              f" {n_monthly:14,} / {n_annual:,}")
    if thin_segments:
        print("   Too few comparable customers to rank:")
        for label in sorted(thin_segments):
            print(f"     {label}")


def main():
    support, contracts = read_counts()
    report_support(support)
    report_contracts(contracts)
    print("\nThe data compare customers on their existing plans. These churn gaps")
    print("may partly reflect differences between those customers. The data do not")
    print("measure how much either offer would reduce churn or how many would accept.")
    print("On a limited budget, test each offer against a randomly selected group")
    print("that receives the usual terms, and compare churn over the same period.")


if __name__ == "__main__":
    main()
