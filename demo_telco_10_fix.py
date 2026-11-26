"""Compare observed churn among customers eligible for two retention offers."""

import csv
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "Month_to_month"
ANNUAL = "One_year"
SERVICES = {"DSL": "DSL", "Fiber_optic": "fiber optic", "No": "no internet"}
MIN_GROUP = 20


def customers():
    fields = ("tenure", "internetService", "techSupport", "contract", "churn")
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        # MOOT marks ignored columns with X. Tenure is stored as a symbolic
        # column by the header convention, but represents months here.
        headers = {name.rstrip("+-"): name for name in reader.fieldnames
                   if not name.endswith("X")}
        for row in reader:
            tenure, internet, support, contract, churn = (
                row[headers[field]].strip() for field in fields
            )
            if tenure in ("", "?") or internet not in SERVICES or churn not in ("Yes", "No"):
                continue
            yield int(tenure), internet, support, contract, churn == "Yes"


def support_answer(groups):
    print("1. Free tech support for first-year month-to-month customers")
    eligible = covered = churned = expected = 0
    for without, with_support in groups.values():
        eligible += len(without)
        if min(len(without), len(with_support)) < MIN_GROUP:
            continue
        covered += len(without)
        churned += sum(without)
        expected += len(without) * sum(with_support) / len(with_support)

    if covered:
        current, comparison = churned / covered, expected / covered
        print(f"   Observed churn was {current:.1%} without support and "
              f"{comparison:.1%} with support after matching the mix of internet "
              "types and tenure bands.")
        gap = 100 * (current - comparison)
        print(f"   Churn with support was {abs(gap):.1f} percentage points "
              f"{'lower' if gap >= 0 else 'higher'}.")
        print(f"   The comparison covers {covered:,} of {eligible:,} first-year "
              "monthly internet customers who lack support.")
    else:
        print("   There are too few comparable customers to estimate a difference.")
    print("   The offer targets customers with internet who lack support. "
          "Tenure bands are months 1–3, 4–6, 7–9 and 10–12.")
    print("   The data doesn't show who received support for free.")


def contract_answer(groups):
    print("\n2. Discount to switch from monthly to one-year contracts")
    ranked = []
    sparse = []
    for (internet, tenure_band), (monthly, annual) in groups.items():
        label = f"{SERVICES[internet]}, {tenure_band} months"
        if min(len(monthly), len(annual)) < MIN_GROUP:
            if monthly:
                sparse.append((len(monthly), label, len(annual)))
            continue
        monthly_rate = sum(monthly) / len(monthly)
        annual_rate = sum(annual) / len(annual)
        ranked.append((monthly_rate - annual_rate, label, monthly_rate,
                       annual_rate, len(monthly), len(annual)))

    print("   Ranked by observed churn gap within each internet and tenure segment.")
    for gap, label, monthly_rate, annual_rate, monthly_count, annual_count in sorted(
        ranked, reverse=True
    ):
        print(f"   {label} | {100 * gap:+.1f} points | "
              f"{monthly_rate:.1%} monthly vs. {annual_rate:.1%} one-year "
              f"| {monthly_count:,} monthly, {annual_count:,} one-year")
    if ranked and max(ranked)[0] > 0:
        print(f"   Largest observed gap: {max(ranked)[1]}.")
    for monthly_count, label, annual_count in sorted(sparse, reverse=True):
        print(f"   Too few to rank: {label} "
              f"({monthly_count:,} monthly, {annual_count:,} one-year).")


def main():
    support_groups = defaultdict(lambda: ([], []))
    contract_groups = defaultdict(lambda: ([], []))
    for tenure, internet, support, contract, churn in customers():
        if contract == MONTHLY and 1 <= tenure <= 12 and internet != "No":
            if support in ("No", "Yes"):
                support_groups[internet, (tenure - 1) // 3][support == "Yes"].append(churn)

        if tenure >= 1 and contract in (MONTHLY, ANNUAL):
            for upper, band in ((12, "1–12"), (24, "13–24"), (48, "25–48"),
                                (float("inf"), "49+")):
                if tenure <= upper:
                    contract_groups[internet, band][contract == ANNUAL].append(churn)
                    break

    support_answer(support_groups)
    contract_answer(contract_groups)
    print(f"\nEach comparison requires at least {MIN_GROUP} customers on each side.")
    print("Customers chose their plans and add-ons. Differences in who signs up "
          "or stays can explain some of these gaps. The data can't tell us "
          "how much either offer would actually cut churn or how many would accept "
          "the discount. A small randomized offer test would measure that before rollout.")


if __name__ == "__main__":
    main()
