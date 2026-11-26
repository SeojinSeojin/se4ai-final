"""Estimate churn gaps for two retention offers using comparable customers."""

import csv
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
MONTHLY = "Month_to_month"
YEARLY = "One_year"
MIN_PER_GROUP = 10
INTERNET_LABELS = {"DSL": "DSL", "Fiber_optic": "Fiber", "No": "No internet"}
TENURE_BANDS = (
    (1, 3, "1–3 months"),
    (4, 6, "4–6 months"),
    (7, 12, "7–12 months"),
    (13, 24, "13–24 months"),
    (25, 48, "25–48 months"),
    (49, float("inf"), "49+ months"),
)


def load_customers():
    # Tenure is numeric in meaning, but its lowercase MOOT header stores it
    # as a symbolic value. Convert it explicitly for the tenure filters.
    with DATA.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if row["tenure"] in ("", "?") or row["churn"] not in ("Yes", "No"):
                continue
            yield row, int(row["tenure"]), row["churn"] == "Yes"


def payment_group(row):
    method = row["paymentMethod"]
    if method in ("?", ""):
        return None
    return method == "Electronic_check"


def estimate(observations):
    """Weight within-group churn rates by the eligible customers represented."""
    strata = defaultdict(lambda: [0, 0, 0, 0])
    for key, has_treatment, churned in observations:
        counts = strata[key]
        index = 2 if has_treatment else 0
        counts[index] += 1
        counts[index + 1] += churned

    eligible = matched = comparison = observed_churn = 0
    expected_churn = 0.0
    for key, (target_n, target_churn, comparison_n, comparison_churn) in strata.items():
        eligible += target_n
        if None in key or min(target_n, comparison_n) < MIN_PER_GROUP:
            continue
        matched += target_n
        comparison += comparison_n
        observed_churn += target_churn
        expected_churn += target_n * comparison_churn / comparison_n

    return eligible, matched, comparison, observed_churn, expected_churn


def main():
    support = []
    contracts = defaultdict(list)
    for row, tenure, churned in load_customers():
        internet = row["internetService"]
        contract = row["contract"]
        if internet not in INTERNET_LABELS or contract not in (MONTHLY, YEARLY):
            continue
        for start, end, band in TENURE_BANDS:
            if start <= tenure <= end:
                break
        else:
            continue

        payment = payment_group(row)
        tech_support = row["techSupport"]
        if tenure <= 12 and internet != "No" and contract == MONTHLY:
            if tech_support in ("No", "Yes"):
                support.append(((internet, band, payment), tech_support == "Yes", churned))
        contracts[internet, band].append(((payment,), contract == YEARLY, churned))

    eligible, matched, comparison, observed, expected = estimate(support)
    print("1. Free tech support in the first year")
    if matched:
        print(f"   Churn was {observed / matched:.1%} among comparable month-to-month")
        print(f"   customers without support and {expected / matched:.1%} among those")
        print("   with support, after adjusting for internet type, tenure and payment.")
        print(f"   The gap was {(observed - expected) / matched * 100:+.1f} percentage")
        print("   points (positive means lower churn with support).")
        print(f"   The comparison covers {matched:,} of {eligible:,} first-year")
        print(f"   customers eligible for the add-on, using {comparison:,} with support.")
    else:
        print("   Too few comparable customers to estimate a churn gap.")

    print("\n2. Discount to move customers onto one-year contracts")
    print("   Ranked by the churn gap for customers of the same internet type and")
    print("   tenure band, adjusted for electronic check vs. other payment methods.")
    ranked = []
    thin = []
    for (internet, band), observations in contracts.items():
        eligible, matched, comparison, observed, expected = estimate(observations)
        label = f"{INTERNET_LABELS[internet]}, {band}"
        if not eligible:
            continue
        if matched < 30 or matched < 0.75 * eligible:
            thin.append(label)
            continue
        gap = (observed - expected) / matched * 100
        ranked.append((gap, label, matched, eligible, comparison, observed, expected))

    for gap, label, matched, eligible, comparison, observed, expected in sorted(
        ranked, reverse=True
    ):
        print(f"   {label}: {gap:+.1f} points ({observed / matched:.1%} monthly vs. "
              f"{expected / matched:.1%} one-year, adjusted)")
        print(f"      {matched:,} of {eligible:,} monthly customers represented, "
              f"{comparison:,} one-year comparisons")
    if thin:
        print("   Too few comparable customers to rank: " + "; ".join(sorted(thin)) + ".")

    print("\nThese are historical churn gaps. Customers who choose support or longer")
    print("contracts may already be less likely to leave. A small randomized offer")
    print("pilot would measure the actual churn reduction and, for the discount,")
    print("how many customers accept the switch.")


if __name__ == "__main__":
    main()
