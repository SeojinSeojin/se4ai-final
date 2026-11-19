"""Summarize long-tenure churn and the association with paperless billing."""

import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


DATA = Path(__file__).resolve().parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
DEMOGRAPHICS = (
    ("Senior citizens", "SeniorCitizen", 1),
    ("Customers without a partner", "partner", "No"),
    ("Customers without dependents", "dependents", "No"),
)


def load_customers():
    with DATA.open(newline="", encoding="utf-8-sig") as source:
        for record in csv.DictReader(source):
            customer = {}
            for name, raw in record.items():
                if name.endswith("X"):
                    continue
                value = raw.strip()
                if value in ("", "?"):
                    customer[name] = None
                elif name[0].isupper():
                    customer[name] = float(value)
                else:
                    customer[name] = value
            # MOOT marks tenure as symbolic, but these labels are month counts.
            if customer["tenure"] is not None:
                customer["tenure"] = int(customer["tenure"])
            if customer["churn"] in ("Yes", "No"):
                yield customer


def share(group, field, value):
    known = [row[field] for row in group if row[field] is not None]
    return sum(item == value for item in known) / len(known)


def compare_long_tenure(customers):
    leavers, peers, longer_stayers = [], [], []
    for row in customers:
        months = row["tenure"]
        if months is None or months < 36:
            continue
        if months < 60:
            group = leavers if row["churn"] == "Yes" else peers
            group.append(row)
        elif row["churn"] == "No":
            longer_stayers.append(row)

    print("1. What separates customers who leave after several years?")
    print(f"   {len(leavers):,} left at 36–59 months. "
          f"{len(longer_stayers):,} stayed and had reached at least 60 months. "
          f"Another {len(peers):,} stayed and had 36–59 months of tenure.")
    print(f"   {'Customer characteristic':29} {'Left, 36–59':>13}"
          f"{'Stayed, 60+':>13}{'Stayed, 36–59':>15}")
    groups = (leavers, longer_stayers, peers)
    for label, field, value in (
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("Two-year contract", "contract", "Two_year"),
        ("Fiber internet", "internetService", "Fiber_optic"),
        ("Pays by electronic check", "paymentMethod", "Electronic_check"),
    ):
        values = "".join(f"{share(group, field, value):>{width}.1%}"
            for group, width in zip(groups, (13, 13, 15)))
        print(f"   {label:29}{values}")
    bills = [
        mean(row["MonthlyCharges-"] for row in group if row["MonthlyCharges-"] is not None)
        for group in groups
    ]
    values = "".join(
        f"{f'${bill:,.2f}':>{width}}" for bill, width in zip(bills, (13, 13, 15))
    )
    print(f"   {'Average monthly bill':29}{values}")
    print("   Month-to-month contracts stand out even against customers with similar tenure. "
          "For a low-cost outreach pilot, start with long-tenured customers on those contracts. "
          "These are snapshot comparisons and cannot establish why customers left.")


def billing_counts(rows):
    counts = {"Yes": [0, 0], "No": [0, 0]}
    for row in rows:
        billing = row["paperlessBilling"]
        if billing in counts:
            counts[billing][0] += row["churn"] == "Yes"
            counts[billing][1] += 1
    return counts


def adjusted_billing_gap(rows):
    strata = defaultdict(list)
    for row in rows:
        months = row["tenure"]
        if months is None or row["contract"] is None or row["internetService"] is None:
            continue
        tenure_band = sum(months >= boundary for boundary in (12, 36, 60))
        strata[tenure_band, row["contract"], row["internetService"]].append(row)

    weighted_gap = weight_total = covered = 0
    for stratum in strata.values():
        counts = billing_counts(stratum)
        yes_churn, yes_total = counts["Yes"]
        no_churn, no_total = counts["No"]
        if min(yes_total, no_total) < 5:
            continue
        # Give more weight to strata with substantial counts in both groups.
        weight = yes_total * no_total / (yes_total + no_total)
        weighted_gap += weight * (yes_churn / yes_total - no_churn / no_total)
        weight_total += weight
        covered += yes_total + no_total
    if weight_total:
        return weighted_gap / weight_total, covered
    return None, covered


def compare_billing(customers):
    baseline = share(customers, "churn", "Yes")
    print("\n2. Does paperless billing increase churn risk in higher-risk demographics?")
    print(f"   Overall, {baseline:.1%} of customers churned. The groups below each "
          "had above-average churn. Some customers belong to more than one group.")
    gaps = []
    for label, field, value in DEMOGRAPHICS:
        group = [row for row in customers if row[field] == value]
        rate = share(group, "churn", "Yes")
        if rate <= baseline:
            continue
        counts = billing_counts(group)
        yes_churn, yes_total = counts["Yes"]
        no_churn, no_total = counts["No"]
        print(f"   {label} ({rate:.1%} overall)")
        print(f"     Paperless {yes_churn / yes_total:.1%} ({yes_churn:,}/{yes_total:,}), "
              f"paper billing {no_churn / no_total:.1%} ({no_churn:,}/{no_total:,}).")
        gap, covered = adjusted_billing_gap(group)
        if gap is not None:
            gaps.append(gap)
            print(f"     Adjusted paperless gap {gap * 100:+.1f} percentage points "
                  f"across {covered:,} of {yes_total + no_total:,} customers.")
        else:
            print("     Too few comparable customers for an adjusted estimate.")
    print("   Adjusted gaps compare customers in the same tenure band (0–11, 12–35, "
          "36–59, or 60+ months) with the same contract and internet type. "
          "Each comparison needs at least five customers on each billing option.")
    if gaps and all(gap > 0 for gap in gaps):
        print("   Paperless customers had higher observed churn in all three demographic groups after adjustment. "
              "The data cannot tell us whether switching how customers get their bills "
              "would change churn.")


def main():
    customers = list(load_customers())
    compare_long_tenure(customers)
    compare_billing(customers)


if __name__ == "__main__":
    main()
