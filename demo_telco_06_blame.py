"""Describe long-tenure churn and compare billing within demographic groups."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
FEATURES = (
    ("contract", "Month_to_month", "On a month-to-month contract"),
    ("internetService", "Fiber_optic", "Has fiber internet"),
    ("onlineSecurity", "No", "Has internet but no online security"),
    ("techSupport", "No", "Has internet but no tech support"),
    ("paymentMethod", "Electronic_check", "Pays by electronic check"),
    ("paperlessBilling", "Yes", "Uses paperless billing"),
)


def rate(rows):
    return sum(row["churn"] == "Yes" for row in rows) / len(rows)


def share(rows, field, value):
    known = [row[field] for row in rows if row[field] not in ("?", "")]
    return known.count(value) / len(known)


def long_tenure(rows):
    leavers = [row for row in rows if row["churn"] == "Yes" and row["tenure"] >= 36]
    stayers = [row for row in rows if row["churn"] == "No" and row["tenure"] >= 60]
    print("1. What separates longtime customers who leave from those who stay longer?")
    print(
        f"Compared {len(leavers):,} customers who left after at least 3 years "
        f"with {len(stayers):,} still active after at least 5 years."
    )
    comparisons = []
    for field, value, label in FEATURES:
        left = share(leavers, field, value)
        stayed = share(stayers, field, value)
        comparisons.append((abs(left - stayed), label, left, stayed))
    for _, label, left, stayed in sorted(comparisons, reverse=True):
        print(f"  {label}: {left:.1%} of leavers vs {stayed:.1%} of active customers.")

    for cohort, label in ((leavers, "leavers"), (stayers, "active customers")):
        charges = [
            row["MonthlyCharges-"] for row in cohort
            if isinstance(row["MonthlyCharges-"], (int, float))
        ]
        print(f"  Typical monthly bill (median) for {label}: ${median(charges):.2f}.")

    # Repeat the contract comparison with a common tenure cutoff.
    five_year_leavers = [row for row in leavers if row["tenure"] >= 60]
    left = share(five_year_leavers, "contract", "Month_to_month")
    stayed = share(stayers, "contract", "Month_to_month")
    print(
        f"Among customers with at least 5 years of tenure, {left:.1%} of "
        f"leavers ({len(five_year_leavers):,} total) were month-to-month, "
        f"compared with {stayed:.1%} of active customers."
    )
    print("For a small retention pilot, start with longtime month-to-month customers.")


def billing_comparison(rows):
    strata = defaultdict(lambda: {"Yes": [], "No": []})
    for row in rows:
        billing = row["paperlessBilling"]
        tenure = row["tenure"]
        contract = row["contract"]
        if (billing in ("Yes", "No") and contract not in ("?", "")
                and isinstance(tenure, (int, float))):
            band = max(0, tenure - 1) // 12
            strata[contract, band][billing].append(row)

    weighted_gap = total_weight = covered = 0
    for billing in strata.values():
        paperless, paper = billing["Yes"], billing["No"]
        n_yes, n_no = len(paperless), len(paper)
        if min(n_yes, n_no) < 5:
            continue
        weight = n_yes * n_no / (n_yes + n_no)
        weighted_gap += weight * (rate(paperless) - rate(paper))
        total_weight += weight
        covered += n_yes + n_no
    return (weighted_gap / total_weight if total_weight else None), covered


def paperless_billing(rows):
    groups = defaultdict(list)
    for row in rows:
        senior, partner, dependents = (row[key] for key in
                                       ("SeniorCitizen", "partner", "dependents"))
        if senior in (0, 1) and partner in ("Yes", "No") and dependents in ("Yes", "No"):
            groups[senior, partner, dependents].append(row)

    baseline = rate(rows)
    print("\n2. Is paperless billing linked to churn in higher-risk demographics?")
    print(
        f"Overall churn was {baseline:.1%}. Higher-risk groups here are combinations "
        "of senior status, partner status and dependents with above-average churn "
        "and at least 30 customers on each billing option."
    )
    print(
        "The comparable-customer gap compares people on the same contract type "
        "and in the same one-year tenure band. It gives more weight to larger, "
        "more balanced comparisons and uses bands with at least five customers "
        "on each billing option."
    )
    gaps = []
    for (senior, partner, dependents), group in sorted(
        groups.items(), key=lambda item: rate(item[1]), reverse=True
    ):
        paperless = [row for row in group if row["paperlessBilling"] == "Yes"]
        paper = [row for row in group if row["paperlessBilling"] == "No"]
        if rate(group) <= baseline or min(len(paperless), len(paper)) < 30:
            continue
        age_label = "Seniors" if senior else "Non-seniors"
        partner_label = "with a partner" if partner == "Yes" else "without a partner"
        dependent_label = "with dependents" if dependents == "Yes" else "without dependents"
        gap, covered = billing_comparison(group)
        print(f"  {age_label} {partner_label}, {dependent_label} ({rate(group):.1%} churn)")
        print(f"    Paperless {rate(paperless):.1%} (n={len(paperless):,}) vs "
              f"paper {rate(paper):.1%} (n={len(paper):,}).")
        if gap is not None:
            gaps.append(gap)
            print(f"    Comparable-customer gap: {100 * gap:+.1f} percentage points "
                  f"for paperless (based on {covered:,} customers).")

    if gaps and min(gaps) > 0:
        print(f"Churn was higher with paperless billing in all {len(gaps)} groups "
              f"with comparable customers, by {100 * min(gaps):.1f} to "
              f"{100 * max(gaps):.1f} percentage points.")
    print("Whether switching billing changes churn would require a controlled test.")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    rows = [
        dict(zip(header, row)) for row in source
        if row[-1] in ("Yes", "No")
    ]
    long_tenure([row for row in rows if isinstance(row["tenure"], (int, float))])
    paperless_billing(rows)


if __name__ == "__main__":
    main()
