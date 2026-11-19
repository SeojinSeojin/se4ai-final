"""Describe long-tenure churn and compare billing within demographic groups."""

from collections import defaultdict
from pathlib import Path
from statistics import median

import ezr


DATA = Path(__file__).with_name("data") / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROFILE = (
    ("Month-to-month contract", "contract", "Month_to_month"),
    ("Fiber internet", "internetService", "Fiber_optic"),
    ("Has internet without online security", "onlineSecurity", "No"),
    ("Has internet without tech support", "techSupport", "No"),
    ("Pays by electronic check", "paymentMethod", "Electronic_check"),
    ("Uses paperless billing", "paperlessBilling", "Yes"),
)


def long_tenure(rows):
    left = [row for row in rows if isinstance(row["tenure"], int)
            and row["tenure"] >= 36 and row["churn"] == "Yes"]
    stayed = [row for row in rows if isinstance(row["tenure"], int)
              and row["tenure"] >= 60 and row["churn"] == "No"]
    print("1. What separates longtime customers who left from those who stayed longer?")
    print(f"   {len(left):,} left after at least 3 years "
          f"(median {median(row['tenure'] for row in left):g} months).")
    print(f"   {len(stayed):,} were still customers after at least 5 years "
          f"(median {median(row['tenure'] for row in stayed):g} months).")
    print("   The main differences by share of customers (left vs. stayed):")
    differences = []
    for label, column, value in PROFILE:
        summaries = [ezr.adds((row[column] for row in group), ezr.Sym())
                     for group in (left, stayed)]
        a, b = [col.has.get(value, 0) / col.n for col in summaries]
        differences.append((abs(a - b), label, a, b))
    for _, label, a, b in sorted(differences, reverse=True):
        print(f"   {label}: {a:.1%} vs. {b:.1%}.")
    print("   The groups differ in tenure by design. These are customer profiles,")
    print("   and they cannot tell us what would have kept someone from leaving.")


def billing_comparison(group):
    # Compare billing within the same contract, tenure band, internet service
    # and payment method. Overlap weights emphasize cells with both options.
    strata = defaultdict(lambda: defaultdict(list))
    for row in group:
        billing = row["paperlessBilling"]
        tenure = row["tenure"]
        controls = tuple(row[name] for name in
                         ("contract", "internetService", "paymentMethod"))
        if billing in {"Yes", "No"} and isinstance(tenure, int) and "?" not in controls:
            strata[(*controls, tenure // 12)][billing].append(row["churn"] == "Yes")

    total_weight = paperless_rate = paper_rate = variance = covered = 0
    for options in strata.values():
        yes, no = options["Yes"], options["No"]
        if min(len(yes), len(no)) < 5:
            continue
        n_yes, n_no = len(yes), len(no)
        covered += n_yes + n_no
        weight = n_yes * n_no / (n_yes + n_no)
        p_yes, p_no = sum(yes) / n_yes, sum(no) / n_no
        total_weight += weight
        paperless_rate += weight * p_yes
        paper_rate += weight * p_no
        variance += weight**2 * (p_yes * (1 - p_yes) / (n_yes - 1)
                                 + p_no * (1 - p_no) / (n_no - 1))
    if total_weight:
        return (paperless_rate / total_weight, paper_rate / total_weight,
                1.96 * variance**0.5 / total_weight, covered)


def paperless(rows):
    print("\n2. Is paperless billing linked to higher churn in higher-risk demographics?")
    print(f"   Overall, {sum(row['churn'] == 'Yes' for row in rows) / len(rows):.1%} left.")
    groups = (
        ("Senior citizens", [row for row in rows if row["SeniorCitizen"] == 1]),
        ("Customers with neither a partner nor dependents",
         [row for row in rows if row["partner"] == row["dependents"] == "No"]),
    )
    print("   Groups can overlap. We compare customers with the same contract,")
    print("   internet service, payment method and one-year tenure band.")
    for label, group in groups:
        baseline = sum(row["churn"] == "Yes" for row in group) / len(group)
        print(f"   {label}: {baseline:.1%} left overall.")
        result = billing_comparison(group)
        if result is None:
            print("     Too few comparable customers to estimate a billing difference.")
            continue
        yes, no, margin, covered = result
        gap = yes - no
        conclusion = ("Higher churn with paperless billing" if gap > margin else
                      "Lower churn with paperless billing" if gap < -margin else
                      "No clear churn difference")
        print(f"     {conclusion}: {yes:.1%} vs. {no:.1%}.")
        print(f"     Difference {100 * gap:+.1f} percentage points "
              f"(approx. 95% range {100 * (gap - margin):+.1f} to "
              f"{100 * (gap + margin):+.1f}).")
        print(f"     Based on {covered:,} of {len(group):,} customers in groups "
              "with at least five on each billing option.")
    print("   The billing comparison is observational. It does not establish")
    print("   that switching customers to paper bills would reduce churn.")


def main():
    source = ezr.csv(str(DATA))
    header = next(source)
    rows = [
        dict(zip(header, (value if value != "" else "?" for value in row)))
        for row in source
    ]
    rows = [row for row in rows if row["churn"] in {"Yes", "No"}]
    long_tenure(rows)
    paperless(rows)


if __name__ == "__main__":
    main()
