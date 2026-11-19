"""Compare long-tenure customers and examine paperless billing in higher-churn groups."""

from collections import Counter
from statistics import mean, median

from demo_telco_01_remember import DATA, read_customers, tenure_band
from demo_telco_03_remember import churn_summary, observed_rate
from demo_telco_05_blame import CHURN, FIBER_TRAITS, fit_logistic, predictors, probability


BILL = "MonthlyCharges-"
PAPERLESS = "paperlessBilling"
CONTROLS = (
    "gender", "SeniorCitizen", "partner", "dependents", "tenure", "contract",
    "internetService", "techSupport", "onlineSecurity", "paymentMethod", BILL,
)


def compare_tenure(customers):
    print("1. What separates customers who leave after several years from those who stay longer?")
    groups = [
        [row for row in customers if tenure_band(row["tenure"]) == band and row[CHURN] == outcome]
        for band, outcome in (("25–48 months", "Yes"), ("49+ months", "No"))
    ]
    left, stayed = groups
    print(f"  Comparing {len(left):,} customers who left after 25–48 months with "
          f"{len(stayed):,} still with us at 49 months or more.")
    if not all(groups):
        print("  Both groups need records for a comparison.")
        return

    traits = (*FIBER_TRAITS, ("internetService", "Fiber_optic", "Fiber internet"),
              ("contract", "Two_year", "Two-year contract"))
    differences = []
    for column, value, label in traits:
        shares = [[row[column] == value for row in group if row[column] is not None]
                  for group in groups]
        if all(shares):
            a, b = map(mean, shares)
            differences.append((abs(a - b), label, a, b))
    for _, label, a, b in sorted(differences, reverse=True):
        print(f"  {label} — {a:.1%} of those who left vs. {b:.1%} of those who stayed longer.")
    bills = [[row[BILL] for row in group if row[BILL] is not None] for group in groups]
    if all(bills):
        a, b = map(median, bills)
        print(f"  Typical monthly bill — ${a:,.2f} vs. ${b:,.2f} (medians).")
    print("  These profiles reflect both tenure and churn status in the customer snapshot.")


def compare_billing(customers):
    print("\n2. Does paperless billing increase churn risk in higher-churn demographics?")
    if not customers:
        print("  No known churn outcomes.")
        return
    overall = observed_rate(Counter(row[CHURN] for row in customers))
    print(f"  Overall, {overall:.1%} of customers left. We compare two groups with higher "
          "observed churn when they exceed that rate.")
    print("  Adjusted rates compare the same mix of customers within each group, accounting "
          "for tenure, contract, service, monthly bill, payment method and demographics.")
    segments = (
        ("Senior citizens", [row for row in customers if row["SeniorCitizen"] == 1]),
        ("Customers with neither a partner nor dependents",
         [row for row in customers if row["partner"] == row["dependents"] == "No"]),
    )
    for label, segment in segments:
        counts = Counter(row[CHURN] for row in segment)
        if not counts or observed_rate(counts) <= overall:
            continue
        print(f"  {label} — {churn_summary(counts)} overall in this group.")
        observed = {}
        for status in ("Yes", "No"):
            observed[status] = Counter(row[CHURN] for row in segment if row[PAPERLESS] == status)
            if observed[status]:
                print(f"    Paperless {status.lower()} — {churn_summary(observed[status])}")

        rows = [row for row in segment if row[PAPERLESS] in observed
                and all(row[name] is not None for name in CONTROLS)]
        paperless = [row[PAPERLESS] == "Yes" for row in rows]
        outcomes = [row[CHURN] == "Yes" for row in rows]
        if len(set(paperless)) < 2 or len(set(outcomes)) < 2:
            print("    Too few complete records to estimate an adjusted difference.")
            continue
        columns = [[1.0] * len(rows), *predictors(rows, CONTROLS, ()), paperless]
        scores, weights = fit_logistic(columns, outcomes)
        effect = weights[-1]
        baseline = [score - effect * flag for score, flag in zip(scores, paperless)]
        with_paperless = mean(probability(score + effect) for score in baseline)
        without_paperless = mean(map(probability, baseline))
        gap = 100 * (with_paperless - without_paperless)
        print(f"    After adjustment ({len(rows):,} customers), estimated churn was "
              f"{with_paperless:.1%} with paperless vs. {without_paperless:.1%} without "
              f"({gap:+.1f} percentage points for paperless).")
    print("  These are associations. A billing change would need testing to establish its effect on churn.")


def main():
    customers = [row for _, row in read_customers(DATA) if row[CHURN] in ("Yes", "No")]
    compare_tenure(customers)
    compare_billing(customers)


if __name__ == "__main__":
    main()
