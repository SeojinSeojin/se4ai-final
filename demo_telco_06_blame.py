"""Compare long-tenure customers and examine paperless billing and churn."""

from collections import defaultdict
from statistics import median

import ezr
from demo_telco_01_remember import DATA, MIN_GROUP
from demo_telco_03_remember import churn_rate, describe
from demo_telco_05_blame import matched_gap


def tenure_profile(rows, cols):
    tenure, churn = (cols[name] for name in ("tenure", "churn"))
    left = [row for row in rows if row[tenure] != "?"
            and 36 <= row[tenure] < 60 and row[churn] == "Yes"]
    stayed = [row for row in rows if row[tenure] != "?"
              and row[tenure] >= 60 and row[churn] == "No"]

    print("What separates customers who left after several years from those who stayed longer?")
    print(f"  Compared {len(left):,} who left after 3 to under 5 years with "
          f"{len(stayed):,} still with us after 5 or more years.")
    if not left or not stayed:
        return
    print(f"  {'Customer profile':32} {'Left':>12} {'Stayed':>12}")
    for label, name, value in (
        ("Month-to-month contract", "contract", "Month_to_month"),
        ("Two-year contract", "contract", "Two_year"),
        ("Fiber internet", "internetService", "Fiber_optic"),
        ("Paid by electronic check", "paymentMethod", "Electronic_check"),
    ):
        summaries = [ezr.adds((row[cols[name]] for row in group), ezr.Sym())
                     for group in (left, stayed)]
        shares = [f"{s.has.get(value, 0) / s.n:.1%}" if s.n else "n/a"
                  for s in summaries]
        print(f"  {label:32} {shares[0]:>12} {shares[1]:>12}")
    bills = [[row[cols["MonthlyCharges-"]] for row in group
              if row[cols["MonthlyCharges-"]] != "?"] for group in (left, stayed)]
    a, b = (f"${median(group):,.2f}" if group else "n/a" for group in bills)
    print(f"  {'Median monthly bill':32} {a:>12} {b:>12}")

    print("  Within the 3-to-under-5-year group, the contract gap also shows up in churn rates.")
    for contract, label in (("Month_to_month", "Month-to-month"), ("Two_year", "Two-year")):
        outcomes = [row[churn] == "Yes" for row in rows if row[tenure] != "?"
                    and 36 <= row[tenure] < 60 and row[cols["contract"]] == contract]
        if outcomes:
            describe(label, outcomes)


def billing_profile(rows, cols):
    demographics = ("SeniorCitizen", "partner", "dependents")
    controls = ("contract", "internetService", "paymentMethod", "tenure")
    groups = defaultdict(lambda: defaultdict(list))
    matched = defaultdict(lambda: defaultdict(list))
    baseline = churn_rate([row[cols["churn"]] == "Yes" for row in rows])
    for row in rows:
        group = tuple(row[cols[name]] for name in demographics)
        billing = row[cols["paperlessBilling"]]
        if "?" in group or billing not in ("Yes", "No"):
            continue
        left = row[cols["churn"]] == "Yes"
        groups[group][billing].append(left)
        contract, internet, payment, tenure = (row[cols[name]] for name in controls)
        if "?" not in (contract, internet, payment, tenure):
            matched[group, contract, internet, payment, tenure // 12][billing].append(left)

    print("\nDoes paperless billing increase churn risk in high-risk demographic groups?")
    print(f"  High risk means above the company-wide churn rate of {baseline:.1%}.")
    print(f"  Groups use senior status, partner status and dependents, with at least "
          f"{MIN_GROUP} customers per group with known billing status.")
    high_risk = set()
    for group, billing in sorted(groups.items(), reverse=True):
        paperless, paper = billing["Yes"], billing["No"]
        outcomes = paperless + paper
        if not paperless or not paper or len(outcomes) < MIN_GROUP or churn_rate(outcomes) <= baseline:
            continue
        high_risk.add(group)
        senior, partner, dependents = group
        age_label = "Seniors" if senior else "Non-seniors"
        partner_label = "with a partner" if partner == "Yes" else "without a partner"
        dependent_label = "with dependents" if dependents == "Yes" else "without dependents"
        describe(f"{age_label} {partner_label}, {dependent_label}", outcomes)
        describe("  Paperless billing", paperless)
        describe("  Paper billing", paper)

    comparison = matched_gap({key: value for key, value in matched.items()
                              if key[0] in high_risk}, "Yes", "No")
    if comparison:
        gap, count, p = comparison
        print("  Compared customers within the same demographic group, contract type,")
        print("  internet service, payment method and year of tenure.")
        print(f"  Paperless minus paper churn was {gap * 100:+.1f} percentage points "
              f"among {count:,} comparable customers (p={p:.3g}).")
        if p < 0.05:
            direction = "higher" if gap > 0 else "lower"
            print(f"  Paperless billing was associated with {direction} churn after matching.")
        else:
            print("  The matched comparison showed no clear churn difference by billing format.")
    else:
        print("  Too few comparable customers for a matched billing comparison.")
    print("  These records alone cannot tell us whether switching billing format changes churn.")


def main():
    source = ezr.csv(str(DATA))
    cols = {name: at for at, name in enumerate(next(source))}
    rows = [row for row in source if row[cols["churn"]] in ("Yes", "No")]
    tenure_profile(rows, cols)
    billing_profile(rows, cols)


if __name__ == "__main__":
    main()
